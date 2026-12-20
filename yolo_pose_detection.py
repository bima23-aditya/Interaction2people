"""
Deteksi keypoint tubuh menggunakan YOLO-Pose (Ultralytics YOLO26) sebagai pembanding MediaPipe.

Pemakaian:
    python yolo_pose_detection.py --input hugging1.avi              # video, 2 orang utama
    python yolo_pose_detection.py --model yolo26s-pose.pt --imgsz 640 --no-tta   # cepat
    python yolo_pose_detection.py --num-persons 0                   # simpan semua orang
    python yolo_pose_detection.py --input 0                         # webcam (mode online)

YOLO-Pose menghasilkan 17 keypoint format COCO (MediaPipe: 33 keypoint).

Penanganan oklusi (mis. saat berpelukan, satu orang tertutup orang lain):
  1. Ensemble deteksi (TTA): tiap frame dideteksi dua kali (asli + dicerminkan horizontal)
     pada resolusi lebih besar (video dataset kecil, ~240 px). Hasilnya digabung dengan OKS,
     sehingga orang yang terlewat di satu pass sering tertangkap di pass lain.
  2. Ambang confidence rendah + pelacak dua tahap (ala ByteTrack): deteksi lemah hanya boleh
     MELANJUTKAN track yang sudah ada, tidak membuat ID baru. Pencocokan memakai gabungan
     IoU kotak + kemiripan pose (OKS) sehingga dua orang yang kotaknya bertumpuk tidak tertukar.
  3. Track tidak langsung dihapus saat orang hilang (default 2 detik), jadi ID tetap sama.
  4. (Mode video) Keypoint yang hilang / confidence rendah diisi interpolasi linear dari frame
     sebelum & sesudahnya (maks --max-gap frame). Ditandai kolom `interpolated` di CSV dan
     digambar sebagai lingkaran kosong di video.
  5. (Mode video) Hanya --num-persons orang paling dominan yang disimpan, sehingga orang
     di latar (penonton di pojok) tidak ikut masuk data. ID dinomori ulang 1..N dari kiri ke kanan.
"""
import argparse
import csv
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from pose_detection import OneEuroFilter  # pakai filter smoothing yang sama dengan versi MediaPipe

# 17 keypoint COCO (urut sesuai indeks)
LANDMARK_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),              # wajah
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),     # bahu & lengan
    (5, 11), (6, 12), (11, 12),                  # badan
    (11, 13), (13, 15), (12, 14), (14, 16),      # kaki
]
# indeks kiri<->kanan untuk membalik hasil deteksi pada gambar yang dicerminkan
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
# konstanta OKS standar COCO
OKS_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                       1.07, 1.07, .87, .87, .89, .89]) / 10.0
PERSON_COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0)]

# status keypoint
MISSING, OBSERVED, INTERPOLATED, LOW_CONF = 0, 1, 2, 3


# --------------------------------------------------------------------------- utilitas geometri
def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def oks(k1, k2, box, kp_conf=0.3):
    """Object Keypoint Similarity antara dua pose (17, 3); 0 = beda total, 1 = identik."""
    vis = (k1[:, 2] >= kp_conf) & (k2[:, 2] >= kp_conf)
    if not vis.any():
        return 0.0
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    d2 = ((k1[:, :2] - k2[:, :2]) ** 2).sum(1)
    e = d2 / (2 * area * (2 * OKS_SIGMAS) ** 2)
    return float(np.exp(-e)[vis].mean())


# --------------------------------------------------------------------------- deteksi
def detect(model, frame, imgsz, conf, tta):
    """Deteksi pose (opsional + versi cermin) lalu gabungkan duplikat. Return list dict."""
    width = frame.shape[1]
    passes = [False, True] if tta else [False]
    dets = []
    for flip in passes:
        img = cv2.flip(frame, 1) if flip else frame
        r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.keypoints is None:
            continue
        boxes = r.boxes.data.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy()
        for b, k in zip(boxes, kpts):
            box, score = b[:4].copy(), float(b[4])
            k = k.copy()
            if flip:
                box = np.array([width - box[2], box[1], width - box[0], box[3]])
                k = k[FLIP_IDX]
                k[:, 0] = width - k[:, 0]
            dets.append({"box": box, "conf": score, "kpts": k})
    return merge_detections(dets)


def merge_detections(dets, oks_thr=0.5, iou_thr=0.7):
    """Gabungkan deteksi yang merupakan orang yang sama (dari pass berbeda)."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    kept = []
    for d in dets:
        for k in kept:
            if oks(k["kpts"], d["kpts"], k["box"]) > oks_thr or (
                    box_iou(k["box"], d["box"]) > iou_thr and oks(k["kpts"], d["kpts"], k["box"]) > 0.2):
                # rata-rata keypoint berbobot confidence -> lebih stabil
                w1, w2 = k["kpts"][:, 2:3], d["kpts"][:, 2:3]
                xy = (k["kpts"][:, :2] * w1 + d["kpts"][:, :2] * w2) / np.maximum(w1 + w2, 1e-6)
                k["kpts"] = np.concatenate([xy, np.maximum(w1, w2)], 1)
                break
        else:
            kept.append({**d, "kpts": d["kpts"].copy()})
    return kept


# --------------------------------------------------------------------------- pelacakan
class Track:
    def __init__(self, tid, det, frame_idx):
        self.id = tid
        self.box = det["box"].copy()
        self.kpts = det["kpts"].copy()
        self.vel = np.zeros(2)
        self.last_frame = frame_idx
        self.hits = 1

    def predicted(self, frame_idx):
        """Posisi kotak & keypoint yang diprediksi (kecepatan konstan, diredam)."""
        dt = min(frame_idx - self.last_frame, 10)
        shift = self.vel * dt
        box = self.box + np.array([shift[0], shift[1], shift[0], shift[1]])
        kpts = self.kpts.copy()
        kpts[:, :2] += shift
        return box, kpts

    def update(self, det, frame_idx):
        dt = max(frame_idx - self.last_frame, 1)
        c_old = (self.box[:2] + self.box[2:]) / 2
        c_new = (det["box"][:2] + det["box"][2:]) / 2
        self.vel = 0.7 * self.vel + 0.3 * (c_new - c_old) / dt
        self.box = det["box"].copy()
        # keypoint confidence rendah tidak menimpa posisi lama yang lebih yakin
        k = det["kpts"].copy()
        weak = k[:, 2] < 0.3
        k[weak, :2] = np.where(self.kpts[weak, 2:3] >= 0.3, self.kpts[weak, :2], k[weak, :2])
        self.kpts = k
        self.last_frame = frame_idx
        self.hits += 1


class PoseTracker:
    """Pelacak dua tahap: deteksi kuat dulu, lalu deteksi lemah untuk track yang tersisa."""

    def __init__(self, high_conf=0.4, max_age=60, min_sim=0.15):
        self.high_conf, self.max_age, self.min_sim = high_conf, max_age, min_sim
        self.tracks = []
        self.next_id = 1

    def _match(self, tracks, dets, frame_idx):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        sim = np.zeros((len(tracks), len(dets)))
        for i, t in enumerate(tracks):
            pbox, pkpts = t.predicted(frame_idx)
            for j, d in enumerate(dets):
                sim[i, j] = 0.5 * box_iou(pbox, d["box"]) + 0.5 * oks(pkpts, d["kpts"], pbox)
        rows, cols = linear_sum_assignment(-sim)
        matches = [(r, c) for r, c in zip(rows, cols) if sim[r, c] >= self.min_sim]
        mr, mc = {r for r, _ in matches}, {c for _, c in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mr],
                [j for j in range(len(dets)) if j not in mc])

    def update(self, dets, frame_idx):
        """Return list (track_id, det) untuk frame ini."""
        self.tracks = [t for t in self.tracks if frame_idx - t.last_frame <= self.max_age]
        high = [d for d in dets if d["conf"] >= self.high_conf]
        low = [d for d in dets if d["conf"] < self.high_conf]
        out = []

        m1, rest_t, rest_high = self._match(self.tracks, high, frame_idx)
        for ti, di in m1:
            self.tracks[ti].update(high[di], frame_idx)
            out.append((self.tracks[ti].id, high[di]))

        remaining = [self.tracks[i] for i in rest_t]
        m2, _, _ = self._match(remaining, low, frame_idx)
        for ti, di in m2:
            remaining[ti].update(low[di], frame_idx)
            out.append((remaining[ti].id, low[di]))

        for di in rest_high:  # hanya deteksi kuat yang boleh membuat ID baru
            d = high[di]
            # jangan buat ID baru untuk deteksi yang tumpang-tindih dengan pose yang sudah dipakai
            if any(oks(d["kpts"], o["kpts"], o["box"]) > 0.5 for _, o in out):
                continue
            t = Track(self.next_id, d, frame_idx)
            self.next_id += 1
            self.tracks.append(t)
            out.append((t.id, d))
        return out


# --------------------------------------------------------------------------- pasca-proses (mode video)
def fill_gaps(raw, kp_conf, max_gap):
    """raw: (T, 17, 3) dengan NaN untuk frame tanpa deteksi.
    Return (kpts (T,17,3), status (T,17))."""
    T = raw.shape[0]
    kpts = raw.copy()
    status = np.full((T, 17), MISSING, dtype=np.int8)
    present = ~np.isnan(raw[:, 0, 0])
    for j in range(17):
        obs = present & (raw[:, j, 2] >= kp_conf)
        status[obs, j] = OBSERVED
        idx = np.flatnonzero(obs)
        if len(idx) == 0:
            status[present, j] = LOW_CONF
            continue
        for t in range(T):
            if obs[t]:
                continue
            p = idx[idx < t]
            n = idx[idx > t]
            p = p[-1] if len(p) else None
            n = n[0] if len(n) else None
            if p is not None and n is not None and n - p <= max_gap:
                a = (t - p) / (n - p)
                kpts[t, j, :2] = (1 - a) * raw[p, j, :2] + a * raw[n, j, :2]
                if not present[t]:
                    kpts[t, j, 2] = 0.0
                status[t, j] = INTERPOLATED
            elif present[t]:
                status[t, j] = LOW_CONF  # pakai tebakan model apa adanya, tidak digambar
            # di luar jangkauan / ujung track tanpa deteksi: biarkan MISSING
    return kpts, status


def smooth_track(kpts, status, fps):
    """One Euro filter per track; keypoint yang hilang tidak ikut mengacaukan state filter."""
    out = kpts.copy()
    filt = None
    for t in range(len(kpts)):
        valid = status[t] != MISSING
        if not valid.any():
            filt = None
            continue
        xy = kpts[t, :, :2].copy()
        if filt is None:
            filt = OneEuroFilter()
        if filt.x_prev is not None:
            xy[~valid] = filt.x_prev[~valid]
        else:
            xy[~valid] = xy[valid].mean(0)
        out[t, :, :2] = filt(xy, t / fps)
    return out


# --------------------------------------------------------------------------- gambar
def draw_pose(frame, kpts, status, person_id):
    """status: OBSERVED / INTERPOLATED digambar; interpolasi = lingkaran kosong & garis abu-abu."""
    shown = {i: (int(round(x)), int(round(y))) for i, (x, y, _) in enumerate(kpts)
             if status[i] in (OBSERVED, INTERPOLATED)}
    for a, b in SKELETON:
        if a in shown and b in shown:
            solid = status[a] == OBSERVED and status[b] == OBSERVED
            cv2.line(frame, shown[a], shown[b], (255, 255, 255) if solid else (150, 150, 150),
                     2 if solid else 1, cv2.LINE_AA)
    for idx, p in shown.items():
        name = LANDMARK_NAMES[idx]
        color = (0, 140, 255) if name.startswith("left") else (255, 120, 0) if name.startswith("right") else (0, 220, 0)
        cv2.circle(frame, p, 4, color, -1 if status[idx] == OBSERVED else 1, cv2.LINE_AA)
    if shown:
        x0 = min(p[0] for p in shown.values())
        y0 = min(p[1] for p in shown.values())
        cv2.putText(frame, f"ID {person_id}", (x0, max(y0 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    PERSON_COLORS[person_id % len(PERSON_COLORS)], 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- main
def run_video(args, cap, model, fps, width, height):
    """Mode file video: deteksi + lacak semua frame dulu, lalu isi celah, pilih orang, simpan."""
    frames, per_frame = [], []
    tracker = PoseTracker(high_conf=args.track_conf, max_age=int(args.max_age * fps))
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect(model, frame, args.imgsz, args.conf, not args.no_tta)
        per_frame.append(tracker.update(dets, len(frames)))
        frames.append(frame)
        if len(frames) % 20 == 0:
            print(f"  frame {len(frames)} ({len(frames) / (time.time() - t_start):.1f} FPS)", flush=True)
    T = len(frames)

    # kumpulkan per track
    raw = {}
    for f, items in enumerate(per_frame):
        for tid, d in items:
            raw.setdefault(tid, np.full((T, 17, 3), np.nan))[f] = d["kpts"]

    # pilih orang dominan: total (luas kotak x confidence) sepanjang video
    def score(arr):
        ok = ~np.isnan(arr[:, 0, 0])
        a = arr[ok]
        span = (np.nanmax(a[:, :, 0], 1) - np.nanmin(a[:, :, 0], 1)) * (np.nanmax(a[:, :, 1], 1) - np.nanmin(a[:, :, 1], 1))
        return float((span * a[:, :, 2].mean(1)).sum())
    ranked = sorted(raw, key=lambda tid: -score(raw[tid]))
    keep = ranked[:args.num_persons] if args.num_persons > 0 else ranked

    # nomori ulang ID 1..N dari kiri ke kanan (posisi awal)
    def first_x(tid):
        a = raw[tid]
        f = np.flatnonzero(~np.isnan(a[:, 0, 0]))[0]
        return float(np.mean(a[f, :, 0]))
    keep = sorted(keep, key=first_x)

    results = {}
    for new_id, tid in enumerate(keep, start=1):
        kpts, status = fill_gaps(raw[tid], args.kp_conf, args.max_gap)
        if not args.no_smooth:
            kpts = smooth_track(kpts, status, fps)
        results[new_id] = (kpts, status)
    dropped = [tid for tid in ranked if tid not in keep]
    if dropped:
        print(f"Track diabaikan (bukan {args.num_persons} orang utama): {len(dropped)}")

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    with open(args.csv, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["frame", "person", "landmark_id", "landmark_name", "x_px", "y_px", "z",
                    "visibility", "interpolated"])
        frames_full = 0
        for f, frame in enumerate(frames):
            n_people = 0
            for pid, (kpts, status) in results.items():
                if not (status[f] != MISSING).any():
                    continue
                n_people += 1
                draw_pose(frame, kpts[f], status[f], pid)
                for j in range(17):
                    if status[f, j] == MISSING:
                        continue
                    x, y, c = kpts[f, j]
                    w.writerow([f, pid, j, LANDMARK_NAMES[j], round(float(x), 1), round(float(y), 1), "",
                                round(float(np.nan_to_num(c)), 3), int(status[f, j] == INTERPOLATED)])
            frames_full += n_people >= len(results)
            cv2.putText(frame, f"Frame {f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            if not args.no_show:
                cv2.imshow("YOLO Pose", frame)
                if cv2.waitKey(int(1000 / fps)) & 0xFF in (ord("q"), 27):
                    break
    writer.release()

    n_interp = sum(int((s == INTERPOLATED).sum()) for _, s in results.values())
    print(f"Selesai: {T} frame dalam {time.time() - t_start:.1f} detik. "
          f"Semua {len(results)} orang ada di {frames_full}/{T} frame, {n_interp} keypoint diinterpolasi.")


def run_stream(args, cap, model, fps, width, height):
    """Mode webcam (online): tanpa interpolasi masa depan, pose terakhir ditahan sebentar."""
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracker = PoseTracker(high_conf=args.track_conf, max_age=int(args.max_age * fps))
    filters = {}
    hold = int(0.3 * fps)  # tahan pose terakhir maks 0.3 detik saat orang hilang
    f = 0
    t_start = time.time()
    with open(args.csv, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["frame", "person", "landmark_id", "landmark_name", "x_px", "y_px", "z",
                    "visibility", "interpolated"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            matched = dict(tracker.update(detect(model, frame, args.imgsz, args.conf, not args.no_tta), f))
            for t in tracker.tracks:
                if f - t.last_frame > hold:
                    continue
                kpts = t.kpts.copy()
                status = np.where(kpts[:, 2] >= args.kp_conf, OBSERVED, LOW_CONF)
                if t.id not in matched:
                    status[status == OBSERVED] = INTERPOLATED  # ditahan dari frame sebelumnya
                if not args.no_smooth:
                    kpts[:, :2] = filters.setdefault(t.id, OneEuroFilter())(kpts[:, :2], f / fps)
                draw_pose(frame, kpts, status, t.id)
                for j, (x, y, c) in enumerate(kpts):
                    w.writerow([f, t.id, j, LANDMARK_NAMES[j], round(float(x), 1), round(float(y), 1), "",
                                round(float(c), 3), int(status[j] == INTERPOLATED)])
            cv2.putText(frame, f"Frame {f} | {(f + 1) / max(time.time() - t_start, 1e-6):.1f} FPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            if not args.no_show:
                cv2.imshow("YOLO Pose", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            f += 1
    writer.release()


def main():
    parser = argparse.ArgumentParser(description="Deteksi keypoint tubuh dengan YOLO-Pose")
    parser.add_argument("--input", default="video_sample.mp4", help="path video atau indeks webcam (mis. 0)")
    parser.add_argument("--output", default="output_yolo_pose.mp4", help="path video hasil anotasi")
    parser.add_argument("--csv", default="keypoints_yolo.csv", help="path file CSV koordinat keypoint")
    parser.add_argument("--model", default="yolo26m-pose.pt",
                        help="yolo26{n,s,m,l,x}-pose.pt (m lebih tahan oklusi daripada s)")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="resolusi inferensi; video kecil diperbesar agar orang tertutup tetap terdeteksi")
    parser.add_argument("--conf", type=float, default=0.1,
                        help="ambang confidence deteksi (rendah, karena deteksi lemah hanya melanjutkan track)")
    parser.add_argument("--track-conf", type=float, default=0.4, help="confidence minimum untuk membuat ID baru")
    parser.add_argument("--kp-conf", type=float, default=0.3, help="confidence minimum keypoint dianggap terlihat")
    parser.add_argument("--max-age", type=float, default=2.0, help="detik track dipertahankan saat orang hilang")
    parser.add_argument("--max-gap", type=int, default=45, help="celah maksimum (frame) yang boleh diinterpolasi")
    parser.add_argument("--num-persons", type=int, default=2,
                        help="jumlah orang utama yang disimpan (0 = semua); hanya mode video")
    parser.add_argument("--no-tta", action="store_true", help="matikan deteksi ganda (asli + cermin); 2x lebih cepat")
    parser.add_argument("--no-smooth", action="store_true", help="matikan smoothing keypoint")
    parser.add_argument("--no-show", action="store_true", help="jangan tampilkan jendela preview")
    args = parser.parse_args()

    source = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Gagal membuka video: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    model = YOLO(args.model)

    if isinstance(source, int):
        run_stream(args, cap, model, fps, width, height)
    else:
        run_video(args, cap, model, fps, width, height)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Video hasil : {args.output}")
    print(f"Koordinat   : {args.csv}")


if __name__ == "__main__":
    main()
