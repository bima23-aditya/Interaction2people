"""
Ekstraksi keypoint dataset (data_interaction) dengan YOLO-Pose + visualisasi & laporan kualitas.

Tujuan: memeriksa kualitas keypoint SEBELUM training, video per video.

Pemakaian:
    python extract_keypoints.py                                  # semua video (GPU otomatis)
    python extract_keypoints.py --only kick                      # hanya 1 kelas
    python extract_keypoints.py --only 13_3_2                    # hanya 1 video
    python extract_keypoints.py --model yolo26s-pose.pt --imgsz 640
    python extract_keypoints.py --skip-existing                  # lanjutkan yang belum selesai

Output:
    keypoints/<split>/<kelas>/<video>_keypoints.csv   -> input train_lstm.py (format sama persis)
    keypoints_vis/<split>/<kelas>/<video>.mp4         -> video visualisasi per klip
    (<split> = data_train / data_uji; nama folder kelas dinormalisasi, mis. 'Kicking New' -> 'kick')
    keypoints_vis/laporan_kualitas.csv        -> ringkasan kualitas, urut dari yang paling jelek

Cara membaca video visualisasi:
    - Orang A (cyan) & B (magenta) = 2 orang yang DIPAKAI training (pemilihan memakai fungsi
      yang sama dengan train_lstm.py). Orang lain (penonton) digambar abu-abu tipis = diabaikan.
    - Warna titik keypoint = confidence: hijau >= 0.5, kuning 0.3-0.5, merah < 0.3 (rusak/tebakan).
    - Timeline bawah (baris A & B), satu kolom per frame:
        hijau  = bagus
        kuning = sebagian keypoint tubuh confidence rendah (tertutup / blur)
        ungu   = lompatan posisi (kemungkinan ID tertukar atau salah deteksi)
        merah  = orang tidak terdeteksi (nanti diisi interpolasi saat training)
      Garis putih = posisi frame saat ini.
"""
import argparse
import csv
import glob
import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import train_lstm as tl

LANDMARK_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
BODY = np.arange(5, 17)  # bahu s/d pergelangan kaki (wajah tidak dinilai)
SLOT_COLORS = [(255, 255, 0), (255, 0, 255)]  # A = cyan, B = magenta (BGR)
SLOT_NAMES = ["A", "B"]

# status per frame per orang (urutan = tingkat keparahan)
OK, PARTIAL, JUMP, MISSING = 0, 1, 2, 3
STATUS_COLORS = {OK: (80, 200, 80), PARTIAL: (0, 210, 255), JUMP: (200, 60, 200), MISSING: (40, 40, 230)}
STATUS_TEXT = {PARTIAL: "kp lemah", JUMP: "lompatan", MISSING: "hilang"}

CSV_HEADER = (["frame", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_conf"]
              + [f"kp{i}_{c}" for i in range(17) for c in ("x", "y", "conf")] + ["fps"])


# =========================================================================== ekstraksi
def extract_video(model, path, args):
    """Return frames (list BGR), dets per frame: list of (track_id, box(4), conf, kpts(17,3)), fps."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"gagal membuka {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, dets = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # persist=False di frame pertama -> tracker di-reset untuk tiap video baru
        r = model.track(frame, persist=len(frames) > 0, conf=args.conf, imgsz=args.imgsz,
                        tracker="bytetrack.yaml", device=args.device, verbose=False)[0]
        items = []
        if r.keypoints is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            kpts = r.keypoints.data.cpu().numpy()
            ids = (r.boxes.id.int().cpu().tolist() if r.boxes.id is not None
                   else [-1 - i for i in range(len(boxes))])
            items = list(zip(ids, boxes, confs, kpts))
        frames.append(frame)
        dets.append(items)
    cap.release()
    return frames, dets, fps


def save_csv(dets, path, fps):
    """fps disimpan per baris -> train_lstm.py me-resample video non-30 FPS ke 30 FPS."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for fi, items in enumerate(dets):
            for tid, b, c, k in items:
                w.writerow([fi, tid, *np.round(b, 1).tolist(), round(float(c), 3),
                            *[round(float(v), 3 if j % 3 == 2 else 1) for j, v in enumerate(k.reshape(-1))],
                            round(float(fps), 3)])


# =========================================================================== analisis kualitas
def analyse(dets, T, args):
    """Pilih 2 orang persis seperti train_lstm.py lalu nilai tiap frame.

    Return kpts (T,2,17,3), boxes (T,2,4), slot_tid (T,2), status (T,2)."""
    rows = [(f, tid, b, k) for f, items in enumerate(dets) for tid, b, _, k in items]
    if rows:
        frame = np.array([r[0] for r in rows])
        tid = np.array([r[1] for r in rows])
        box = np.array([r[2] for r in rows], dtype=np.float64)
        kp = np.array([r[3] for r in rows])
        kpts, boxes = tl.select_two_persons_arrays(frame, tid, box, kp, T)
    else:
        kpts = np.full((T, 2, 17, 3), np.nan, np.float32)
        boxes = np.full((T, 2, 4), np.nan, np.float32)

    # track_id mana yang masuk slot (dicocokkan lewat kotak)
    slot_tid = np.full((T, 2), np.nan)
    for f, items in enumerate(dets):
        for s in range(2):
            if np.isnan(boxes[f, s, 0]):
                continue
            for t, b, _, _ in items:
                if np.allclose(b, boxes[f, s], atol=0.05):
                    slot_tid[f, s] = t
                    break

    status = np.full((T, 2), OK, dtype=np.int8)
    present = ~np.isnan(boxes[:, :, 0])
    heights = (boxes[..., 3] - boxes[..., 1])[present]
    ref_h = float(np.median(heights)) if len(heights) else 1.0
    centers = (boxes[..., :2] + boxes[..., 2:]) / 2
    for s in range(2):
        for f in range(T):
            if not present[f, s]:
                status[f, s] = MISSING
                continue
            low = (kpts[f, s, BODY, 2] < args.kp_conf).mean()
            if low > args.max_low_frac:
                status[f, s] = PARTIAL
            if f > 0 and present[f - 1, s]:
                d = np.linalg.norm(centers[f, s] - centers[f - 1, s]) / ref_h
                if d > args.jump:
                    status[f, s] = JUMP
    return kpts, boxes, slot_tid, status


def segments(mask):
    """Boolean array -> list (awal, akhir) rentang frame bernilai True."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[splits + 1]]
    ends = np.r_[idx[splits], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


# klip yang wajar hanya berisi 1 orang: pointing (di dataset), random (bukan interaksi)
SINGLE_PERSON_CLASSES = {"pointting", "random"}


def summarize(name, cls, dets, kpts, slot_tid, status, args):
    T = len(status)
    present = status != MISSING
    # klip 1 orang (pointing): orang ke-2 yang (hampir) tidak pernah muncul bukan kerusakan
    slots = [0, 1]
    if cls in SINGLE_PERSON_CLASSES and T:
        seen = present.mean(0)
        if seen.min() < 0.05:
            slots = [int(seen.argmax())]
            status = status.copy()
            status[:, 1 - slots[0]] = OK
            present = present.copy()
            present[:, 1 - slots[0]] = present[:, slots[0]]
    both = present.all(1)
    conf_body = kpts[:, :, BODY, 2][present]
    longest_gap = max([e - s + 1 for p in range(2) for s, e in segments(~present[:, p])] or [0])
    n_jumps = int((status == JUMP).sum())
    pct_partial = float((status == PARTIAL).sum() / max(present.sum(), 1))
    id_changes = 0
    for s in range(2):
        t = slot_tid[:, s][~np.isnan(slot_tid[:, s])]
        id_changes += int((np.diff(t) != 0).sum())
    extra = int(sum(max(len(items) - 2, 0) > 0 for items in dets))

    problems = [] if len(slots) == 2 else [f"klip 1 orang ({SLOT_NAMES[slots[0]]})"]
    for s in slots:
        for code in (MISSING, JUMP, PARTIAL):
            segs = [(a, b) for a, b in segments(status[:, s] == code)
                    if code == JUMP or b - a + 1 >= args.min_seg]
            if segs:
                txt = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in segs[:6])
                more = f" (+{len(segs) - 6})" if len(segs) > 6 else ""
                problems.append(f"{SLOT_NAMES[s]} {STATUS_TEXT[code]}: {txt}{more}")

    pct_both = float(both.mean()) if T else 0.0
    if T == 0 or pct_both < 0.6 or longest_gap > 30 or n_jumps > 3 or pct_partial > 0.4:
        verdict = "JELEK"
    elif pct_both < 0.9 or n_jumps > 0 or pct_partial > 0.15 or longest_gap > 10:
        verdict = "CEK"
    else:
        verdict = "BAGUS"
    return {
        "status": verdict, "kelas": cls, "video": name, "frame": T,
        "pct_2_orang": round(pct_both * 100, 1),
        "pct_A_hilang": round(float((~present[:, 0]).mean()) * 100, 1) if T else 100.0,
        "pct_B_hilang": round(float((~present[:, 1]).mean()) * 100, 1) if T else 100.0,
        "celah_terpanjang": longest_gap,
        "conf_tubuh_rata2": round(float(np.nanmean(conf_body)), 3) if np.isfinite(conf_body).any() else 0.0,
        "pct_kp_lemah": round(pct_partial * 100, 1),
        "lompatan": n_jumps, "ganti_track_id": id_changes, "frame_ada_penonton": extra,
        "masalah": " | ".join(problems),
    }


# =========================================================================== visualisasi
def kp_color(c):
    return (60, 220, 60) if c >= 0.5 else (0, 220, 255) if c >= 0.3 else (40, 40, 240)


def draw_person(img, k, sc, color, thick, label=None, dim=False):
    pts = [(int(x * sc), int(y * sc)) for x, y, _ in k]
    for a, b in SKELETON:
        if dim:
            cv2.line(img, pts[a], pts[b], (130, 130, 130), 1, cv2.LINE_AA)
        else:
            weak = min(k[a, 2], k[b, 2]) < 0.3
            cv2.line(img, pts[a], pts[b], color, 1 if weak else thick, cv2.LINE_AA)
    if dim:
        return
    for j, p in enumerate(pts):
        cv2.circle(img, p, 4, kp_color(k[j, 2]), -1, cv2.LINE_AA)
        cv2.circle(img, p, 4, (0, 0, 0), 1, cv2.LINE_AA)
    if label:
        x0 = min(p[0] for p in pts)
        y0 = min(p[1] for p in pts)
        cv2.putText(img, label, (x0, max(y0 - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x0, max(y0 - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def build_timeline(status, width):
    T = len(status)
    row_h, pad, lab = 14, 4, 22
    strip = np.full((2 * row_h + 3 * pad, width, 3), 30, np.uint8)
    xs = np.linspace(lab, width - pad, T + 1).astype(int)
    for s in range(2):
        y0 = pad + s * (row_h + pad)
        cv2.putText(strip, SLOT_NAMES[s], (4, y0 + row_h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    SLOT_COLORS[s], 1, cv2.LINE_AA)
        for f in range(T):
            cv2.rectangle(strip, (xs[f], y0), (max(xs[f + 1] - 1, xs[f]), y0 + row_h),
                          STATUS_COLORS[int(status[f, s])], -1)
    return strip, xs


def render(frames, dets, kpts, boxes, slot_tid, status, info, out_path, fps, args):
    h, w = frames[0].shape[:2]
    sc = args.display_width / w
    W, H = args.display_width, int(round(h * sc))
    strip, xs = build_timeline(status, W)
    legend_h = 22
    out_h = H + strip.shape[0] + legend_h
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, out_h))
    for f, frame in enumerate(frames):
        img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)
        # orang yang tidak dipakai training (penonton)
        used = {slot_tid[f, s] for s in range(2) if not np.isnan(slot_tid[f, s])}
        for tid, b, _, k in dets[f]:
            if tid not in used:
                draw_person(img, k, sc, None, 1, dim=True)
        for s in range(2):
            if np.isnan(boxes[f, s, 0]):
                continue
            b = (boxes[f, s] * sc).astype(int)
            st = int(status[f, s])
            cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), STATUS_COLORS[st] if st != OK else SLOT_COLORS[s], 1)
            tid = "" if np.isnan(slot_tid[f, s]) else f" id{int(slot_tid[f, s])}"
            draw_person(img, kpts[f, s], sc, SLOT_COLORS[s], 2, label=f"{SLOT_NAMES[s]}{tid}")

        # info atas
        flags = [f"{SLOT_NAMES[s]} {STATUS_TEXT[int(status[f, s])]}" for s in range(2) if status[f, s] != OK]
        head = f"{info['split']} | {info['kelas']} | {info['video']} | frame {f}/{len(frames) - 1} | {info['status']}"
        cv2.rectangle(img, (0, 0), (W, 24 if not flags else 46), (0, 0, 0), -1)
        cv2.putText(img, head, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if flags:
            cv2.putText(img, "MASALAH: " + ", ".join(flags), (6, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (60, 60, 255), 1, cv2.LINE_AA)

        tl_img = strip.copy()
        cx = (xs[f] + xs[f + 1]) // 2
        cv2.line(tl_img, (cx, 0), (cx, tl_img.shape[0] - 1), (255, 255, 255), 2)
        legend = np.full((legend_h, W, 3), 20, np.uint8)
        x = 6
        for st, txt in [(OK, "bagus"), (PARTIAL, "kp lemah"), (JUMP, "lompatan"), (MISSING, "hilang")]:
            cv2.rectangle(legend, (x, 6), (x + 12, 16), STATUS_COLORS[st], -1)
            cv2.putText(legend, txt, (x + 16, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
            x += 30 + 8 * len(txt)
        cv2.putText(legend, "titik: hijau>=.5 kuning>=.3 merah<.3", (x + 10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (220, 220, 220), 1, cv2.LINE_AA)
        writer.write(np.vstack([img, tl_img, legend]))
    writer.release()


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Ekstraksi keypoint dataset + visualisasi kualitas")
    ap.add_argument("--data", default="data_interaction", help="folder dataset video (subfolder per kelas)")
    ap.add_argument("--out", default="keypoints", help="folder CSV keypoint (input train_lstm.py)")
    ap.add_argument("--vis", default="keypoints_vis", help="folder video visualisasi & laporan")
    ap.add_argument("--model", default="yolo26m-pose.pt", help="model YOLO-Pose (m = tahan oklusi, cocok di GPU)")
    ap.add_argument("--imgsz", type=int, default=640, help="resolusi inferensi YOLO")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence minimum deteksi orang")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | 0")
    ap.add_argument("--kp-conf", type=float, default=0.3, help="keypoint di bawah ini dianggap lemah")
    ap.add_argument("--max-low-frac", type=float, default=0.25,
                    help="frame ditandai 'kp lemah' jika bagian keypoint tubuh lemah melebihi ini")
    ap.add_argument("--jump", type=float, default=0.25,
                    help="perpindahan pusat kotak per frame (x tinggi badan) yang dianggap lompatan")
    ap.add_argument("--min-seg", type=int, default=3, help="rentang masalah lebih pendek dari ini tidak dilaporkan")
    ap.add_argument("--display-width", type=int, default=800, help="lebar video visualisasi")
    ap.add_argument("--only", help="hanya proses kelas atau nama video yang mengandung teks ini")
    ap.add_argument("--skip-existing", action="store_true", help="lewati video yang CSV & visualisasinya sudah ada")
    ap.add_argument("--no-vis", action="store_true", help="tanpa video visualisasi (lebih cepat)")
    args = ap.parse_args()

    if args.device == "auto":
        args.device = 0 if torch.cuda.is_available() else "cpu"
    dev_name = torch.cuda.get_device_name(0) if args.device != "cpu" else "CPU"
    print(f"Device: {dev_name} | model {args.model} @ {args.imgsz}")

    # data_interaction/<split>/<kelas>/video (mis. data_train, data_uji) atau data_interaction/<kelas>/video
    videos = sorted(p for p in glob.glob(os.path.join(args.data, "**", "*"), recursive=True)
                    if p.lower().endswith((".avi", ".mp4", ".mov", ".mkv")))
    if args.only:
        videos = [p for p in videos if args.only.lower() in p.lower()]
    if not videos:
        raise SystemExit(f"Tidak ada video di {args.data}")
    print(f"{len(videos)} video akan diproses\n")

    model = YOLO(args.model)
    os.makedirs(args.vis, exist_ok=True)
    report_path = os.path.join(args.vis, "laporan_kualitas.csv")
    # laporan lama dipertahankan untuk video yang tidak diproses ulang
    report = {}
    if os.path.exists(report_path):
        with open(report_path, newline="", encoding="utf-8-sig") as f:
            report = {(r["split"], r["kelas"], r["video"]): r for r in csv.DictReader(f) if "split" in r}

    t_all = time.time()
    for i, path in enumerate(videos, 1):
        folder = os.path.dirname(path)
        cls = tl.canonical_class(os.path.basename(folder))  # 'Kicking New' -> 'kick'
        split = os.path.relpath(os.path.dirname(folder), args.data)
        split = "" if split == "." else split
        name = os.path.splitext(os.path.basename(path))[0]
        if cls is None:
            print(f"[{i}/{len(videos)}] DILEWATI {path}: folder '{os.path.basename(folder)}' bukan kelas yang dikenal")
            continue
        csv_path = os.path.join(args.out, split, cls, f"{name}_keypoints.csv")
        vis_path = os.path.join(args.vis, split, cls, f"{name}.mp4")
        if args.skip_existing and os.path.exists(csv_path) and (args.no_vis or os.path.exists(vis_path)):
            continue
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        os.makedirs(os.path.dirname(vis_path), exist_ok=True)

        t0 = time.time()
        frames, dets, fps = extract_video(model, path, args)
        if not frames:
            print(f"[{i}/{len(videos)}] {split}/{cls}/{name}: video kosong, dilewati")
            continue
        save_csv(dets, csv_path, fps)
        kpts, boxes, slot_tid, status = analyse(dets, len(frames), args)
        info = {"split": split, **summarize(name, cls, dets, kpts, slot_tid, status, args)}
        report[(split, cls, name)] = info
        if not args.no_vis:
            render(frames, dets, kpts, boxes, slot_tid, status, info, vis_path, fps, args)
        print(f"[{i}/{len(videos)}] {info['status']:5s} {split}/{cls}/{name}  {len(frames)} frame, "
              f"2 orang {info['pct_2_orang']}%, lompatan {info['lompatan']}, "
              f"conf {info['conf_tubuh_rata2']}  ({time.time() - t0:.1f}s)"
              + (f"\n           {info['masalah']}" if info["masalah"] else ""))

    order = {"JELEK": 0, "CEK": 1, "BAGUS": 2}
    rows = sorted(report.values(), key=lambda r: (r["split"], order.get(r["status"], 3), float(r["pct_2_orang"])))
    if not rows:
        raise SystemExit("Tidak ada video yang diproses.")
    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    counts = {k: sum(r["status"] == k for r in rows) for k in order}
    print(f"\nSelesai dalam {time.time() - t_all:.0f} detik. "
          f"BAGUS {counts['BAGUS']} | CEK {counts['CEK']} | JELEK {counts['JELEK']}")
    print(f"CSV keypoint      : {args.out}/<split>/<kelas>/")
    print(f"Video visualisasi : {args.vis}/<split>/<kelas>/")
    print(f"Laporan kualitas  : {report_path}")


if __name__ == "__main__":
    main()
