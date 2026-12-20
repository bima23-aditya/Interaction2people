"""
Deteksi keypoint tubuh (pose estimation) menggunakan MediaPipe Pose Landmarker.

Pemakaian:
    python pose_detection.py                       # pakai video_sample.mp4
    python pose_detection.py --input video.mp4 --output hasil.mp4 --no-show
    python pose_detection.py --model pose_landmarker_heavy.task   # paling akurat, lebih lambat
    python pose_detection.py --input 0             # pakai webcam

Model (33 keypoint tubuh), unduh dari:
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{lite,full,heavy}/float16/latest/pose_landmarker_{lite,full,heavy}.task

Peningkatan akurasi yang dipakai:
  1. Deteksi tambahan pada potongan (tile) kiri & kanan frame. Detektor MediaPipe sering
     melewatkan orang kedua di frame penuh; pada potongan, tiap orang tampak lebih besar
     sehingga lebih mudah ditemukan (video_sample: 2 orang di ~290/459 frame vs ~198/459).
  2. Penghapusan pose ganda (dua kerangka di orang yang sama).
  3. Pencocokan ID orang antar-frame (berdasarkan posisi), agar ID tidak tertukar.
  4. Smoothing One Euro Filter per keypoint untuk meredam getaran (jitter).
"""
import argparse
import csv
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Nama ke-33 keypoint MediaPipe Pose (urut sesuai indeks)
LANDMARK_NAMES = [lm.name.lower() for lm in vision.PoseLandmark]
# Pasangan keypoint yang membentuk kerangka
POSE_CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]
PERSON_COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0)]


class OneEuroFilter:
    """Filter penghalus sinyal: halus saat diam, responsif saat bergerak cepat."""

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PoseTracker:
    """Memberi ID tetap ke tiap orang (pencocokan posisi terdekat) + smoothing keypoint."""

    def __init__(self, smooth=True, max_missing=15, max_dist=0.25):
        self.smooth = smooth
        self.max_missing = max_missing  # frame boleh hilang sebelum ID dihapus
        self.max_dist = max_dist  # jarak maksimum (relatif lebar frame) untuk dianggap orang yang sama
        self.tracks = {}  # id -> dict(center, filter, missing)
        self.next_id = 0

    @staticmethod
    def _center(pts):
        # pusat badan = rata-rata bahu & pinggul (indeks 11, 12, 23, 24)
        return pts[[11, 12, 23, 24], :2].mean(axis=0)

    def update(self, poses, t):
        """poses: list array (33, 4) [x, y, z, visibility]. Return list (id, array)."""
        centers = [self._center(p) for p in poses]
        pairs = sorted(
            (np.linalg.norm(c - tr["center"]), i, tid)
            for i, c in enumerate(centers) for tid, tr in self.tracks.items()
        )
        assigned, used, out = {}, set(), []
        for dist, i, tid in pairs:  # pencocokan greedy dari jarak terdekat
            if dist > self.max_dist or i in assigned or tid in used:
                continue
            assigned[i] = tid
            used.add(tid)
        for i, pts in enumerate(poses):
            tid = assigned.get(i)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"filter": OneEuroFilter()}
                used.add(tid)
            tr = self.tracks[tid]
            tr["center"], tr["missing"] = centers[i], 0
            if self.smooth:
                pts = pts.copy()
                pts[:, :3] = tr["filter"](pts[:, :3], t)
            out.append((tid, pts))
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]
        return out


TILE_FRACTION = 0.6  # lebar tiap potongan relatif terhadap lebar frame


def to_array(landmarks):
    """Ubah list landmark MediaPipe menjadi array (33, 4): x, y, z, visibility."""
    return np.array([[lm.x, lm.y, lm.z, lm.visibility or 0.0] for lm in landmarks])


def remove_duplicates(poses, aspect, thresh=0.5):
    """Hapus pose ganda (dua kerangka di orang yang sama), simpan yang visibility-nya lebih tinggi.

    Dua pose dianggap sama jika jarak antar keypoint-nya (median dari 33 titik, atau rata-rata
    bahu & pinggul) < thresh x panjang badan. Ambang relatif ini membuat orang yang dekat kamera
    (kerangka besar) maupun yang jauh (kerangka kecil) diperlakukan adil.
    aspect = lebar / tinggi frame, agar jarak x dan y sebanding (koordinat MediaPipe ternormalisasi).
    """
    torso = [11, 12, 23, 24]
    scale = np.array([aspect, 1.0])

    def torso_len(p):
        xy = p[:, :2] * scale
        return np.linalg.norm(xy[[11, 12]].mean(axis=0) - xy[[23, 24]].mean(axis=0)) + 1e-6

    def is_same(a, b):
        dist = np.linalg.norm((a[:, :2] - b[:, :2]) * scale, axis=1)
        size = max(torso_len(a), torso_len(b))
        return min(np.median(dist), dist[torso].mean()) < thresh * size

    poses = sorted(poses, key=lambda p: -p[:, 3].mean())
    kept = []
    for p in poses:
        if not any(is_same(p, k) for k in kept):
            kept.append(p)
    return kept


def draw_pose(frame, pts, person_id, min_visibility=0.5):
    """Gambar kerangka dan keypoint ke frame (BGR). pts: array (33, 4) koordinat ternormalisasi."""
    h, w = frame.shape[:2]
    points = {i: (int(x * w), int(y * h)) for i, (x, y, _, v) in enumerate(pts) if v >= min_visibility}

    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (255, 255, 255), 2, cv2.LINE_AA)

    for idx, (x, y) in points.items():
        # warna: kiri = oranye, kanan = biru, tengah (wajah/hidung) = hijau
        name = LANDMARK_NAMES[idx]
        color = (0, 140, 255) if name.startswith("left") else (255, 120, 0) if name.startswith("right") else (0, 220, 0)
        cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)

    if points:
        x0 = min(p[0] for p in points.values())
        y0 = min(p[1] for p in points.values())
        cv2.putText(frame, f"ID {person_id}", (x0, max(y0 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    PERSON_COLORS[person_id % len(PERSON_COLORS)], 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Deteksi keypoint tubuh dengan MediaPipe")
    parser.add_argument("--input", default="video_sample.mp4", help="path video atau indeks webcam (mis. 0)")
    parser.add_argument("--output", default="output_pose.mp4", help="path video hasil anotasi")
    parser.add_argument("--csv", default="keypoints.csv", help="path file CSV koordinat keypoint")
    parser.add_argument("--model", default="pose_landmarker_full.task",
                        help="path model .task (lite = cepat, full = seimbang, heavy = paling akurat)")
    parser.add_argument("--num-poses", type=int, default=2, help="jumlah orang maksimum yang dideteksi")
    parser.add_argument("--detection-conf", type=float, default=0.5, help="ambang deteksi orang")
    parser.add_argument("--tracking-conf", type=float, default=0.5, help="ambang tracking antar-frame")
    parser.add_argument("--no-tiles", action="store_true",
                        help="matikan deteksi tambahan per potongan frame (lebih cepat ~3x, tapi orang kedua lebih sering terlewat)")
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
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    common = dict(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        min_pose_detection_confidence=args.detection_conf,
        min_pose_presence_confidence=args.detection_conf,
    )
    # Landmarker utama untuk frame penuh (mode VIDEO, memakai tracking antar-frame)
    landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        running_mode=vision.RunningMode.VIDEO, num_poses=args.num_poses,
        min_tracking_confidence=args.tracking_conf, **common))
    # Landmarker untuk potongan frame (mode IMAGE, tiap potongan dideteksi mandiri)
    tile_landmarker = None if args.no_tiles else vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(running_mode=vision.RunningMode.IMAGE, num_poses=1, **common))
    tile_w = int(width * TILE_FRACTION)
    tile_offsets = (0, width - tile_w)  # potongan kiri & kanan (saling tumpang tindih)
    tracker = PoseTracker(smooth=not args.no_smooth)

    csv_file = open(args.csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "person", "landmark_id", "landmark_name", "x_px", "y_px", "z", "visibility"])

    frame_idx = 0
    detected_frames = 0
    t_start = time.time()

    with landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # MediaPipe butuh RGB dan timestamp (ms) yang terus naik
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            poses = [to_array(person) for person in result.pose_landmarks]

            if tile_landmarker is not None:
                for x0 in tile_offsets:
                    tile = np.ascontiguousarray(rgb[:, x0:x0 + tile_w])
                    tile_result = tile_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=tile))
                    for person in tile_result.pose_landmarks:
                        pts = to_array(person)
                        pts[:, 0] = (pts[:, 0] * tile_w + x0) / width  # kembalikan ke koordinat frame penuh
                        poses.append(pts)

            poses = remove_duplicates(poses, width / height)[:args.num_poses]
            if poses:
                detected_frames += 1
            for person_id, pts in tracker.update(poses, timestamp_ms / 1000.0):
                draw_pose(frame, pts, person_id)
                for lm_id, (x, y, z, v) in enumerate(pts):
                    csv_writer.writerow([frame_idx, person_id, lm_id, LANDMARK_NAMES[lm_id],
                                         round(x * width, 1), round(y * height, 1), round(z, 4), round(v, 3)])

            elapsed = time.time() - t_start
            cv2.putText(frame, f"Frame {frame_idx} | {(frame_idx + 1) / max(elapsed, 1e-6):.1f} FPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            writer.write(frame)
            if not args.no_show:
                cv2.imshow("MediaPipe Pose", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):  # q / Esc untuk keluar
                    break
            frame_idx += 1

    cap.release()
    writer.release()
    csv_file.close()
    if tile_landmarker is not None:
        tile_landmarker.close()
    cv2.destroyAllWindows()
    print(f"Selesai: {frame_idx} frame diproses, pose terdeteksi di {detected_frames} frame.")
    print(f"Video hasil : {args.output}")
    print(f"Koordinat   : {args.csv}")


if __name__ == "__main__":
    main()
