"""
Deteksi interaksi 2 orang secara realtime (webcam) atau dari video, memakai
YOLO-Pose (keypoint) + model LSTM hasil train_lstm.py.

Kelas: hand shake, hugging, kick, pointting, punching, push

Pemakaian:
    python realtime_lstm.py                                   # webcam 0
    python realtime_lstm.py --source 1                        # webcam lain
    python realtime_lstm.py --list-cameras                    # cek indeks webcam yang tersedia
    python realtime_lstm.py --source 1 --cam-backend msmf     # paksa backend tertentu

Windows: webcam dibuka dengan DirectShow (cepat) dan otomatis jatuh ke MSMF jika gagal.
Backend default OpenCV di Windows (MSMF) bisa 10-30 detik untuk membuka webcam ke-2.
    python realtime_lstm.py --source "dataset_interaction/punching/26_15_4.mp4"
    python realtime_lstm.py --source video.mp4 --output hasil.mp4 --log prediksi.csv
    python realtime_lstm.py --model-pose yolo26s-pose.pt --imgsz 640   # lebih akurat, lebih lambat
    python realtime_lstm.py --device cuda --model-pose yolo26m-pose.pt --imgsz 640   # pakai GPU NVIDIA

--device auto (default) otomatis memakai GPU jika tersedia (cuda / mps), selain itu CPU.
Dengan GPU, model pose yang lebih besar (s/m) tetap bisa realtime dan lebih tahan oklusi.

Tombol: q / Esc = keluar, r = reset buffer.

Cara kerja:
  - Tiap frame: YOLO-Pose mendeteksi keypoint semua orang (+ ID pelacakan ByteTrack).
  - Keypoint disimpan di buffer jendela geser (default 3.5 detik, setara panjang median klip
    dataset). Setiap --stride frame, isi buffer diproses dengan pra-proses YANG SAMA dengan
    training (pilih 2 orang utama, interpolasi, normalisasi), di-resample ke 30 FPS
    (laju video dataset) supaya fitur kecepatan tetap sebanding walau webcam lebih lambat,
    lalu diklasifikasi LSTM.
  - Probabilitas dihaluskan (EMA) agar label tidak berkedip; jika di bawah --min-prob
    ditampilkan "tidak yakin".

Pencegah false positive (LSTM tidak punya kelas "tidak ada aksi", jadi input apa pun
akan dipaksa masuk ke salah satu dari 6 kelas). Keputusan HANYA dibuat jika lolos 3 gerbang:
  1. Tubuh terlihat : bahu+pinggul dan lutut/pergelangan kaki kedua orang terdeteksi di
                      >= --min-body bagian jendela (hanya wajah / setengah badan -> ditolak),
                      DAN orang berdiri (rasio kaki/badan >= --min-standing; duduk -> ditolak).
  2. Ada gerakan    : kecepatan lengan & kaki relatif pinggul >= --min-activity
                      (tinggi badan per detik). Orang diam / duduk -> ditolak.
  3. Ada interaksi  : untuk hand shake, hugging, kick, punching, push kedua orang harus
                      sempat berjarak <= --max-dist tinggi badan (pointting dikecualikan).
Setelah lolos, label baru ditampilkan jika kelas yang sama menang --confirm kali berturut-turut.
Ambang default dikalibrasi dari dataset (semua klip aksi lolos) dan diuji pada video_sample.mp4
(2 orang duduk tanpa interaksi: 0 keputusan, sebelumnya 139 false positive).
"""
import argparse
import csv
import os
import platform
import time
import warnings
from collections import deque

# Windows: matikan "hardware transforms" Media Foundation SEBELUM cv2 di-import.
# Ini penyebab utama webcam (terutama indeks 1 / USB) lama sekali terbuka dengan backend MSMF.
if platform.system() == "Windows":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
# sembunyikan log error OpenCV saat mencoba indeks webcam yang tidak ada
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import train_lstm as tl

DATASET_FPS = 30.0
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
SLOT_COLORS = [(0, 200, 255), (255, 0, 200)]  # orang A (oranye), orang B (ungu)
CLASS_COLORS = [(80, 200, 80), (200, 120, 255), (0, 80, 255), (255, 200, 0), (0, 0, 230), (0, 160, 255)]


CAM_BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2,
                "avfoundation": cv2.CAP_AVFOUNDATION, "any": cv2.CAP_ANY}


def default_backends():
    """Urutan backend webcam yang dicoba per sistem operasi."""
    system = platform.system()
    if system == "Windows":
        return ["dshow", "msmf"]  # DirectShow jauh lebih cepat membuka kamera daripada MSMF (default OpenCV)
    if system == "Darwin":
        return ["avfoundation", "any"]
    return ["v4l2", "any"]


def open_camera(index, backend="auto", width=640, height=480, fps=30):
    """Buka webcam dengan backend yang cepat; return (cap, nama_backend)."""
    names = default_backends() if backend == "auto" else [backend]
    for name in names:
        t = time.time()
        cap = cv2.VideoCapture(index, CAM_BACKENDS[name])
        if not cap.isOpened():
            cap.release()
            continue
        # MJPG: webcam USB bisa 30 FPS di 640x480 (format mentah YUY2 sering dibatasi lebih rendah)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ambil frame terbaru, kurangi delay
        ok, _ = cap.read()
        if ok:
            print(f"Webcam {index} terbuka via {name.upper()} dalam {time.time() - t:.1f} s "
                  f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
            return cap, name
        cap.release()
    return None, None


def list_cameras(max_index=5, backend="auto"):
    """Cek webcam yang tersedia (indeks 0..max_index-1)."""
    print(f"Memeriksa webcam 0..{max_index - 1} ...")
    found = False
    for i in range(max_index):
        cap, name = open_camera(i, backend)
        if cap is not None:
            found = True
            cap.release()
    if not found:
        print("Tidak ada webcam yang bisa dibuka.")


def pick_device(name):
    """'auto' -> cuda jika ada GPU NVIDIA, lalu mps (Apple), selain itu cpu."""
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name.isdigit():
        name = f"cuda:{name}"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("GPU CUDA tidak tersedia. Pastikan driver NVIDIA & PyTorch versi CUDA terpasang "
                         "(cek: python -c \"import torch; print(torch.cuda.is_available())\"), atau pakai --device cpu.")
    return name


def load_lstm(path, device):
    ckpt = torch.load(path, weights_only=False, map_location=device)
    cfg = ckpt["config"]
    model = tl.LSTMClassifier(hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg["seq_len"], ckpt.get("classes", tl.CLASSES)


CONTACT_CLASSES = {"hand shake", "hugging", "kick", "punching", "push"}
LIMBS = [7, 8, 9, 10, 13, 14, 15, 16]  # siku, pergelangan tangan, lutut, pergelangan kaki


def body_visible(conf, kp_conf=0.3):
    """(T,2,17) -> (T,2): bahu+pinggul (min 3 dari 4) DAN min 2 titik lutut/pergelangan kaki terlihat."""
    core = (conf[:, :, [5, 6, 11, 12]] >= kp_conf).sum(2) >= 3
    legs = (conf[:, :, [13, 14, 15, 16]] >= kp_conf).sum(2) >= 2
    return core & legs


def activity(pos, conf, kp_conf=0.3):
    """Kecepatan gerak lengan & kaki relatif pinggul (tinggi badan/detik, grid 30 FPS) -> (T-1,).
    Relatif pinggul -> kamera goyang / orang bergeser sedikit tidak dihitung sebagai aksi."""
    rel = pos - pos[:, :, [11, 12]].mean(2, keepdims=True)
    v = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * DATASET_FPS  # (T-1, 2, 17)
    ok = (conf[1:] >= kp_conf) & (conf[:-1] >= kp_conf)
    v = np.where(ok, v, np.nan)[:, :, LIMBS]
    cnt = np.isfinite(v).sum(2)
    per = np.where(cnt > 0, np.nansum(v, 2) / np.maximum(cnt, 1), 0.0)  # (T-1, 2)
    return per.max(1)


def min_distance(pos, conf, present, kp_conf=0.3):
    """Jarak terdekat antara keypoint orang A dan B sepanjang jendela (satuan tinggi badan)."""
    both = (present > 0.5).all(1)
    if not both.any():
        return np.inf
    p, c = pos[both], conf[both]
    d = np.linalg.norm(p[:, 0, :, None, :] - p[:, 1, None, :, :], axis=-1)  # (T, 17, 17)
    ok = (c[:, 0, :, None] >= kp_conf) & (c[:, 1, None, :] >= kp_conf)
    return float(np.where(ok, d, np.inf).min())


def standing_ratio(pos, conf, present, kp_conf=0.3):
    """Median (panjang kaki vertikal / panjang badan vertikal) per orang -> (2,).
    Berdiri ±1.4 (dataset >= 1.13 untuk aksi kontak); duduk / jongkok / hanya setengah badan jauh lebih kecil."""
    v = conf >= kp_conf
    y = np.where(v, pos[..., 1], np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # orang tanpa titik terlihat -> NaN (wajar)
        sh = np.nanmean(y[:, :, [5, 6]], 2)
        hip = np.nanmean(y[:, :, [11, 12]], 2)
        ank = np.nanmax(y[:, :, [15, 16]], 2)  # kaki terendah (saat menendang, kaki tumpu tetap di bawah)
        torso = hip - sh
        r = (ank - hip) / np.where(torso > 1e-3, torso, np.nan)
        r[present < 0.5] = np.nan
        med = np.nanmedian(r, 0)
    return np.nan_to_num(med, nan=0.0)


def gate_stats(pos, conf, present):
    vis = body_visible(conf) & (present > 0.5)
    return {
        "body": vis.mean(0),                                  # rasio frame tubuh terlihat per orang
        "standing": standing_ratio(pos, conf, present),
        "activity": float(np.percentile(activity(pos, conf), 80)) if len(pos) > 1 else 0.0,
        "distance": min_distance(pos, conf, present),
    }


def window_features(buffer, seq_len):
    """buffer: list of (t, dets). Return (fitur (seq_len, 172), statistik gerbang) atau (None, None)."""
    fr, tids, bx, kp = [], [], [], []
    for f, (_, dets) in enumerate(buffer):
        for tid, box, k in dets:
            fr.append(f)
            tids.append(tid)
            bx.append(box)
            kp.append(k)
    N = len(buffer)
    if not fr:
        return None, None

    # pra-proses persis seperti training (fungsi yang sama dengan train_lstm.py)
    kpts, boxes = tl.select_two_persons_arrays(np.array(fr), np.array(tids), np.array(bx, dtype=np.float64),
                                               np.array(kp), N)
    pos, conf, present = tl.fill_and_normalize(kpts, boxes)

    # resample ke grid 30 FPS (laju dataset) supaya kecepatan sebanding
    ts = np.array([t for t, _ in buffer])
    grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / DATASET_FPS)
    if len(grid) < 2:
        return None, None
    fi = np.interp(grid, ts, np.arange(N))
    lo = np.floor(fi).astype(int)
    hi = np.minimum(lo + 1, N - 1)
    a = (fi - lo).astype(np.float32)

    def lerp(x):
        w = a.reshape(-1, *([1] * (x.ndim - 1)))
        return x[lo] * (1 - w) + x[hi] * w
    pos_g, conf_g, present_g = lerp(pos), lerp(conf), lerp(present)
    idx = np.linspace(0, len(grid) - 1, seq_len).round().astype(int)
    return tl.make_features(pos_g, conf_g, present_g, idx), gate_stats(pos_g, conf_g, present_g)


def draw_skeleton(img, kpts, color, scale, min_conf=0.3, thick=2):
    pts = {i: (int(x * scale), int(y * scale)) for i, (x, y, c) in enumerate(kpts)
           if not np.isnan(x) and c >= min_conf}
    for a, b in SKELETON:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], color, thick, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, thick + 1, color, -1, cv2.LINE_AA)
    return pts


def draw_panel(img, classes, probs, label, status, fps):
    h, w = img.shape[:2]
    # banner atas
    cv2.rectangle(img, (0, 0), (w, 46), (30, 30, 30), -1)
    if label is not None:
        i = classes.index(label)
        cv2.putText(img, f"{label.upper()}  {probs[i] * 100:.0f}%", (12, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, CLASS_COLORS[i], 2, cv2.LINE_AA)
    else:
        cv2.putText(img, status, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:.1f} FPS", (w - 95, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    # bar probabilitas
    if probs is not None:
        x0, y0, bw = 10, h - 18 * len(classes) - 10, 140
        cv2.rectangle(img, (x0 - 6, y0 - 16), (x0 + bw + 110, h - 4), (30, 30, 30), -1)
        for i, (c, p) in enumerate(zip(classes, probs)):
            y = y0 + 18 * i
            cv2.rectangle(img, (x0 + 95, y - 11), (x0 + 95 + int(bw * p), y + 3), CLASS_COLORS[i], -1)
            cv2.putText(img, f"{c[:10]:10s}", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(img, f"{p * 100:3.0f}%", (x0 + 100 + bw, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (230, 230, 230), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Deteksi interaksi 2 orang realtime dengan YOLO-Pose + LSTM")
    ap.add_argument("--source", default="0", help="indeks webcam (0, 1, ...) atau path video")
    ap.add_argument("--model", default="hasil_lstm/lstm_interaction.pt", help="model LSTM hasil train_lstm.py")
    ap.add_argument("--model-pose", default="yolo26n-pose.pt", help="model YOLO-Pose (n = tercepat di CPU)")
    ap.add_argument("--imgsz", type=int, default=480, help="resolusi inferensi YOLO")
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | cuda | cuda:1 | 0 | mps  (auto = GPU jika tersedia)")
    ap.add_argument("--half", action="store_true", help="FP16 untuk YOLO di GPU CUDA (lebih cepat)")
    ap.add_argument("--conf", type=float, default=0.3, help="confidence minimum deteksi orang")
    ap.add_argument("--window", type=float, default=3.5, help="panjang jendela aksi (detik)")
    ap.add_argument("--min-window", type=float, default=2.5,
                    help="durasi minimum buffer (detik) sebelum mulai klasifikasi (terlalu pendek = aksi belum utuh)")
    ap.add_argument("--confirm", type=int, default=3,
                    help="label baru ditampilkan setelah kelas yang sama menang N kali berturut-turut")
    ap.add_argument("--stride", type=int, default=3, help="klasifikasi setiap N frame")
    ap.add_argument("--min-prob", type=float, default=0.5, help="di bawah ini label = 'tidak yakin'")
    ap.add_argument("--smooth", type=float, default=0.5, help="EMA probabilitas (0 = tanpa smoothing)")
    ap.add_argument("--min-body", type=float, default=0.5,
                    help="gerbang 1: bagian jendela di mana tubuh (bahu, pinggul, kaki) tiap orang harus terlihat")
    ap.add_argument("--min-standing", type=float, default=0.9,
                    help="gerbang 1b: rasio kaki/badan minimum (orang berdiri); dataset >= 0.95, duduk jauh lebih kecil")
    ap.add_argument("--min-activity", type=float, default=0.25,
                    help="gerbang 2: gerak lengan/kaki minimum (tinggi badan/detik); dataset >= 0.34")
    ap.add_argument("--max-dist", type=float, default=0.35,
                    help="gerbang 3: jarak terdekat maks. antar orang untuk aksi kontak (tinggi badan); dataset <= 0.24")
    ap.add_argument("--no-gates", action="store_true", help="matikan ketiga gerbang (perilaku lama)")
    ap.add_argument("--hold", type=float, default=2.0, help="detik label aksi terakhir tetap ditampilkan")
    ap.add_argument("--allow-one-person", action="store_true",
                    help="izinkan 'pointting' walau hanya 1 orang terlihat penuh (seperti di dataset)")
    ap.add_argument("--display-width", type=int, default=800, help="lebar tampilan (video dataset kecil diperbesar)")
    ap.add_argument("--cam-backend", default="auto", choices=["auto", *CAM_BACKENDS],
                    help="backend webcam; auto = Windows: dshow lalu msmf, Linux: v4l2, macOS: avfoundation")
    ap.add_argument("--cam-width", type=int, default=640, help="resolusi webcam (lebar)")
    ap.add_argument("--cam-height", type=int, default=480, help="resolusi webcam (tinggi)")
    ap.add_argument("--list-cameras", action="store_true", help="tampilkan webcam yang tersedia lalu keluar")
    ap.add_argument("--mirror", action="store_true", help="cerminkan tampilan webcam")
    ap.add_argument("--output", help="simpan video hasil anotasi (mp4)")
    ap.add_argument("--log", help="simpan riwayat prediksi ke CSV")
    ap.add_argument("--no-show", action="store_true", help="tanpa jendela (mis. untuk server)")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras(backend=args.cam_backend)
        return

    is_cam = args.source.isdigit()
    if is_cam:
        cap, _ = open_camera(int(args.source), args.cam_backend, args.cam_width, args.cam_height)
        if cap is None:
            raise SystemExit(f"Gagal membuka webcam {args.source}. Coba: python realtime_lstm.py --list-cameras")
    else:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"Gagal membuka sumber: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    device = pick_device(args.device)
    half = args.half and device.startswith("cuda")
    pose = YOLO(args.model_pose)
    pose_kw = {"quantize": 16} if half else {}  # FP16 (argumen 'half' sudah deprecated)
    lstm, seq_len, classes = load_lstm(args.model, device)
    gpu_name = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else ""
    print(f"Device: {device} {gpu_name}{' (FP16)' if half else ''}")
    print(f"Model pose: {args.model_pose} @ {args.imgsz} | Model LSTM: {args.model} | kelas: {classes}")

    buffer = deque()
    ema = None
    label, status = None, "Mengumpulkan data..."
    writer = None
    log_f = open(args.log, "w", newline="") if args.log else None
    log_w = csv.writer(log_f) if log_f else None
    if log_w:
        log_w.writerow(["frame", "waktu_s", "label", "alasan", "tubuh_A", "tubuh_B", "berdiri_A", "berdiri_B",
                        "aktivitas", "jarak",
                        *[f"p_{c}" for c in classes]])
    last_event = None  # (label, waktu) aksi terakhir yang lolos semua gerbang
    streak = (None, 0)  # (kelas kandidat, berapa kali berturut-turut)

    frame_idx, t0 = 0, time.time()
    fps_hist = deque(maxlen=20)
    try:
        while True:
            tic = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            if is_cam and args.mirror:
                frame = cv2.flip(frame, 1)
            # waktu: webcam = jam dinding, video = berdasarkan nomor frame
            t = (time.time() - t0) if is_cam else frame_idx / src_fps

            r = pose.track(frame, persist=True, conf=args.conf, imgsz=args.imgsz,
                           tracker="bytetrack.yaml", device=device, verbose=False, **pose_kw)[0]
            dets = []
            if r.keypoints is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()
                kpts = r.keypoints.data.cpu().numpy()
                ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else [-1 - i for i in range(len(boxes))]
                dets = [(tid, b, k) for tid, b, k in zip(ids, boxes, kpts)]
            buffer.append((t, dets))
            while buffer and t - buffer[0][0] > args.window:
                buffer.popleft()

            # klasifikasi
            span = buffer[-1][0] - buffer[0][0]
            if frame_idx % args.stride == 0:
                if span < min(args.min_window, args.window):
                    status, label = f"Mengumpulkan data... {span:.1f}/{args.window:.1f} s", None
                else:
                    feats, g = window_features(list(buffer), seq_len)
                    label, reason = None, ""
                    if feats is None:
                        reason = "Tidak ada orang terdeteksi"
                    else:
                        visible = g["body"] >= args.min_body
                        upright = visible & (g["standing"] >= args.min_standing)
                        n_body = int(upright.sum())
                        need = 1 if args.allow_one_person else 2
                        if not args.no_gates and n_body < need:
                            if visible.sum() < need:
                                reason = ("Tubuh belum terlihat penuh (perlu bahu, pinggul & kaki)" if visible.sum() == 0
                                          else "Menunggu orang ke-2 terlihat penuh")
                            else:
                                reason = "Orang tidak berdiri (duduk/jongkok) - bukan pose aksi"
                        elif not args.no_gates and g["activity"] < args.min_activity:
                            reason = "Tidak ada aksi (diam)"
                        else:
                            with torch.no_grad():
                                p = torch.softmax(lstm(torch.from_numpy(feats)[None].to(device)), 1)[0].cpu().numpy()
                            ema = p if ema is None or args.smooth <= 0 else args.smooth * ema + (1 - args.smooth) * p
                            best = int(ema.argmax())
                            cls = classes[best]
                            if ema[best] < args.min_prob:
                                reason = f"Tidak yakin ({cls}? {ema[best] * 100:.0f}%)"
                            elif not args.no_gates and cls in CONTACT_CLASSES and (
                                    n_body < 2 or g["distance"] > args.max_dist):
                                reason = f"Tidak ada interaksi/kontak ({cls}?)"
                            elif not args.no_gates and cls == "pointting" and n_body < 2 and not args.allow_one_person:
                                reason = "Menunggu orang ke-2 terlihat penuh"
                            else:
                                streak = (cls, streak[1] + 1) if streak[0] == cls else (cls, 1)
                                if streak[1] >= args.confirm:
                                    label = cls
                                    last_event = (cls, t)
                                else:
                                    reason = f"Memastikan... {cls}? ({streak[1]}/{args.confirm})"
                    if label is None and not reason.startswith("Memastikan"):
                        streak = (None, 0)
                    if label is None:
                        ema = None if reason and not reason.startswith(("Tidak yakin", "Memastikan")) else ema
                        status = reason
                    if log_w:
                        probs = ema if ema is not None else [np.nan] * len(classes)
                        body = g["body"] if g else [0, 0]
                        log_w.writerow([frame_idx, round(t, 2), label or "", reason, round(float(body[0]), 2),
                                        round(float(body[1]), 2),
                                        *([round(float(x), 2) for x in g["standing"]] if g else ["", ""]),
                                        round(g["activity"], 3) if g else "",
                                        round(g["distance"], 3) if g and np.isfinite(g["distance"]) else "",
                                        *[round(float(x), 4) for x in probs]])

            # gambar
            scale = args.display_width / frame.shape[1]
            vis = cv2.resize(frame, (args.display_width, int(frame.shape[0] * scale)))
            # 2 orang terbesar = orang utama (sama dengan aturan pra-proses), lainnya abu-abu
            order = sorted(range(len(dets)), key=lambda i: -(dets[i][1][2] - dets[i][1][0]) * (dets[i][1][3] - dets[i][1][1]))
            main_ids = order[:2]
            main_ids = sorted(main_ids, key=lambda i: dets[i][1][0])  # kiri = A
            for i in order[2:]:
                draw_skeleton(vis, dets[i][2], (120, 120, 120), scale, thick=1)
            for slot, i in enumerate(main_ids):
                pts = draw_skeleton(vis, dets[i][2], SLOT_COLORS[slot], scale)
                if pts:
                    x0, y0 = min(p[0] for p in pts.values()), min(p[1] for p in pts.values())
                    cv2.putText(vis, "AB"[slot], (x0, max(y0 - 8, 60)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                SLOT_COLORS[slot], 2, cv2.LINE_AA)
            fps_hist.append(1.0 / max(time.time() - tic, 1e-6))
            draw_panel(vis, classes, ema, label, status, float(np.mean(fps_hist)))
            if label is None and last_event and t - last_event[1] <= args.hold:
                cv2.putText(vis, f"aksi terakhir: {last_event[0]} ({t - last_event[1]:.1f} s lalu)", (12, 72),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, CLASS_COLORS[classes.index(last_event[0])], 2, cv2.LINE_AA)

            if args.output:
                if writer is None:
                    out_fps = src_fps if not is_cam else max(float(np.mean(fps_hist)), 1.0)
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not args.no_show:
                cv2.imshow("Deteksi Interaksi (YOLO-Pose + LSTM)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    buffer.clear()
                    ema, label = None, None
            frame_idx += 1
    except KeyboardInterrupt:
        print("\nDihentikan (Ctrl+C).")

    cap.release()
    if writer:
        writer.release()
    if log_f:
        log_f.close()
    cv2.destroyAllWindows()
    print(f"Selesai: {frame_idx} frame, rata-rata {frame_idx / max(time.time() - t0, 1e-6):.1f} FPS")
    if args.output:
        print(f"Video hasil: {args.output}")


if __name__ == "__main__":
    main()
