"""
Klasifikasi interaksi manusia (UT-Interaction) dari keypoint YOLO-Pose menggunakan LSTM.

Kelas: hand shake, hugging, kick, pointting, punching, push, random (tidak ada interaksi)

Data: keypoints/data_train (training) dan keypoints/data_uji (pengujian), hasil extract_keypoints.py.

Pemakaian:
    python train_lstm.py                       # CV 10-fold (data train) + model final + uji di data uji
    python train_lstm.py --no-cv               # langsung latih model final, lalu uji di data uji
    python train_lstm.py --test-only           # hanya uji model tersimpan di --out-dir pada data uji
    python train_lstm.py --predict keypoints/data_uji/kick/"Kicking New_01_keypoints.csv"   # 1 file CSV
    python train_lstm.py --device cuda          # latih di GPU (default auto: GPU jika tersedia)

Output di --out-dir: lstm_interaction.pt, cv_* (cross-validation data train), test_* (data uji):
report .txt, confusion matrix .png, prediksi per video .csv.

Alur:
  1. Pra-proses tiap CSV -> sekuens 2 orang utama (slot kiri & kanan):
     - per frame dipilih maks 2 orang terbesar (penonton kecil di latar diabaikan),
       lalu dicocokkan ke slot berdasarkan posisi frame sebelumnya (tahan ID tertukar/terputus);
     - frame yang orangnya hilang (oklusi saat berpelukan) diisi interpolasi linear;
     - koordinat dinormalisasi per klip: dipusatkan di pinggul rata-rata, diskalakan
       dengan tinggi badan median -> tidak tergantung resolusi video.
  2. Fitur per frame (172): posisi (2x17x2), kecepatan (2x17x2), confidence (2x17), ada/tidaknya orang (2).
  3. Augmentasi saat training: potong waktu acak, cermin horizontal, skala/geser/rotasi, noise.
  4. Evaluasi: GroupKFold berdasarkan nomor sekuens (orang/lokasi yang sama tidak pernah ada
     di train dan test sekaligus) -> akurasi realistis untuk data baru.

Nama file: pola dataset '<id>_<sekuens>_<kelas>' ATAU nama bebas (mis. 'Kicking 3.mp4').
Untuk nama bebas, label diambil dari nama folder dan grup CV = nama tanpa nomor di ujung.
Video yang bukan 30 FPS (kolom 'fps' di CSV dari extract_keypoints.py) di-resample ke 30 FPS.
"""
import argparse
import glob
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

CLASSES = ["hand shake", "hugging", "kick", "pointting", "punching", "push", "random"]
# nama folder -> kelas (folder data_uji memakai nama lain, mis. 'Handshake', 'Kicking New', 'Pushing')
CLASS_ALIASES = {
    "hand shake": "hand shake", "handshake": "hand shake", "hand_shake": "hand shake", "handshaking": "hand shake",
    "hugging": "hugging", "huging": "hugging", "hug": "hugging",
    "kick": "kick", "kicking": "kick",
    "pointting": "pointting", "pointing": "pointting", "point": "pointting",
    "punching": "punching", "punch": "punching",
    "push": "push", "pushing": "push",
    "random": "random",
}


def canonical_class(folder):
    """Nama folder -> nama kelas resmi, atau None jika tidak dikenal.
    Akhiran ' New' / ' AI' diabaikan: 'Kicking New' -> 'kick'."""
    key = re.sub(r"[\s_-]+(new|ai)$", "", folder.strip().lower()).strip()
    return CLASS_ALIASES.get(key)
# indeks kiri<->kanan COCO untuk augmentasi cermin
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
N_KP = 17


# =========================================================================== pra-proses
TARGET_FPS = 30.0  # laju frame dataset UT-Interaction; video lain di-resample ke laju ini


def parse_name(path):
    """Return (nama video, grup cross-validation, label).

    - Pola dataset '<id>_<sekuens>_<kelas>' (mis. '58_10_1'): grup = nomor sekuens, label = kode di nama
      (diperingatkan jika tidak sama dengan folder).
    - Nama bebas (mis. 'Kicking 3', 'Hugging AI_2'): label = nama folder, grup = nama tanpa nomor di
      ujung ('Kicking', 'Hugging AI'). Video sejenis (aktor/sumber sama) jadi tidak pernah ada di train
      dan test sekaligus saat cross-validation."""
    name = os.path.basename(path).replace("_keypoints.csv", "")
    folder = os.path.basename(os.path.dirname(path))
    folder_cls = canonical_class(folder)
    m = re.match(r"^(\d+)_(\d+)_(\d+)$", name)
    if m:
        label = int(m.group(3))
        if label >= len(CLASSES):
            raise ValueError(f"Kode kelas {label} di nama file tidak dikenal: {path}")
        if CLASSES[label] != folder_cls:
            print(f"PERINGATAN: {name} ada di folder '{folder}' tetapi kode kelas di nama "
                  f"file = {label} ('{CLASSES[label]}'). Label dari nama file yang dipakai.")
        return name, f"seq{int(m.group(2))}", label
    if folder_cls is None:
        raise ValueError(f"Folder '{folder}' bukan kelas yang dikenal {CLASSES}: {path}")
    group = re.sub(r"[\s_-]*\d+[a-z]?$", "", name).strip() or name
    return name, group, CLASSES.index(folder_cls)


def resample_fps(pos, conf, present, src_fps, dst_fps=TARGET_FPS):
    """Interpolasi linear sepanjang waktu ke laju dst_fps (sama seperti realtime_lstm.py),
    supaya fitur kecepatan (selisih antar frame) sebanding antar video."""
    T = len(pos)
    if T < 2 or abs(src_fps - dst_fps) < 0.5:
        return pos, conf, present
    grid = np.arange(0, (T - 1) / src_fps + 1e-9, 1.0 / dst_fps)
    fi = grid * src_fps
    lo = np.floor(fi).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    a = (fi - lo).astype(np.float32)

    def lerp(x):
        w = a.reshape(-1, *([1] * (x.ndim - 1)))
        return (x[lo] * (1 - w) + x[hi] * w).astype(np.float32)
    return lerp(pos), lerp(conf), lerp(present)


def load_clip(path):
    """CSV keypoint -> (pos, conf, present) yang sudah dipra-proses dan berlaju TARGET_FPS."""
    df = pd.read_csv(path)
    fps = float(df["fps"].iloc[0]) if "fps" in df.columns and len(df) else TARGET_FPS  # CSV lama = 30 FPS
    kpts, boxes = select_two_persons(df)
    pos, conf, present = fill_and_normalize(kpts, boxes)
    return resample_fps(pos, conf, present, fps), fps


def select_two_persons(df):
    """Versi DataFrame (format CSV dataset) dari select_two_persons_arrays."""
    kp_cols = [f"kp{i}_{c}" for i in range(N_KP) for c in ("x", "y", "conf")]
    return select_two_persons_arrays(
        df.frame.values.astype(int), df.track_id.values,
        df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].values.astype(np.float64),
        df[kp_cols].values.reshape(-1, N_KP, 3), int(df.frame.max()) + 1)


def select_two_persons_arrays(frame, track_id, box, kp, T):
    """Pilih 2 orang utama per frame dan susun ke slot tetap (dipakai training & realtime).

    frame (N,), track_id (N,), box (N,4) xyxy, kp (N,17,3): satu baris per deteksi.
    Return kpts (T, 2, 17, 3) dengan NaN untuk slot kosong, dan boxes (T, 2, 4)."""
    kpts = np.full((T, 2, N_KP, 3), np.nan, dtype=np.float32)
    boxes = np.full((T, 2, 4), np.nan, dtype=np.float32)
    if len(frame) == 0:
        return kpts, boxes
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    # orang dianggap "utama" jika ukurannya minimal 30% dari orang terbesar di klip (median per track)
    ref_area = max(np.median(area[track_id == t]) for t in np.unique(track_id))
    keep = area >= 0.3 * ref_area
    frame, box, kp, area = frame[keep], box[keep], kp[keep], area[keep]

    last_center = [None, None]
    last_height = None
    order_all = np.lexsort((-area, frame))  # per frame, terbesar dulu
    frame, box, kp = frame[order_all], box[order_all], kp[order_all]
    starts = np.flatnonzero(np.r_[True, frame[1:] != frame[:-1]])
    ends = np.r_[starts[1:], len(frame)]
    for a, b in zip(starts, ends):
        f = frame[a]
        b = min(b, a + 2)
        cand_k, cand_b = kp[a:b], box[a:b]
        centers = (cand_b[:, :2] + cand_b[:, 2:]) / 2
        if last_height is None:
            last_height = float(np.median(cand_b[:, 3] - cand_b[:, 1]))

        if last_center[0] is None and last_center[1] is None:
            order = np.argsort(centers[:, 0])  # awal: kiri -> slot 0
            assign = [(int(order[i]), i) for i in range(len(order))]
        else:
            big = 10.0 * last_height
            cost = np.full((len(centers), 2), big)
            for s in range(2):
                if last_center[s] is not None:
                    cost[:, s] = np.linalg.norm(centers - last_center[s], axis=1)
            # slot yang belum pernah terisi: hanya dipakai jika kandidat jauh dari slot lain
            for s in range(2):
                if last_center[s] is None:
                    cost[:, s] = 0.5 * last_height
            r, c = linear_sum_assignment(cost)
            assign = list(zip(r.tolist(), c.tolist()))
        for ci, s in assign:
            kpts[f, s] = cand_k[ci]
            boxes[f, s] = cand_b[ci]
            last_center[s] = centers[ci]

    # slot 0 = orang yang rata-rata lebih kiri
    mean_x = [np.nanmean(boxes[:, s, [0, 2]]) if not np.all(np.isnan(boxes[:, s, 0])) else np.inf for s in range(2)]
    if mean_x[1] < mean_x[0]:
        kpts, boxes = kpts[:, ::-1].copy(), boxes[:, ::-1].copy()
    return kpts, boxes


def fill_and_normalize(kpts, boxes):
    """Isi frame kosong (interpolasi), lalu normalisasi koordinat per klip.

    Return pos (T,2,17,2), conf (T,2,17), present (T,2)."""
    T = kpts.shape[0]
    present = ~np.isnan(kpts[:, :, 0, 0])  # (T, 2)
    pos = kpts[..., :2].copy()
    conf = np.nan_to_num(kpts[..., 2]).astype(np.float32)
    t = np.arange(T)
    for s in range(2):
        idx = np.flatnonzero(present[:, s])
        if len(idx) == 0:
            continue
        for j in range(N_KP):
            for d in range(2):
                pos[:, s, j, d] = np.interp(t, idx, pos[idx, s, j, d])  # ujung: tahan nilai terdekat

    # normalisasi: pusat = rata-rata titik tengah pinggul, skala = tinggi badan median
    hips = pos[:, :, [11, 12], :].mean(2)  # (T, 2, 2)
    center = hips[present].mean(0) if present.any() else np.zeros(2)
    heights = (boxes[..., 3] - boxes[..., 1])[present]
    scale = float(np.median(heights)) if len(heights) else 1.0
    pos = (pos - center) / max(scale, 1e-6)
    for s in range(2):
        if not present[:, s].any():
            pos[:, s] = 0.0
    return pos.astype(np.float32), conf, present.astype(np.float32)


def _csv_signature(folder):
    """Daftar (nama, ukuran, waktu ubah) semua CSV: cache dianggap basi jika ada CSV yang berubah."""
    return sorted((os.path.relpath(p, folder), os.path.getsize(p), int(os.path.getmtime(p)))
                  for p in glob.glob(os.path.join(folder, "*", "*.csv")))


def load_dataset(folder, cache):
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            data = pickle.load(f)
        if data.get("folder") == os.path.abspath(folder) and data.get("signature") == _csv_signature(folder):
            print(f"Memakai cache pra-proses: {cache}")
            return data["samples"]
    samples = []
    paths = sorted(glob.glob(os.path.join(folder, "*", "*.csv")))
    n_resampled = 0
    for p in paths:
        name, seq, label = parse_name(p)
        (pos, conf, present), fps = load_clip(p)
        n_resampled += abs(fps - TARGET_FPS) >= 0.5
        samples.append(dict(name=name, seq=seq, label=label, pos=pos, conf=conf, present=present))
    print(f"{len(samples)} klip dimuat dari {folder}"
          + (f" ({n_resampled} klip di-resample ke {TARGET_FPS:.0f} FPS)" if n_resampled else ""))
    if cache:
        with open(cache, "wb") as f:
            pickle.dump({"folder": os.path.abspath(folder), "signature": _csv_signature(folder),
                         "samples": samples}, f)
    return samples


# =========================================================================== dataset & augmentasi
def make_features(pos, conf, present, idx):
    """Ambil frame `idx` lalu susun fitur (len(idx), 172). Kecepatan dihitung pada laju frame asli."""
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    vel *= 10.0  # skala agar sebanding dengan posisi
    T = len(idx)
    return np.concatenate([
        pos[idx].reshape(T, -1), vel[idx].reshape(T, -1),
        conf[idx].reshape(T, -1), present[idx].reshape(T, -1),
    ], axis=1).astype(np.float32)


N_FEAT = 2 * N_KP * 2 * 2 + 2 * N_KP + 2  # 172


class InteractionDataset(torch.utils.data.Dataset):
    def __init__(self, samples, seq_len, train):
        self.samples, self.seq_len, self.train = samples, seq_len, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        pos, conf, present = s["pos"].copy(), s["conf"].copy(), s["present"].copy()
        T = len(pos)
        if self.train:
            # potong waktu acak (80-100% durasi)
            L = max(int(T * np.random.uniform(0.8, 1.0)), 2)
            start = np.random.randint(0, T - L + 1)
            pos, conf, present = pos[start:start + L], conf[start:start + L], present[start:start + L]
            # cermin horizontal: x dibalik, keypoint kiri<->kanan, slot orang ditukar
            if np.random.rand() < 0.5:
                pos = pos[:, ::-1][:, :, FLIP_IDX].copy()
                pos[..., 0] *= -1
                conf = conf[:, ::-1][:, :, FLIP_IDX].copy()
                present = present[:, ::-1].copy()
            # rotasi kecil, skala, geser
            a = np.deg2rad(np.random.uniform(-10, 10))
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
            pos = pos @ R.T * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.15, 0.15, 2)
            pos = pos + np.random.normal(0, 0.01, pos.shape)
            # buang sebagian keypoint (simulasi oklusi)
            drop = np.random.rand(*conf.shape) < 0.05
            conf = np.where(drop, 0.0, conf)
            pos = pos * present[:, :, None, None]  # slot kosong tetap nol
        idx = np.linspace(0, len(pos) - 1, self.seq_len).round().astype(int)
        x = make_features(pos.astype(np.float32), conf.astype(np.float32), present, idx)
        return torch.from_numpy(x), s["label"]


# =========================================================================== model
class LSTMClassifier(nn.Module):
    def __init__(self, n_feat=N_FEAT, hidden=128, layers=2, n_classes=len(CLASSES), dropout=0.4):
        super().__init__()
        self.norm = nn.LayerNorm(n_feat)
        self.proj = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.lstm(self.proj(self.norm(x)))      # (B, T, 2H)
        w = torch.softmax(self.attn(h), dim=1)          # attention pooling
        pooled = torch.cat([(w * h).sum(1), h.mean(1)], dim=1)
        return self.head(pooled)


# =========================================================================== training
def get_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("GPU CUDA tidak tersedia (torch.cuda.is_available() = False). Pakai --device cpu.")
    return torch.device(name)


DEVICE = torch.device("cpu")


def train_model(train_samples, args, log_prefix=""):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    loader = torch.utils.data.DataLoader(InteractionDataset(train_samples, args.seq_len, True),
                                         batch_size=args.batch_size, shuffle=True)
    model = LSTMClassifier(hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(args.epochs):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        if (ep + 1) % 25 == 0 or ep == 0:
            print(f"{log_prefix}epoch {ep + 1:3d}/{args.epochs}  loss {tot / n:.3f}  train acc {correct / n:.2f}")
    return model


@torch.no_grad()
def predict(model, samples, seq_len):
    model.eval()
    dev = next(model.parameters()).device
    ds = InteractionDataset(samples, seq_len, False)
    probs = [torch.softmax(model(ds[i][0][None].to(dev)), 1)[0].cpu().numpy() for i in range(len(ds))]
    return np.array(probs)


def save_confusion(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cv_groups(samples):
    """Grup cross-validation. Jika SELURUH klip suatu kelas ada di satu grup (mis. semua 'random' =
    grup 'video'), fold yang mengujinya tidak punya contoh kelas itu untuk dilatih -> untuk kelas
    seperti itu tiap klip dijadikan grup sendiri."""
    groups = np.array([s["seq"] for s in samples], dtype=object)
    labels = np.array([s["label"] for s in samples])
    for c in np.unique(labels):
        m = labels == c
        if len(set(groups[m])) == 1 and m.sum() > 1:
            groups[m] = [f"{s['seq']}#{s['name']}" for s, k in zip(samples, m) if k]
    return groups.astype(str)


def write_report(y_true, y_pred, names, out_dir, prefix, title, header=""):
    """Simpan classification report, confusion matrix (txt + png) dan prediksi per video."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                   digits=3, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    summary = f"{header}Akurasi: {acc:.3f}\n\n{report}"
    print("\n" + summary)
    print("Confusion matrix (baris = asli, kolom = prediksi):\n", cm)
    with open(os.path.join(out_dir, f"{prefix}_report.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\nConfusion matrix (baris = asli, kolom = prediksi):\n" + str(cm) + "\n")
    pd.DataFrame({"video": names, "label": [CLASSES[i] for i in y_true],
                  "prediksi": [CLASSES[i] for i in y_pred]}).to_csv(
        os.path.join(out_dir, f"{prefix}_predictions.csv"), index=False)
    save_confusion(cm, os.path.join(out_dir, f"{prefix}_confusion_matrix.png"), f"{title} (acc {acc:.2f})")
    return acc


def cross_validate(samples, args):
    labels = np.array([s["label"] for s in samples])
    groups = cv_groups(samples)
    gkf = GroupKFold(n_splits=args.folds)
    y_true, y_pred, names, fold_acc = [], [], [], []
    for k, (tr, te) in enumerate(gkf.split(samples, labels, groups)):
        test_seqs = sorted(set(groups[te].tolist()))
        print(f"\n=== Fold {k + 1}/{args.folds}  (sekuens uji: {test_seqs}, {len(te)} klip) ===")
        model = train_model([samples[i] for i in tr], args, log_prefix="  ")
        probs = predict(model, [samples[i] for i in te], args.seq_len)
        pred = probs.argmax(1)
        acc = float((pred == labels[te]).mean())
        fold_acc.append(acc)
        print(f"  akurasi uji fold {k + 1}: {acc:.3f}")
        y_true += labels[te].tolist()
        y_pred += pred.tolist()
        names += [samples[i]["name"] for i in te]

    write_report(y_true, y_pred, names, args.out_dir, "cv", f"CV {args.folds}-fold (data train)",
                 header=f"Cross-validation {args.folds}-fold pada data train, akurasi per fold: "
                        f"{np.mean(fold_acc):.3f} ± {np.std(fold_acc):.3f}\n")


def load_model(path):
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    cfg, classes = ckpt["config"], ckpt.get("classes", CLASSES)
    model = LSTMClassifier(hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"],
                           n_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg, classes


def evaluate_test(model, args):
    """Uji model final pada data uji (folder terpisah, tidak pernah dipakai training)."""
    test = load_dataset(args.test, os.path.join(args.out_dir, "preprocessed_test.pkl"))
    counts = pd.Series([CLASSES[s["label"]] for s in test]).value_counts().reindex(CLASSES, fill_value=0)
    print("Jumlah klip uji per kelas:\n" + counts.to_string())
    probs = predict(model, test, args.seq_len)
    write_report([s["label"] for s in test], probs.argmax(1).tolist(), [s["name"] for s in test],
                 args.out_dir, "test", "Data uji", header=f"Evaluasi model final pada data uji ({args.test})\n")


def main():
    p = argparse.ArgumentParser(description="Training LSTM klasifikasi interaksi dari keypoint")
    p.add_argument("--data", default="keypoints/data_train", help="folder data train (subfolder per kelas berisi CSV)")
    p.add_argument("--test", default="keypoints/data_uji", help="folder data uji untuk evaluasi model final")
    p.add_argument("--no-test", action="store_true", help="lewati evaluasi data uji")
    p.add_argument("--test-only", action="store_true",
                   help="hanya evaluasi model tersimpan di --out-dir pada data uji (tanpa training)")
    p.add_argument("--out-dir", default="hasil_lstm", help="folder output model & laporan")
    p.add_argument("--seq-len", type=int, default=48, help="jumlah frame per sekuens (di-resample)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--folds", type=int, default=10, help="jumlah fold cross-validation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (auto = GPU jika tersedia)")
    p.add_argument("--no-cv", action="store_true", help="lewati cross-validation")
    p.add_argument("--predict", help="path CSV keypoint untuk diprediksi dengan model tersimpan")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "lstm_interaction.pt")
    global DEVICE
    DEVICE = get_device(args.device)
    print(f"Device: {DEVICE}")

    if args.predict:
        model, cfg, classes = load_model(model_path)
        (pos, conf, present), _ = load_clip(args.predict)
        prob = predict(model, [dict(pos=pos, conf=conf, present=present, label=0)], cfg["seq_len"])[0]
        for i in np.argsort(-prob):
            print(f"{classes[i]:12s} {prob[i]:.3f}")
        return

    if args.test_only:
        model, cfg, classes = load_model(model_path)
        if list(classes) != CLASSES:
            raise SystemExit(f"Model {model_path} dilatih dengan kelas {classes}, bukan {CLASSES}. Latih ulang dulu.")
        args.seq_len = cfg["seq_len"]
        evaluate_test(model.to(DEVICE), args)
        return

    torch.set_num_threads(os.cpu_count() or 1)
    samples = load_dataset(args.data, os.path.join(args.out_dir, "preprocessed.pkl"))
    counts = pd.Series([CLASSES[s["label"]] for s in samples]).value_counts().reindex(CLASSES)
    print("Jumlah klip per kelas:\n" + counts.to_string())

    if not args.no_cv:
        cross_validate(samples, args)

    print("\n=== Melatih model final dengan seluruh data ===")
    model = train_model(samples, args)
    model.cpu()  # simpan dalam format CPU agar bisa dimuat di komputer mana pun
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "config": vars(args)}, model_path)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Model disimpan: {model_path}")

    if not args.no_test:
        if os.path.isdir(args.test):
            print("\n=== Evaluasi model final pada data uji ===")
            evaluate_test(model.to(DEVICE), args)
        else:
            print(f"Folder data uji '{args.test}' tidak ada; evaluasi uji dilewati.")


if __name__ == "__main__":
    main()
