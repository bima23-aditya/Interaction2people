"""
Mesin deteksi Base Station: satu thread per kamera.

Memakai ulang fungsi dari realtime_lstm.py dan train_lstm.py (repo Interaction2people),
sehingga pra-proses dan hasil klasifikasi SAMA PERSIS dengan program realtime aslinya:
  YOLO-Pose + ByteTrack  ->  buffer jendela 3.5 detik  ->  LSTM 7 kelas.
"""
import json
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # folder repo Interaction2people
sys.path.insert(0, str(ROOT))

import realtime_lstm as rl  # noqa: E402  (mengatur env OpenCV sebelum cv2 di-import)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from recorder import DangerVideoRecorder, ExcelRecorder, disp  # noqa: E402

DEFAULT_SETTINGS = {
    "lstm_model": "results_lstm_v3/lstm_interaction.pt",
    "pose_model": "yolo26n-pose.pt",   # n = tercepat; s/m lebih akurat (butuh GPU)
    "imgsz": 480,
    "device": "auto",
    "half": False,
    "conf": 0.3,                       # confidence minimum deteksi orang (YOLO)
    "window": 3.5,                     # panjang jendela aksi (detik)
    "min_window": 2.5,
    "stride": 3,                       # klasifikasi tiap N frame
    "threshold": 0.8,                  # ambang "yakin" & pemicu video bahaya
    "danger_classes": ["hand shake", "hugging", "kick", "pointting", "punching", "push"],
    "video_pre": 5.0,                  # detik sebelum kejadian yang ikut direkam
    "video_post": 5.0,                 # detik setelah kejadian terakhir
    "video_max": 120.0,                # panjang maksimal 1 klip (detik)
    "excel_save_every": 30.0,          # Excel ditulis ulang tiap N detik
    "cam_width": 640,
    "cam_height": 480,
    "display_width": 800,
    "stream_fps": 15,
    "autostart": False,                # mulai semua kamera otomatis saat server dinyalakan
    "sound_alert": True,
}

ALERT_COOLDOWN = 10.0  # detik; notifikasi kelas yang sama tidak diulang dalam rentang ini

STATE_OFF, STATE_CONNECT, STATE_LOADING, STATE_LIVE, STATE_ERROR = "mati", "menghubungkan", "memuat model", "aktif", "error"


def safe_name(s):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_")
    return s[:40] or "kamera"


class CameraWorker:
    def __init__(self, engine, cam_id, source, name, mirror=False, loop_video=True,
                 record_excel=False, record_video=False):
        self.engine = engine
        self.id = cam_id
        self.source = source                    # "0", "1", ... atau URL rtsp/http atau path video
        self.name = name or f"Kamera {source}"
        self.mirror = mirror
        self.loop_video = loop_video
        self.record_excel = record_excel
        self.record_video = record_video
        self.folder = f"kamera_{safe_name(source)}" if str(source).isdigit() else f"kamera_{safe_name(name or source)}"

        self.state = STATE_OFF
        self.error = ""
        self.thread = None
        self.stop_flag = threading.Event()
        self.jpeg = None
        self.jpeg_seq = 0
        self.cond = threading.Condition()
        self.info = self._empty_info()
        self.session_dir = None
        self.session_start = None
        self.excel = None
        self.video = None
        self._danger_active = False
        self._last_alert = {}
        self._rec_lock = threading.Lock()

    def _empty_info(self):
        return {"probs": None, "label": None, "best": None, "best_p": 0.0, "status": "", "fps": 0.0,
                "persons": 0, "danger": None, "resolution": ""}

    @property
    def is_file(self):
        s = str(self.source)
        return not s.isdigit() and "://" not in s

    # ------------------------------------------------------------------ kontrol
    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_flag.clear()
        self.error = ""
        self.state = STATE_CONNECT
        self.thread = threading.Thread(target=self._run_safe, name=f"cam-{self.id}", daemon=True)
        self.thread.start()

    def stop(self, wait=True):
        self.stop_flag.set()
        if wait and self.thread and self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=10)

    def set_recording(self, excel=None, video=None):
        with self._rec_lock:
            if excel is not None:
                self.record_excel = bool(excel)
            if video is not None:
                self.record_video = bool(video)
            if self.state == STATE_LIVE:
                self._sync_recorders()

    # ------------------------------------------------------------------ sesi rekam
    def _sync_recorders(self):
        """Buka / tutup perekam sesuai saklar. Dipanggil dengan _rec_lock terkunci."""
        s = self.engine.settings
        want_any = self.record_excel or self.record_video
        if want_any and self.session_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = self.engine.data_dir / self.folder / f"sesi_{stamp}"
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.session_start = time.time()
            with open(self.session_dir / "info_sesi.json", "w", encoding="utf-8") as f:
                json.dump({"kamera": self.name, "sumber": self.source, "mulai": datetime.now().isoformat(timespec="seconds"),
                           "model_pose": s["pose_model"], "model_lstm": s["lstm_model"], "imgsz": s["imgsz"],
                           "ambang": s["threshold"], "kelas_berbahaya": s["danger_classes"]}, f, indent=2)
        if self.record_excel and self.excel is None and self.session_dir is not None:
            self.excel = ExcelRecorder(self.session_dir, self.folder, self.engine.classes, s["danger_classes"],
                                       s["threshold"], s["excel_save_every"])
        if not self.record_excel and self.excel is not None:
            ex, self.excel = self.excel, None
            threading.Thread(target=ex.close, daemon=True).start()
        if self.record_video and self.video is None and self.session_dir is not None:
            self.video = DangerVideoRecorder(self.session_dir / "video_bahaya", s["video_pre"], s["video_post"],
                                             s["video_max"], on_event=self._on_video_saved)
        if not self.record_video and self.video is not None:
            self.video.close()
            self.video = None
        if not want_any and self.session_dir is not None:
            self.session_dir, self.session_start = None, None

    def _close_recorders(self):
        with self._rec_lock:
            if self.video is not None:
                self.video.close()
                self.video = None
            if self.excel is not None:
                try:
                    self.excel.close()
                except Exception as e:
                    print(f"[{self.name}] gagal menutup Excel: {e}")
                self.excel = None
            self.session_dir, self.session_start = None, None

    def _on_video_saved(self, ev):
        rel = os.path.relpath(ev["file"], self.engine.data_dir).replace("\\", "/")
        ev["file"] = rel
        if self.excel is not None:
            self.excel.add_event(ev)
        self.engine.push_event(self, "video", ev["cls"], ev["max_conf"],
                               f"Video tersimpan ({ev['end'] - ev['start']:.0f} dtk)", file=rel)

    # ------------------------------------------------------------------ loop utama
    def _open_source(self):
        s = self.engine.settings
        src = str(self.source)
        if src.isdigit():
            cap, backend = rl.open_camera(int(src), "auto", s["cam_width"], s["cam_height"])
            if cap is None:
                raise RuntimeError(f"Kamera index {src} tidak bisa dibuka. Pastikan kamera terpasang dan "
                                   f"tidak dipakai program lain, atau coba tombol 'Cari Kamera'.")
            return cap
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Sumber '{src}' tidak bisa dibuka (cek alamat RTSP/URL atau path file).")
        if "://" in src:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run_safe(self):
        try:
            self._run()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error = str(e)
            self.state = STATE_ERROR
            self.engine.push_event(self, "error", None, 0, str(e))
        finally:
            self._close_recorders()
            if self.state != STATE_ERROR:
                self.state = STATE_OFF
            self.info = self._empty_info()

    def _run(self):
        eng, s = self.engine, self.engine.settings
        cap = self._open_source()
        self.state = STATE_LOADING
        with eng.model_lock:  # cegah 2 kamera mengunduh file bobot yang sama bersamaan
            pose = YOLO(str(eng.resolve_model(s["pose_model"])))  # 1 model per kamera (tracker ByteTrack terpisah)
        pose_kw = {"quantize": 16} if (s["half"] and eng.device.startswith("cuda")) else {}
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1 <= src_fps <= 120):
            src_fps = 30.0
        is_file = self.is_file

        buffer = deque()
        probs, label, status = None, None, "Mengumpulkan data..."
        frame_idx, t0 = 0, time.time()
        frame_times = deque(maxlen=30)
        last_stream = 0.0
        fails = 0
        self.state = STATE_LIVE
        with self._rec_lock:
            self._sync_recorders()
        eng.push_event(self, "info", None, 0, "Kamera aktif, deteksi dimulai")

        try:
            while not self.stop_flag.is_set():
                tic = time.time()
                ok, frame = cap.read()
                if not ok:
                    if is_file and self.loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        buffer.clear()
                        continue
                    fails += 1
                    if fails > 30:
                        raise RuntimeError("Gambar dari kamera terputus. Periksa kabel/koneksi kamera lalu tekan Mulai lagi.")
                    time.sleep(0.05)
                    continue
                fails = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                now = time.time()
                # waktu buffer: kamera = jam dinding, file video = nomor frame / FPS (sama dengan realtime_lstm.py)
                t = frame_idx / src_fps if is_file else now - t0

                r = pose.track(frame, persist=True, conf=s["conf"], imgsz=s["imgsz"], tracker="bytetrack.yaml",
                               device=eng.device, verbose=False, **pose_kw)[0]
                dets = []
                if r.keypoints is not None and len(r.boxes):
                    boxes = r.boxes.xyxy.cpu().numpy()
                    kpts = r.keypoints.data.cpu().numpy()
                    ids = (r.boxes.id.int().cpu().tolist() if r.boxes.id is not None
                           else [-1 - i for i in range(len(boxes))])
                    dets = list(zip(ids, boxes, kpts))
                buffer.append((t, dets))
                while buffer and t - buffer[0][0] > s["window"]:
                    buffer.popleft()

                new_pred = False
                span = buffer[-1][0] - buffer[0][0]
                if frame_idx % max(1, int(s["stride"])) == 0:
                    new_pred = True
                    if span < min(s["min_window"], s["window"]):
                        status, label, probs = f"Mengumpulkan data... {span:.1f}/{s['window']:.1f} s", None, None
                    else:
                        feats = rl.window_features(list(buffer), eng.seq_len)
                        label, probs = None, None
                        if feats is None:
                            status = "Tidak ada orang terdeteksi"
                        else:
                            probs = eng.classify(feats)
                            best = int(probs.argmax())
                            if probs[best] >= s["threshold"]:
                                label, status = eng.classes[best], "Terdeteksi"
                            else:
                                status = f"Tidak yakin ({disp(eng.classes[best])}? {probs[best] * 100:.0f}%)"

                # pemicu kegiatan berbahaya
                trigger = None
                if probs is not None:
                    dang = [(probs[i], c) for i, c in enumerate(eng.classes) if c in s["danger_classes"]]
                    if dang:
                        p, c = max(dang)
                        if p >= s["threshold"]:
                            trigger = (c, float(p))
                if trigger and not self._danger_active:
                    last = self._last_alert.get(trigger[0], 0)
                    if now - last > ALERT_COOLDOWN:  # cegah notifikasi berulang utk kejadian yang sama
                        eng.push_event(self, "danger", trigger[0], trigger[1], "Kegiatan berbahaya terdeteksi")
                    self._last_alert[trigger[0]] = now
                self._danger_active = trigger is not None

                # gambar
                frame_times.append(now)
                fps = ((len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                       if len(frame_times) > 2 and frame_times[-1] > frame_times[0] else 0.0)
                vis = self._draw(frame, dets, probs, label, status, fps, now, trigger)

                # rekam
                with self._rec_lock:
                    if self.excel is not None:
                        self.excel.update(now, probs, status, len(dets), fps, new_pred)
                    if self.video is not None:
                        rec = vis.copy()
                        rl.draw_panel(rec, eng.classes, probs, label, status, fps)
                        self._stamp(rec, now)
                        self.video.update(now, rec, fps, trigger)

                # info untuk UI
                best_i = int(probs.argmax()) if probs is not None else None
                self.info = {
                    "probs": None if probs is None else [round(float(x), 4) for x in probs],
                    "label": label,
                    "best": None if best_i is None else eng.classes[best_i],
                    "best_p": 0.0 if best_i is None else float(probs[best_i]),
                    "status": status, "fps": round(fps, 1), "persons": len(dets),
                    "danger": None if trigger is None else {"cls": trigger[0], "p": trigger[1]},
                    "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                }

                # stream ke browser (dibatasi supaya hemat CPU)
                if now - last_stream >= 1.0 / max(1, s["stream_fps"]):
                    last_stream = now
                    ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        with self.cond:
                            self.jpeg = jpg.tobytes()
                            self.jpeg_seq += 1
                            self.cond.notify_all()

                frame_idx += 1
                if is_file:  # putar file video sesuai kecepatan aslinya (seperti kamera sungguhan)
                    wait = (1.0 / src_fps) - (time.time() - tic)
                    if wait > 0:
                        time.sleep(wait)
        finally:
            cap.release()
            eng.push_event(self, "info", None, 0, "Kamera dihentikan")

    # ------------------------------------------------------------------ gambar
    def _draw(self, frame, dets, probs, label, status, fps, now, trigger):
        dw = self.engine.settings["display_width"]
        scale = dw / frame.shape[1]
        vis = cv2.resize(frame, (dw, int(frame.shape[0] * scale)))
        order = sorted(range(len(dets)),
                       key=lambda i: -(dets[i][1][2] - dets[i][1][0]) * (dets[i][1][3] - dets[i][1][1]))
        main = sorted(order[:2], key=lambda i: dets[i][1][0])
        for i in order[2:]:
            rl.draw_skeleton(vis, dets[i][2], (120, 120, 120), scale, thick=1)
        for slot, i in enumerate(main):
            pts = rl.draw_skeleton(vis, dets[i][2], rl.SLOT_COLORS[slot], scale)
            if pts:
                x0, y0 = min(p[0] for p in pts.values()), min(p[1] for p in pts.values())
                cv2.putText(vis, "AB"[slot], (x0, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            rl.SLOT_COLORS[slot], 2, cv2.LINE_AA)
        if trigger:
            cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 6)
        return vis

    def _stamp(self, img, now):
        txt = f"{self.name} | {datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')}"
        h = img.shape[0]
        cv2.putText(img, txt, (img.shape[1] - 10 - 9 * len(txt), h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (img.shape[1] - 10 - 9 * len(txt), h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ status
    def summary(self):
        seg = self.excel.current_segment() if self.excel is not None else None
        return {
            "id": self.id, "name": self.name, "source": self.source, "folder": self.folder,
            "mirror": self.mirror, "loop_video": self.loop_video, "is_file": self.is_file,
            "state": self.state, "error": self.error,
            "record_excel": self.record_excel, "record_video": self.record_video,
            "session": self.session_dir.name if self.session_dir else None,
            "session_elapsed": round(time.time() - self.session_start) if self.session_start else 0,
            "video_recording": bool(self.video and self.video.recording),
            "videos_saved": self.video.n_saved if self.video else 0,
            "segment": seg, **self.info,
        }

    def to_config(self):
        return {"source": self.source, "name": self.name, "mirror": self.mirror, "loop_video": self.loop_video,
                "record_excel": self.record_excel, "record_video": self.record_video}


class Engine:
    def __init__(self, data_dir, config_path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = Path(config_path)
        self.settings = dict(DEFAULT_SETTINGS)
        saved_cams = []
        if self.config_path.exists():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                self.settings.update(cfg.get("settings", {}))
                saved_cams = cfg.get("cameras", [])
            except Exception as e:
                print(f"config.json tidak terbaca ({e}), memakai pengaturan bawaan")

        self.device = rl.pick_device(self.settings["device"])
        self.gpu_name = torch.cuda.get_device_name(torch.device(self.device)) if self.device.startswith("cuda") else ""
        lstm_path = self.resolve_model(self.settings["lstm_model"])
        self.lstm, self.seq_len, self.classes = rl.load_lstm(str(lstm_path), self.device)
        self.lstm_lock = threading.Lock()
        self.model_lock = threading.Lock()
        print(f"Device: {self.device} {self.gpu_name} | LSTM: {lstm_path.name} | kelas: {self.classes}")

        self.cameras = {}
        self.cam_lock = threading.Lock()
        self.events = deque(maxlen=300)
        self.event_seq = 0
        self._next_id = 1
        for c in saved_cams:
            self.add_camera(save=False, **c)
        if self.settings.get("autostart"):
            for cam in self.cameras.values():
                cam.start()

    def resolve_model(self, name):
        p = Path(name)
        if not p.is_absolute() and (ROOT / p).exists():
            return ROOT / p
        if p.exists():
            return p
        if p.suffix == ".pt" and len(p.parts) == 1:
            # bobot YOLO resmi: diunduh otomatis oleh Ultralytics ke folder repo
            return ROOT / p
        raise FileNotFoundError(f"Model tidak ditemukan: {name}")

    def classify(self, feats):
        with self.lstm_lock, torch.no_grad():
            x = torch.from_numpy(feats)[None].to(self.device)
            return torch.softmax(self.lstm(x), 1)[0].cpu().numpy()

    # ------------------------------------------------------------------ kamera
    def add_camera(self, source, name="", mirror=False, loop_video=True, record_excel=False, record_video=False,
                   save=True, **_):
        source = str(source).strip()
        if not source:
            raise ValueError("Index / sumber kamera wajib diisi")
        with self.cam_lock:
            for c in self.cameras.values():
                if str(c.source) == source:
                    raise ValueError(f"Sumber '{source}' sudah ditambahkan sebagai '{c.name}'")
            cam_id = str(self._next_id)
            self._next_id += 1
            name = name.strip() if name else (f"Kamera {source}" if source.isdigit() else Path(source).stem[:30])
            cam = CameraWorker(self, cam_id, source, name, mirror, loop_video, record_excel, record_video)
            self.cameras[cam_id] = cam
        if save:
            self.save_config()
        return cam

    def remove_camera(self, cam_id):
        cam = self.cameras.get(cam_id)
        if cam is None:
            return
        cam.stop()
        with self.cam_lock:
            self.cameras.pop(cam_id, None)
        self.save_config()

    def update_camera(self, cam_id, **kw):
        cam = self.cameras[cam_id]
        if "name" in kw and kw["name"].strip():
            cam.name = kw["name"].strip()
        if "mirror" in kw:
            cam.mirror = bool(kw["mirror"])
        if "loop_video" in kw:
            cam.loop_video = bool(kw["loop_video"])
        if "record_excel" in kw or "record_video" in kw:
            cam.set_recording(kw.get("record_excel"), kw.get("record_video"))
        self.save_config()
        return cam

    def update_settings(self, new):
        allowed = {k: v for k, v in new.items() if k in DEFAULT_SETTINGS}
        for k, v in allowed.items():
            t = type(DEFAULT_SETTINGS[k])
            if t is bool:
                v = bool(v)
            elif t in (int, float):
                v = t(v)
            elif t is list:
                v = [x for x in v if x in self.classes]
            self.settings[k] = v
        self.save_config()

    def save_config(self):
        cfg = {"settings": self.settings, "cameras": [c.to_config() for c in self.cameras.values()]}
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def shutdown(self):
        for cam in list(self.cameras.values()):
            cam.stop(wait=False)
        for cam in list(self.cameras.values()):
            if cam.thread:
                cam.thread.join(timeout=15)

    # ------------------------------------------------------------------ kejadian
    def push_event(self, cam, kind, cls, conf, msg, **extra):
        self.event_seq += 1
        self.events.append({"id": self.event_seq, "time": datetime.now().strftime("%H:%M:%S"),
                            "date": datetime.now().strftime("%Y-%m-%d"), "cam_id": cam.id, "cam": cam.name,
                            "kind": kind, "cls": cls, "cls_name": disp(cls) if cls else None,
                            "conf": round(float(conf), 3), "msg": msg, **extra})

    def system_info(self):
        return {"device": self.device, "gpu": self.gpu_name, "classes": self.classes,
                "class_names": [disp(c) for c in self.classes], "settings": self.settings,
                "data_dir": str(self.data_dir), "lstm": self.settings["lstm_model"]}


def scan_cameras(max_index=8, skip=()):
    """Coba buka index 0..max_index-1, kembalikan daftar index yang berfungsi + gambar kecil (base64)."""
    import base64
    found = []
    for i in range(max_index):
        if str(i) in skip:
            found.append({"index": i, "in_use": True, "thumb": None})
            continue
        cap, backend = rl.open_camera(i, "auto", 640, 480)
        if cap is None:
            continue
        ok, frame = cap.read()
        cap.release()
        thumb = None
        if ok:
            small = cv2.resize(frame, (240, int(frame.shape[0] * 240 / frame.shape[1])))
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                thumb = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
        found.append({"index": i, "in_use": False, "thumb": thumb, "backend": backend,
                      "resolution": f"{frame.shape[1]}x{frame.shape[0]}" if ok else ""})
    return found
