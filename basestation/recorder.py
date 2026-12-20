"""
Perekam data Base Station.

Per kamera, setiap kali perekaman dinyalakan dibuat satu folder sesi:

    data/
    └── kamera_0/
        └── sesi_20261220_222500/
            ├── RAW_kamera_0_20261220_222500.xlsx        <- confidence 7 kelas tiap detik
            ├── PERUBAHAN_kamera_0_20261220_222500.xlsx  <- hanya saat kelas tertinggi berubah
            ├── video_bahaya/                            <- klip video saat kegiatan berbahaya
            │   └── 20261220_222531_punching.mp4
            └── _cadangan_csv/                           <- salinan CSV yang ditulis langsung (anti data hilang)

File Excel ditulis ulang secara berkala (default tiap 30 detik) dan saat perekaman dihentikan.
CSV cadangan ditulis setiap detik, jadi jika komputer mati mendadak data tetap ada.
"""
import csv
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# nama tampilan kelas (nama asli model 'pointting' tetap dipakai sebagai kunci)
DISPLAY = {"hand shake": "Hand Shake", "hugging": "Hugging", "kick": "Kick", "pointting": "Pointing",
           "punching": "Punching", "push": "Push", "random": "Random"}

STATUS_NO_PERSON = "Tidak ada orang"
STATUS_COLLECT = "Mengumpulkan data"

HEADER_FILL = PatternFill("solid", fgColor="1F5130")
HEADER_FONT = Font(bold=True, color="FFFFFF")
DANGER_FILL = PatternFill("solid", fgColor="FBE3E1")


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


FFMPEG = _ffmpeg_exe()


def to_h264(path):
    """Ubah video mp4v -> H.264 agar bisa diputar langsung di browser & lebih kecil. Gagal = file asli tetap."""
    if not FFMPEG:
        return
    import subprocess
    tmp = str(path) + ".h264.mp4"
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW di Windows
        r = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                           capture_output=True, timeout=600, creationflags=flags)
        if r.returncode == 0 and os.path.getsize(tmp) > 0:
            os.replace(tmp, path)
    except Exception as e:
        print(f"[video] konversi H.264 gagal ({e}); file mp4v asli tetap disimpan")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def disp(c):
    return DISPLAY.get(c, c)


def _fmt_dt(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _style_sheet(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


class ExcelRecorder:
    """Menulis 2 file Excel per sesi: RAW (per detik) dan PERUBAHAN (segmen kelas tertinggi)."""

    def __init__(self, session_dir, cam_label, classes, danger_classes, threshold, save_every=30.0):
        self.dir = Path(session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self.dir.name.replace("sesi_", "")
        self.raw_path = self.dir / f"RAW_{cam_label}_{stamp}.xlsx"
        self.chg_path = self.dir / f"PERUBAHAN_{cam_label}_{stamp}.xlsx"
        bak = self.dir / "_cadangan_csv"
        bak.mkdir(exist_ok=True)
        self.classes = list(classes)
        self.danger = set(danger_classes)
        self.threshold = threshold
        self.save_every = save_every

        self.raw_head = (["No", "Tanggal & Jam", "Detik ke-", "Status", "Kelas Tertinggi", "Confidence Tertinggi (%)"]
                         + [f"{disp(c)} (%)" for c in self.classes] + ["Jumlah Orang", "FPS"])
        self.chg_head = ["No", "Kelas Tertinggi", "Mulai", "Selesai", "Mulai Detik ke-", "Selesai Detik ke-",
                         "Durasi (detik)", "Confidence Rata-rata (%)", "Confidence Maks (%)",
                         f"Pernah ≥ Ambang ({threshold * 100:.0f}%)", "Kegiatan Berbahaya"]
        self.evt_head = ["No", "Kelas", "Mulai", "Selesai", "Durasi (detik)", "Confidence Maks (%)", "File Video"]

        self.raw_rows, self.chg_rows, self.events = [], [], []
        self.raw_csv = open(bak / "raw.csv", "w", newline="", encoding="utf-8-sig")
        self.raw_w = csv.writer(self.raw_csv)
        self.raw_w.writerow(self.raw_head)
        self.chg_csv = open(bak / "perubahan.csv", "w", newline="", encoding="utf-8-sig")
        self.chg_w = csv.writer(self.chg_csv)
        self.chg_w.writerow(self.chg_head)

        self.t_start = time.time()
        self._sec = None          # detik (integer sejak mulai) yang sedang dikumpulkan
        self._acc = []            # probabilitas yang terkumpul di detik ini
        self._last_probs = None
        self._info = {}
        self.seg = None           # segmen kelas tertinggi yang sedang berjalan
        self._lock = threading.Lock()
        self._last_save = time.time()
        self._saving = False
        self.closed = False

    # ------------------------------------------------------------------ input
    def update(self, now, probs, status, n_person, fps, new_prediction):
        """Dipanggil setiap frame. probs = array 7 kelas atau None."""
        if self.closed:
            return
        sec = int(now - self.t_start)
        if self._sec is None:
            self._sec = sec
        if sec != self._sec:
            # tulis detik sebelumnya (dan isi detik yang terlewat bila FPS sangat rendah)
            for s in range(self._sec, sec):
                self._flush_second(s)
            self._sec = sec
            self._acc = []
        if probs is not None and new_prediction:
            self._acc.append(np.asarray(probs, dtype=np.float64))
            self._last_probs = np.asarray(probs, dtype=np.float64)
        if probs is None and new_prediction:
            self._last_probs = None
        self._info = {"status": status, "n": n_person, "fps": fps}
        if time.time() - self._last_save > self.save_every and not self._saving:
            self._last_save = time.time()
            self.save_async()

    def _flush_second(self, s):
        if self._acc:
            p = np.mean(self._acc, axis=0)
        else:
            p = self._last_probs  # prediksi terakhir masih berlaku
        self._acc = []
        ts = self.t_start + s
        if p is None:
            status = self._info.get("status") or STATUS_NO_PERSON
            if not status.startswith(STATUS_COLLECT):
                status = STATUS_NO_PERSON
            else:
                status = STATUS_COLLECT
            best, best_p = f"- ({status})", None
            pct = [None] * len(self.classes)
        else:
            b = int(np.argmax(p))
            best, best_p = disp(self.classes[b]), float(p[b]) * 100
            status = "Terdeteksi" if p[b] >= self.threshold else "Tidak yakin"
            pct = [round(float(x) * 100, 2) for x in p]
        row = [len(self.raw_rows) + 1, _fmt_dt(ts), s, status, best,
               None if best_p is None else round(best_p, 2), *pct,
               self._info.get("n", 0), round(float(self._info.get("fps", 0)), 1)]
        with self._lock:
            self.raw_rows.append(row)
        self.raw_w.writerow(row)
        self.raw_csv.flush()
        self._update_segment(s, ts, best, p)

    def _update_segment(self, s, ts, best, p):
        conf = None if p is None else float(np.max(p)) * 100
        cls_key = None if p is None else self.classes[int(np.argmax(p))]
        if self.seg is not None and self.seg["label"] == best:
            self.seg["end_s"], self.seg["end_ts"] = s, ts
            if conf is not None:
                self.seg["confs"].append(conf)
            return
        if self.seg is not None:
            self._close_segment()
        self.seg = {"label": best, "key": cls_key, "start_s": s, "end_s": s, "start_ts": ts, "end_ts": ts,
                    "confs": [] if conf is None else [conf]}

    def _close_segment(self):
        g = self.seg
        if g is None:
            return
        confs = g["confs"]
        row = [len(self.chg_rows) + 1, g["label"], _fmt_dt(g["start_ts"]), _fmt_dt(g["end_ts"] + 1),
               g["start_s"], g["end_s"] + 1, g["end_s"] - g["start_s"] + 1,
               round(float(np.mean(confs)), 2) if confs else None,
               round(float(np.max(confs)), 2) if confs else None,
               ("Ya" if confs and max(confs) >= self.threshold * 100 else "Tidak") if confs else "-",
               "Ya" if g["key"] in self.danger else "Tidak"]
        with self._lock:
            self.chg_rows.append(row)
        self.chg_w.writerow(row)
        self.chg_csv.flush()
        self.seg = None

    def add_event(self, ev):
        with self._lock:
            self.events.append([len(self.events) + 1, disp(ev["cls"]), _fmt_dt(ev["start"]), _fmt_dt(ev["end"]),
                                round(ev["end"] - ev["start"], 1), round(ev["max_conf"] * 100, 2),
                                ev.get("file", "")])

    def current_segment(self):
        if self.seg is None:
            return None
        return {"label": self.seg["label"], "duration": self.seg["end_s"] - self.seg["start_s"] + 1}

    # ------------------------------------------------------------------ output
    def _snapshot(self, final=False):
        with self._lock:
            raw = list(self.raw_rows)
            chg = list(self.chg_rows)
            evts = list(self.events)
        if not final and self.seg is not None:  # segmen yang masih berjalan ikut ditampilkan
            g = self.seg
            confs = g["confs"]
            chg.append([len(chg) + 1, g["label"] + " (masih berlangsung)", _fmt_dt(g["start_ts"]),
                        _fmt_dt(g["end_ts"] + 1), g["start_s"], g["end_s"] + 1, g["end_s"] - g["start_s"] + 1,
                        round(float(np.mean(confs)), 2) if confs else None,
                        round(float(np.max(confs)), 2) if confs else None, "-",
                        "Ya" if g["key"] in self.danger else "Tidak"])
        return raw, chg, evts

    def _write_files(self, final=False):
        raw, chg, evts = self._snapshot(final)
        # ---- RAW
        wb = Workbook()
        ws = wb.active
        ws.title = "Data RAW per Detik"
        ws.append(self.raw_head)
        for r in raw:
            ws.append(r)
        _style_sheet(ws, [7, 20, 9, 16, 22, 13] + [12] * len(self.classes) + [9, 7])
        self._atomic_save(wb, self.raw_path)

        # ---- PERUBAHAN
        wb = Workbook()
        ws = wb.active
        ws.title = "Perubahan Kelas"
        ws.append(self.chg_head)
        for r in chg:
            ws.append(r)
            if r[-1] == "Ya":
                for c in ws[ws.max_row]:
                    c.fill = DANGER_FILL
        _style_sheet(ws, [7, 30, 20, 20, 10, 10, 10, 13, 13, 13, 12])

        ws2 = wb.create_sheet("Ringkasan Durasi")
        ws2.append(["Kelas", "Total Durasi (detik)", "Total Durasi (jam:mnt:dtk)", "Jumlah Kemunculan"])
        tot = {}
        for r in chg:
            k = r[1].replace(" (masih berlangsung)", "")
            d, n = tot.get(k, (0, 0))
            tot[k] = (d + r[6], n + 1)
        for k in [disp(c) for c in self.classes] + sorted(k for k in tot if k.startswith("-")):
            d, n = tot.get(k, (0, 0))
            ws2.append([k, d, time.strftime("%H:%M:%S", time.gmtime(d)), n])
        _style_sheet(ws2, [30, 20, 24, 20])

        ws3 = wb.create_sheet("Video Kejadian Bahaya")
        ws3.append(self.evt_head)
        for r in evts:
            ws3.append(r)
        _style_sheet(ws3, [7, 14, 20, 20, 13, 16, 46])
        self._atomic_save(wb, self.chg_path)

    @staticmethod
    def _atomic_save(wb, path):
        tmp = path.with_suffix(".tmp.xlsx")
        try:
            wb.save(tmp)
            os.replace(tmp, path)
        except PermissionError:
            # file sedang dibuka di Excel (Windows mengunci file) -> simpan ke nama lain
            alt = path.with_name(path.stem + "_terbaru.xlsx")
            try:
                os.replace(tmp, alt)
            except OSError:
                pass

    def save_async(self):
        def job():
            self._saving = True
            try:
                self._write_files()
            except Exception as e:  # jangan sampai mematikan deteksi
                print(f"[recorder] gagal menyimpan Excel: {e}")
            finally:
                self._saving = False
        threading.Thread(target=job, daemon=True).start()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._sec is not None:
            self._flush_second(self._sec)
        self._close_segment()
        while self._saving:
            time.sleep(0.05)
        self._write_files(final=True)
        self.raw_csv.close()
        self.chg_csv.close()


class DangerVideoRecorder:
    """
    Menyimpan klip video saat salah satu kegiatan berbahaya >= ambang.
    Klip berisi `pre` detik SEBELUM kejadian (dari buffer) sampai `post` detik setelah
    kejadian terakhir; klip dipotong maksimal `max_len` detik.
    """

    def __init__(self, video_dir, pre=5.0, post=5.0, max_len=120.0, on_event=None):
        self.dir = Path(video_dir)
        self.pre, self.post, self.max_len = pre, post, max_len
        self.ring = deque()        # (t, jpeg bytes)
        self.writer = None
        self.fourcc = None
        self.cur = None
        self.on_event = on_event
        self.n_saved = 0

    def _open(self, t, size, fps, cls, conf):
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"{datetime.fromtimestamp(t).strftime('%Y%m%d_%H%M%S')}_{cls.replace(' ', '_')}.mp4"
        path = self.dir / name
        fps = float(min(max(fps, 2.0), 30.0))
        for fourcc in ("avc1", "mp4v"):  # avc1 (H.264) bisa diputar di browser; mp4v sebagai cadangan
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if w.isOpened():
                break
            w.release()
        self.writer, self.fourcc = w, fourcc
        self.cur = {"cls": cls, "max_conf": conf, "start": t, "last": t, "end": t, "file": str(path),
                    "name": name, "size": size, "classes": {cls: conf}}
        for _, jpg in self.ring:  # tulis buffer sebelum kejadian
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None and (img.shape[1], img.shape[0]) == size:
                self.writer.write(img)
        if self.ring:
            self.cur["start"] = self.ring[0][0]

    def _close(self):
        if self.writer is not None:
            self.writer.release()
        ev = self.cur
        self.writer, self.cur = None, None
        if ev:
            self.n_saved += 1
            ev["cls"] = max(ev["classes"], key=ev["classes"].get)  # kelas dengan confidence tertinggi
            # nama file = waktu mulai + kelas dengan confidence tertinggi selama klip
            new = Path(ev["file"]).with_name(f"{ev['name'][:15]}_{ev['cls'].replace(' ', '_')}.mp4")
            if new != Path(ev["file"]) and not new.exists():
                try:
                    os.replace(ev["file"], new)
                    ev["file"], ev["name"] = str(new), new.name
                except OSError:
                    pass
            if self.fourcc != "avc1":
                # bukan daemon: saat server dimatikan, Python menunggu konversi selesai (file tidak rusak)
                threading.Thread(target=to_h264, args=(ev["file"],), daemon=False).start()
            if self.on_event:
                self.on_event(ev)

    def update(self, t, frame, fps, trigger):
        """trigger = (kelas, confidence) jika ada kegiatan berbahaya >= ambang, selain itu None."""
        size = (frame.shape[1], frame.shape[0])
        if self.writer is None:
            if trigger:
                self._open(t, size, fps, *trigger)
            else:
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.ring.append((t, jpg.tobytes()))
                while self.ring and t - self.ring[0][0] > self.pre:
                    self.ring.popleft()
                return
        if size == self.cur["size"]:
            self.writer.write(frame)
        self.cur["end"] = t
        if trigger:
            cls, conf = trigger
            self.cur["last"] = t
            self.cur["classes"][cls] = max(conf, self.cur["classes"].get(cls, 0))
            self.cur["max_conf"] = max(self.cur["max_conf"], conf)
        if t - self.cur["last"] > self.post or t - self.cur["start"] > self.max_len:
            self._close()
            self.ring.clear()

    @property
    def recording(self):
        return self.writer is not None

    def close(self):
        if self.writer is not None:
            self._close()
        self.ring.clear()
