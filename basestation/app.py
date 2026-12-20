"""
BASE STATION — Monitoring Interaksi 2 Orang, Hutan Kampus UNESA Lidah Wetan
Web server lokal (Flask) untuk mengontrol banyak kamera + deteksi YOLO-Pose & LSTM.

Jalankan dari folder repo:
    python basestation/app.py
lalu buka http://localhost:5000 di browser (otomatis terbuka).

Opsi:
    --port 5000          port web
    --host 0.0.0.0       0.0.0.0 = bisa dibuka dari komputer lain di jaringan yang sama
    --data data          folder penyimpanan data rekaman
    --no-browser         jangan buka browser otomatis
"""
import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory  # noqa: E402

import engine as eng_mod  # noqa: E402

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")
ENGINE = None


def ok(**kw):
    return jsonify({"ok": True, **kw})


def fail(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def get_cam(cam_id):
    cam = ENGINE.cameras.get(cam_id)
    if cam is None:
        abort(404)
    return cam


# ---------------------------------------------------------------------- halaman
@app.route("/")
def index():
    return send_from_directory(HERE / "static", "index.html")


@app.route("/api/system")
def api_system():
    return jsonify(ENGINE.system_info())


@app.route("/api/status")
def api_status():
    since = int(request.args.get("since", 0))
    cams = [c.summary() for c in list(ENGINE.cameras.values())]
    events = [e for e in list(ENGINE.events) if e["id"] > since]
    return jsonify({"cameras": cams, "events": events, "server_time": time.strftime("%Y-%m-%d %H:%M:%S")})


# ---------------------------------------------------------------------- kamera
@app.route("/api/cameras", methods=["POST"])
def api_add_camera():
    d = request.get_json(force=True)
    try:
        cam = ENGINE.add_camera(source=d.get("source", ""), name=d.get("name", ""), mirror=d.get("mirror", False),
                                loop_video=d.get("loop_video", True), record_excel=d.get("record_excel", False),
                                record_video=d.get("record_video", False))
    except ValueError as e:
        return fail(str(e))
    if d.get("start", True):
        cam.start()
    return ok(camera=cam.summary())


@app.route("/api/cameras/<cam_id>", methods=["DELETE"])
def api_remove_camera(cam_id):
    get_cam(cam_id)
    ENGINE.remove_camera(cam_id)
    return ok()


@app.route("/api/cameras/<cam_id>", methods=["PATCH"])
def api_update_camera(cam_id):
    get_cam(cam_id)
    cam = ENGINE.update_camera(cam_id, **request.get_json(force=True))
    return ok(camera=cam.summary())


@app.route("/api/cameras/<cam_id>/start", methods=["POST"])
def api_start(cam_id):
    get_cam(cam_id).start()
    return ok()


@app.route("/api/cameras/<cam_id>/stop", methods=["POST"])
def api_stop(cam_id):
    cam = get_cam(cam_id)
    threading.Thread(target=cam.stop, daemon=True).start()
    return ok()


@app.route("/api/all", methods=["POST"])
def api_all():
    d = request.get_json(force=True)
    action = d.get("action")
    for cam in list(ENGINE.cameras.values()):
        if action == "start":
            cam.start()
        elif action == "stop":
            threading.Thread(target=cam.stop, daemon=True).start()
        elif action in ("record_on", "record_off"):
            on = action == "record_on"
            cam.set_recording(on, on)
    ENGINE.save_config()
    return ok()


@app.route("/api/scan")
def api_scan():
    used = {str(c.source) for c in ENGINE.cameras.values() if c.state != eng_mod.STATE_OFF}
    n = int(request.args.get("max", 8))
    return jsonify({"cameras": eng_mod.scan_cameras(n, skip=used)})


@app.route("/api/settings", methods=["POST"])
def api_settings():
    ENGINE.update_settings(request.get_json(force=True))
    return ok(settings=ENGINE.settings,
              note="Perubahan model/resolusi berlaku saat kamera dimulai ulang.")


# ---------------------------------------------------------------------- video stream
def mjpeg(cam):
    last = -1
    while True:
        with cam.cond:
            cam.cond.wait_for(lambda: cam.jpeg_seq != last, timeout=2.0)
            jpg, seq = cam.jpeg, cam.jpeg_seq
        if jpg is None or seq == last:
            # kamera dihapus / dimatikan -> tutup stream agar thread server tidak menumpuk
            if cam.id not in ENGINE.cameras or cam.state in (eng_mod.STATE_OFF, eng_mod.STATE_ERROR):
                return
            continue
        last = seq
        yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"


@app.route("/video/<cam_id>")
def video(cam_id):
    cam = get_cam(cam_id)
    return Response(mjpeg(cam), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-cache, no-store"})


@app.route("/snapshot/<cam_id>")
def snapshot(cam_id):
    cam = get_cam(cam_id)
    if cam.jpeg is None:
        abort(404)
    return Response(cam.jpeg, mimetype="image/jpeg")


# ---------------------------------------------------------------------- data rekaman
def _human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


@app.route("/api/data")
def api_data():
    root = ENGINE.data_dir
    out = []
    for cam_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sessions = []
        for sd in sorted((p for p in cam_dir.iterdir() if p.is_dir()), reverse=True):
            files = []
            for f in sorted(sd.rglob("*")):
                if f.is_file() and "_cadangan_csv" not in f.parts and not f.name.endswith((".tmp.xlsx", ".h264.mp4")):
                    rel = f.relative_to(root).as_posix()
                    kind = "excel" if f.suffix == ".xlsx" else "video" if f.suffix == ".mp4" else "lain"
                    files.append({"name": f.name, "path": rel, "size": _human(f.stat().st_size), "kind": kind,
                                  "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime))})
            sessions.append({"name": sd.name, "path": sd.relative_to(root).as_posix(), "files": files,
                             "n_video": sum(f["kind"] == "video" for f in files)})
        out.append({"camera": cam_dir.name, "sessions": sessions})
    total, used, free = shutil.disk_usage(root)
    return jsonify({"root": str(root), "tree": out, "disk_free": _human(free), "disk_total": _human(total)})


@app.route("/data/<path:rel>")
def data_file(rel):
    root = ENGINE.data_dir.resolve()
    p = (root / rel).resolve()
    if root not in p.parents or not p.is_file():
        abort(404)
    return send_file(p, as_attachment=request.args.get("dl") == "1", conditional=True)


@app.route("/api/data/delete", methods=["POST"])
def api_data_delete():
    rel = request.get_json(force=True).get("path", "")
    root = ENGINE.data_dir.resolve()
    p = (root / rel).resolve()
    if root not in p.parents or not p.is_dir() or not p.name.startswith("sesi_"):
        return fail("Hanya folder sesi yang bisa dihapus")
    for c in ENGINE.cameras.values():
        if c.session_dir and Path(c.session_dir).resolve() == p:
            return fail("Sesi ini sedang merekam. Matikan rekam dulu.")
    shutil.rmtree(p)
    return ok()


@app.route("/api/open_folder", methods=["POST"])
def api_open_folder():
    rel = (request.get_json(silent=True) or {}).get("path", "")
    root = ENGINE.data_dir.resolve()
    p = (root / rel).resolve() if rel else root
    if p != root and root not in p.parents:
        return fail("Folder tidak valid")
    try:
        if platform.system() == "Windows":
            os.startfile(str(p))  # noqa
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception as e:
        return fail(f"Tidak bisa membuka folder: {e}")
    return ok()


# ---------------------------------------------------------------------- main
def main():
    global ENGINE
    ap = argparse.ArgumentParser(description="Base Station deteksi interaksi 2 orang")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 agar bisa diakses dari komputer lain")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--data", default=str(eng_mod.ROOT / "data"), help="folder data rekaman")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    os.chdir(eng_mod.ROOT)  # bobot YOLO diunduh/dibaca di folder repo
    print("=" * 64)
    print(" BASE STATION - Deteksi Interaksi 2 Orang | Hutan Kampus UNESA")
    print("=" * 64)
    print("Memuat model LSTM ...")
    ENGINE = eng_mod.Engine(args.data, args.config)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"\n>>> Buka di browser: {url}")
    print(f">>> Data rekaman  : {ENGINE.data_dir}")
    print(">>> Tekan Ctrl+C di jendela ini untuk mematikan server (data yang sedang direkam akan disimpan).\n")
    def _graceful(*_):  # SIGTERM / tombol tutup jendela (Windows: SIGBREAK) -> simpan data dulu
        raise KeyboardInterrupt
    for sig in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _graceful)
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    finally:
        print("\nMenyimpan data & menghentikan kamera ...")
        ENGINE.shutdown()
        print("Selesai.")


if __name__ == "__main__":
    main()
