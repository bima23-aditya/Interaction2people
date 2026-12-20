# Base Station: Monitoring Interaksi 2 Orang
### Hutan Kampus UNESA Lidah Wetan

Website kontrol lokal untuk komputer utama. Base Station membuka **banyak kamera sekaligus**,
menjalankan **YOLO-Pose + LSTM** (model `results_lstm_v3`) dari repo ini, lalu menampilkan hasil
deteksi 7 kegiatan setiap kamera secara realtime. Perekaman data **bisa dinyalakan atau
dimatikan per kamera**.

Pra-proses dan klasifikasinya memanggil langsung fungsi di `realtime_lstm.py` dan `train_lstm.py`,
jadi hasilnya sama persis dengan program realtime aslinya.

---

## 1. Instalasi (sekali saja)

Ikuti instalasi di `README.md` utama (PyTorch + `requirements.txt`), lalu pasang paket tambahan:

```bash
pip install -r basestation/requirements_basestation.txt
```

## 2. Menjalankan

**Windows:** klik dua kali `BaseStation_Interaction2people/JALANKAN_BASESTATION.bat`.

**Linux / macOS:** `bash BaseStation_Interaction2people/jalankan_basestation.sh`.
Skrip ini otomatis pindah ke folder repo, mengaktifkan venv (di folder repo atau folder
induknya), dan memasang paket tambahan jika belum ada.

**Atau lewat terminal** (dari folder repo):

```bash
python basestation/app.py
```

Browser akan terbuka otomatis di **http://localhost:5000**.

| Opsi | Default | Keterangan |
|---|---|---|
| `--port` | `5000` | port website |
| `--host` | `127.0.0.1` | isi `0.0.0.0` supaya bisa dipantau dari laptop/HP lain di jaringan yang sama (buka `http://IP-komputer-utama:5000`) |
| `--data` | `data` | folder penyimpanan rekaman |
| `--no-browser` | – | jangan buka browser otomatis |

Untuk **mematikan dengan aman**, tekan `Ctrl + C` di jendela terminal. Semua Excel dan video
akan disimpan dulu sebelum program berhenti.

---

## 3. Cara pakai (untuk pemula)

1. **Tambah Kamera**, lalu klik **Cari Kamera Otomatis**. Kamera yang ditemukan muncul dengan
   gambar kecil; klik salah satunya. Bisa juga mengetik index secara manual:
   - `0` = kamera bawaan laptop, `1`, `2`, `3` … = kamera USB tambahan
   - `rtsp://user:pass@192.168.1.10:554/stream` = kamera IP / CCTV
   - path file video (`data_interaction/data_uji/Punching/Punching New_1.mp4`) untuk uji coba
2. Kamera langsung menampilkan kerangka tubuh, kegiatan terdeteksi, dan persentase ke-7 kegiatan.
3. Di bawah tiap kamera ada 2 saklar:
   - **Simpan Excel**: menyimpan 2 file Excel (RAW dan PERUBAHAN)
   - **Video Bahaya**: menyimpan klip video saat kegiatan berbahaya terdeteksi

   Jika kedua saklar **mati**, sistem hanya melakukan **deteksi realtime tanpa menyimpan apa pun**.
4. Tombol **Rekam Semua** dan **Stop Rekam Semua** menyalakan atau mematikan rekam di semua kamera sekaligus.
5. Tab **Data Rekaman** untuk mengunduh Excel dan memutar video.

Daftar kamera dan pengaturan tersimpan di `basestation/config.json`, jadi kamera tidak perlu
ditambahkan ulang saat server dinyalakan lagi.

---

## 4. Data yang tersimpan

```
data/
├── kamera_0/                                  ← satu folder per index kamera
│   └── sesi_20261220_222500/                  ← satu folder setiap kali rekam dinyalakan
│       ├── RAW_kamera_0_20261220_222500.xlsx
│       ├── PERUBAHAN_kamera_0_20261220_222500.xlsx
│       ├── video_bahaya/
│       │   └── 20261220_222531_punching.mp4
│       ├── info_sesi.json                     ← model, ambang & pengaturan saat merekam
│       └── _cadangan_csv/                     ← raw.csv & perubahan.csv (ditulis tiap detik)
├── kamera_1/
└── kamera_Pos_Utara/                          ← kamera IP/file memakai nama kamera
```

### RAW_….xlsx: satu baris per detik
| Kolom | Isi |
|---|---|
| Tanggal & Jam, Detik ke- | waktu baris |
| Status | `Terdeteksi` (≥ ambang), `Tidak yakin`, `Tidak ada orang`, `Mengumpulkan data` |
| Kelas Tertinggi, Confidence Tertinggi (%) | kegiatan dengan persentase terbesar |
| Hand Shake … Random (%) | **confidence ke-7 kegiatan** (rata-rata prediksi dalam detik itu) |
| Jumlah Orang, FPS | info tambahan |

### PERUBAHAN_….xlsx: hanya saat kegiatan tertinggi berganti
- **Perubahan Kelas**: satu baris untuk setiap segmen (misal *Hugging* lalu *Punching*), berisi waktu
  mulai, waktu selesai, detik ke-, **durasi (detik)**, confidence rata-rata/maks, dan apakah
  termasuk kegiatan berbahaya. Baris berbahaya diberi warna merah muda.
- **Ringkasan Durasi**: total durasi dan jumlah kemunculan tiap kegiatan.
- **Video Kejadian Bahaya**: daftar klip video beserta file-nya.

### video_bahaya/
Klip mulai direkam saat salah satu kegiatan berbahaya (default 6 kelas selain *random*) mencapai
**≥ ambang** (default 80%). Klip ikut menyertakan **5 detik sebelum** kejadian dan berakhir
**5 detik setelah** kejadian terakhir. Nama file memakai kegiatan dengan confidence tertinggi.
Video otomatis dikonversi ke H.264 sehingga bisa diputar di browser.

Excel ditulis ulang setiap 30 detik dan saat rekam dimatikan. Jika file Excel sedang dibuka di
Microsoft Excel, data disimpan ke `…_terbaru.xlsx`. Jika komputer mati mendadak, data per detik
tetap utuh di `_cadangan_csv/`.

---

## 5. Pengaturan (tab Pengaturan)

- **Model YOLO-Pose**: `yolo26n` (cepat, tanpa GPU) · `yolo26s` · `yolo26m` (paling akurat, butuh GPU)
- **Ambang confidence**: batas "Terdeteksi" sekaligus pemicu video
- **Kegiatan berbahaya**: pilih kelas mana yang memicu rekam video
- **Detik sebelum/sesudah kejadian**, panjang maksimal klip, interval simpan Excel
- **Bunyi peringatan** dan **mulai otomatis** saat server dinyalakan (berguna untuk komputer di pos)

## 6. Tips performa

Setiap kamera memakai model YOLO-Pose sendiri (pelacak ByteTrack terpisah); model LSTM dipakai
bersama. Perkiraan kasar:
- **Tanpa GPU**: 1–2 kamera dengan `yolo26n` + imgsz 320–416
- **GPU NVIDIA**: 4+ kamera, bisa memakai `yolo26s`/`yolo26m` + FP16

Jika FPS turun di bawah ±8, kurangi imgsz atau jumlah kamera. LSTM membutuhkan gerakan yang
cukup halus.

## 7. Struktur kode

| File | Fungsi |
|---|---|
| `basestation/app.py` | web server Flask: API, stream video MJPEG, unduh data |
| `basestation/engine.py` | thread per kamera: YOLO-Pose → LSTM, pemicu bahaya |
| `basestation/recorder.py` | penulis Excel RAW/PERUBAHAN dan perekam video kejadian |
| `basestation/static/` | tampilan website (HTML/CSS/JS murni, bisa dipakai **offline**) |
