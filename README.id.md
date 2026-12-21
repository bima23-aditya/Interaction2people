# Interaction2people

[English](README.md) | **Bahasa Indonesia**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26--Pose-111F68" alt="YOLO26-Pose">
  <img src="https://img.shields.io/badge/OpenCV-video-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Flask-Base%20Station-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/akurasi%20uji-79.3%25-2E7D32" alt="Accuracy">
</p>

Pengenalan **interaksi dua orang** secara real-time dari video atau webcam.
Pose tubuh setiap orang dideteksi dengan **YOLO-Pose**, keypoint-nya disusun menjadi
sekuens gerakan, lalu sekuens tersebut diklasifikasikan dengan **LSTM**.

Proyek ini juga dilengkapi **Base Station**: dashboard web lokal yang memantau beberapa
kamera sekaligus, menampilkan interaksi yang terdeteksi di setiap kamera secara real-time, serta
dapat merekam hasil deteksi ke Excel dan menyimpan klip video kejadian berbahaya.

> **Catatan branch:** Base Station (`basestation/`, `BaseStation_Interaction2people/`) hanya ada
> di branch **`website`**. Branch `main` hanya berisi pipeline pose → LSTM.

<!-- TODO: tambahkan screenshot atau GIF realtime_lstm.py dan dashboard Base Station di sini, mis.
![Dashboard Base Station](docs/basestation.png)
-->

Kelas interaksi yang dikenali:

| Kode | Kelas | Keterangan |
|---|---|---|
| 0 | `hand shake` | berjabat tangan |
| 1 | `hugging` | berpelukan |
| 2 | `kick` | menendang |
| 3 | `pointting` | menunjuk (ejaan `pointting` adalah nama kelas yang dipakai di kode dan folder) |
| 4 | `punching` | meninju |
| 5 | `push` | mendorong |
| 6 | `random` | tidak ada interaksi (orang berjalan, berdiri, dll.) |

---

## Daftar Isi

- [Mulai Cepat](#mulai-cepat)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Library](#library)
- [Hasil](#hasil)
- [Instalasi](#instalasi)
- [Cara Pakai](#cara-pakai)
- [Struktur Repository](#struktur-repository)
- [Riwayat Model](#riwayat-model)
- [Keterbatasan](#keterbatasan)
- [Pemecahan Masalah](#pemecahan-masalah)
- [Sitasi dan Ucapan Terima Kasih](#sitasi-dan-ucapan-terima-kasih)
- [Lisensi](#lisensi)

---

## Mulai Cepat

Menjalankan model terlatih di webcam dengan empat perintah (model terlatih sudah ada di repo,
tidak perlu mengunduh dataset):

```bash
# clone dangkal branch website (riwayat lengkap ~730 MB karena berisi video)
git clone --depth 1 -b website https://github.com/bima23-aditya/Interaction2people.git
cd Interaction2people
pip install torch torchvision && pip install -r requirements.txt
python realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26n-pose.pt
```

Atau jalankan dashboard web multi-kamera:

```bash
pip install -r basestation/requirements_basestation.txt
python basestation/app.py          # membuka http://localhost:5000
```

---

## Dataset

Data berasal dari dua sumber:

1. **UT-Interaction**, diambil dari Kaggle
   ([duynm619/utinteraction](https://www.kaggle.com/datasets/duynm619/utinteraction/data)):
   120 klip video (20 sekuens × 6 kelas), 30 FPS, resolusi rendah (sekitar 400×270 px).
2. **Dataset milik kami**: 211 klip yang mencakup semua kelas, termasuk kelas `random`
   (tanpa interaksi) (720p/1080p, 24–30 FPS).

Data dibagi menjadi **data latih** dan **data uji** yang terpisah. Data uji tidak pernah
dipakai selama training.

| Kelas | Latih (`data_train`) | di antaranya milik kami | Uji (`data_uji`, semua milik kami) |
|---|---|---|---|
| hand shake | 24 | 4 | 20 |
| hugging | 25 | 5 | 20 |
| kick | 28 | 8 | 20 |
| pointting | 32 | 12 | 20 |
| punching | 34 | 14 | 20 |
| push | 29 | 9 | 20 |
| random | 19 | 19 | 20 |
| **Total** | **191** | **71** | **140** |

Data latih berisi seluruh 120 klip UT-Interaction ditambah 71 klip milik kami.

**Dataset milik kami sudah ada di repository ini** di folder `data_interaction/` (~720 MB).
**UT-Interaction tidak disertakan**: unduh dari Kaggle lalu salin klipnya, dengan nama file
aslinya, ke folder kelas yang sesuai di `data_interaction/data_train/`:

```
data_interaction/
├── data_train/
│   ├── hand shake/   Handshake AI_1.mp4, ...   + klip UT 4_1_0.avi, 8_2_0.avi, ...
│   ├── hugging/                                + klip UT 2_1_1.avi, ...
│   ├── ...
│   └── random/       video_001.mp4, ...
└── data_uji/
    ├── Handshake/
    ├── Hugging/
    ├── Kicking New/
    ├── ...
    └── random/
```

Nama folder kelas dinormalisasi otomatis. Contohnya `Handshake` menjadi `hand shake`,
`Kicking New` menjadi `kick`, dan `Pushing` menjadi `push`, sehingga folder latih dan uji boleh
memakai nama yang berbeda.

Penamaan file:
- Klip UT-Interaction mengikuti pola `<id>_<sekuens>_<kode kelas>`, mis. `13_3_2.avi`
  (sekuens 3, kelas 2 = kick).
- Klip lain boleh bernama bebas, mis. `Kicking 3.mp4`. Labelnya diambil dari nama folder, dan
  grup cross-validation-nya adalah nama tanpa nomor di ujung.

<!-- TODO: nyatakan bahwa semua orang yang tampil di video milik kami setuju videonya dipublikasikan. -->

---

## Pipeline

Proyek ini punya dua fase. **Fase offline** membangun model dari dataset, dan **fase online**
memakai model tersebut pada video langsung. Kedua fase memakai kode pra-proses yang sama
(`train_lstm.py`), sehingga input yang dilihat model saat training dan saat real-time benar-benar
sama.

> **Warna diagram:** 🟦 data / input · 🟩 pemrosesan · 🟪 model · 🟨 keputusan / output ·
> 🟥 perekaman

### 🧪 Offline: membangun model

```mermaid
flowchart LR
    V["🎞️ <b>Video dataset</b><br/>data_interaction/"]
    E["🦴 <b>extract_keypoints.py</b><br/>YOLO26-Pose + ByteTrack"]
    C["📄 <b>Keypoint CSV</b><br/>17 keypoint / orang"]
    Q["📊 <b>Laporan kualitas</b><br/>+ video visualisasi"]
    P["⚙️ <b>Pra-proses</b><br/>train_lstm.py"]
    T["🧠 <b>Training</b><br/>BiLSTM + attention"]
    M[("💾 <b>Model</b><br/>lstm_interaction.pt")]
    V --> E --> C --> P --> T --> M
    E -.-> Q
    classDef data fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    classDef proc fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef model fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef aux fill:#F5F5F5,stroke:#9E9E9E,color:#333,stroke-dasharray:4 3
    class V,C data
    class E,P proc
    class T,M model
    class Q aux
```

### 🎥 Online: pemakaian real-time

```mermaid
flowchart LR
    S["📷 <b>Kamera</b><br/>webcam · kamera IP<br/>file video"]
    Y["🦴 <b>YOLO26-Pose</b><br/>+ ByteTrack"]
    W["🪟 <b>Jendela geser</b><br/>3,5 dtk terakhir"]
    P["⚙️ <b>Pra-proses</b><br/>sama seperti training"]
    L["🧠 <b>LSTM</b><br/>setiap 3 frame"]
    M[("💾 lstm_interaction.pt")]
    D{"prob. tertinggi<br/>≥ 0,8 ?"}
    OK["✅ <b>Kelas interaksi</b><br/>ditampilkan"]
    NO["❔ <b>Tidak yakin</b>"]
    S --> Y --> W --> P --> L --> D
    M -.-> L
    D -- ya --> OK
    D -- tidak --> NO
    classDef data fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    classDef proc fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef model fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef out fill:#FFF8E1,stroke:#F9A825,color:#4A3400
    class S data
    class Y,W,P proc
    class L,M model
    class D,OK,NO out
```

---

### 🦴 Tahap 1 · Deteksi pose

| | |
|---|---|
| **Alat** | YOLO26-Pose + ByteTrack (Ultralytics) |
| **Pemanggilan** | `model.track(frame, persist=True, tracker="bytetrack.yaml")` |
| **Output per orang** | bounding box · **ID track** · **17 keypoint COCO** (x, y, confidence) |
| **Keypoint** | hidung, mata, telinga, bahu, siku, pergelangan tangan, pinggul, lutut, pergelangan kaki |

ByteTrack menjaga ID track setiap orang tetap sama dari frame ke frame.

### 📊 Tahap 2 · Ekstraksi keypoint dan cek kualitas

`extract_keypoints.py` menjalankan tahap 1 pada setiap video dataset dan menulis **satu CSV per
video**. Untuk setiap klip, skrip ini juga membuat **video visualisasi** dan menambahkan satu
baris ke **laporan kualitas** `keypoints_vis/laporan_kualitas.csv`:

| Tanda | Arti |
|---|---|
| 🔴 orang hilang | satu orang tidak terdeteksi, mis. tertutup tubuh orang lain |
| 🟡 keypoint lemah | terlalu banyak keypoint ber-confidence rendah |
| 🟣 lompatan posisi | identitas dua orang kemungkinan tertukar |

Setiap klip dinilai **BAGUS**, **CEK**, atau **JELEK**, sehingga klip yang buruk bisa dibuang
sebelum training.

### ⚙️ Tahap 3 · Pra-proses (`train_lstm.py`)

```mermaid
flowchart LR
    A["📄 <b>Keypoint mentah</b><br/>semua orang, setiap frame"]
    B["👥 <b>Pilih 2 orang</b><br/>2 box terbesar<br/>slots A / B<br/><i>pencocokan Hungarian</i>"]
    C["🩹 <b>Isi celah</b><br/>interpolasi linear<br/>frame yang hilang"]
    D["📐 <b>Normalisasi</b><br/>pusat di pinggul<br/>÷ tinggi badan"]
    E["⏱️ <b>Resample</b><br/>ke 30 FPS"]
    F["🧮 <b>Fitur</b><br/>172 per frame"]
    G["🎞️ <b>Sekuens</b><br/>48 × 172"]
    A --> B --> C --> D --> E --> F --> G
    classDef s fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef io fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    class B,C,D,E,F s
    class A,G io
```

| Fungsi | Kegunaan |
|---|---|
| `canonical_class`, `parse_name` | membaca kelas dari nama folder atau nama file UT-Interaction, serta grup cross-validation |
| `select_two_persons_arrays` | mengambil **2 orang terbesar** per frame dan mencocokkannya ke slot tetap A/B dengan algoritma Hungarian (`scipy.optimize.linear_sum_assignment`), sehingga slot tetap benar meski ID track tertukar atau hilang |
| `fill_and_normalize` | mengisi frame yang hilang dengan **interpolasi linear**, memusatkan koordinat pada rata-rata posisi pinggul, lalu membaginya dengan median tinggi badan, sehingga resolusi dan jarak kamera tidak berpengaruh |
| `resample_fps` | mengubah klip yang bukan 30 FPS menjadi **30 FPS** agar kecepatan gerak bisa dibandingkan |
| `make_features` | menyusun **172 fitur** per frame (lihat diagram di bawah) |
| `load_dataset` | menjalankan semua langkah di atas untuk satu folder dan menyimpan hasilnya sebagai cache `preprocessed*.pkl` (dibuat ulang bila CSV berubah) |

```mermaid
%%{init: {"theme": "base", "themeVariables": {"pie1": "#64B5F6", "pie2": "#81C784", "pie3": "#BA68C8", "pie4": "#FFB74D", "pieStrokeColor": "#ffffff", "pieOuterStrokeColor": "#cfd8dc", "pieSectionTextColor": "#102027", "pieTitleTextSize": "18px", "pieLegendTextSize": "14px"}}}%%
pie showData
    title 172 fitur per frame
    "Posisi (2 × 17 × 2)" : 68
    "Kecepatan (2 × 17 × 2)" : 68
    "Confidence (2 × 17)" : 34
    "Ada/tidaknya orang (2)" : 2
```

### 🧠 Tahap 4 · Model dan training (`train_lstm.py`)

Setiap klip menjadi sekuens **48 frame × 172 fitur**, lalu diklasifikasikan oleh
`LSTMClassifier`:

```mermaid
flowchart LR
    I["🎞️ <b>Input</b><br/>48 × 172"]
    N["LayerNorm"]
    P["Linear 172 → 128<br/>ReLU · Dropout 0.4"]
    L["🔁 <b>BiLSTM</b><br/>2 lapis<br/>128 × 2 arah"]
    A["🎯 <b>Attention pooling</b>"]
    M["➗ <b>Mean pooling</b>"]
    C["⊕ concat<br/>512"]
    H["Dropout · Linear 512 → 7"]
    S["📊 <b>Softmax</b><br/>probabilitas 7 kelas"]
    I --> N --> P --> L
    L --> A --> C
    L --> M --> C
    C --> H --> S
    classDef io fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    classDef layer fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef key fill:#EDE7F6,stroke:#5E35B1,color:#22124A,stroke-width:2px
    class I,S io
    class N,P,C,H layer
    class L,A,M key
```

| Pengaturan training | Nilai |
|---|---|
| Loss | cross-entropy, label smoothing 0,1 |
| Optimizer | AdamW, lr 2e-3, weight decay 1e-2 |
| Jadwal LR | OneCycle |
| Gradient clipping | 1,0 |
| Epoch · batch size · seed | 150 · 16 · 42 |

**Augmentasi** (hanya saat training, di kelas `Dataset`):

| Augmentasi | Pengaturan |
|---|---|
| ✂️ potong waktu | ambil 80–100% bagian klip secara acak |
| 🪞 cermin horizontal | peluang 50%; keypoint kiri/kanan dan slot A/B ditukar |
| 🔄 rotasi · skala · geser | ±10° · 0,85–1,15 · ±0,15 |
| 🌫️ noise | Gaussian, σ 0,01 |
| 🙈 oklusi | 5% keypoint dibuang |

**Evaluasi**
- **Cross-validation GroupKFold 10-fold** pada data latih (`cross_validate`, `cv_groups`). Klip
  UT-Interaction dikelompokkan per sekuens dan klip milik kami per nama, sehingga klip yang
  berkaitan tidak pernah muncul di data latih dan data validasi pada fold yang sama.
  Pengecualian: bila semua klip suatu kelas jatuh di satu grup (kelas `random`), setiap klip
  dijadikan grup sendiri.
- Model final dilatih dengan seluruh data latih lalu dievaluasi pada **data uji terpisah**
  `data_uji` (`evaluate_test`).

### 🎥 Tahap 5 · Inferensi real-time (`realtime_lstm.py`)

| # | Yang terjadi |
|---|---|
| 1 | `open_camera` membuka webcam (mencoba beberapa backend OpenCV) atau file video |
| 2 | setiap frame melewati tahap 1; hasil deteksi masuk ke `deque` yang menyimpan **3,5 detik** terakhir |
| 3 | setiap **3 frame**, setelah buffer berisi **≥ 2,5 detik**, `window_features` menerapkan pra-proses tahap 3 yang sama persis |
| 4 | LSTM menghasilkan 7 probabilitas; kelas teratas ditampilkan bila **≥ 0,8**, jika tidak muncul "Tidak yakin" |
| 5 | `draw_skeleton` dan `draw_panel` menggambar kerangka dan bar probabilitas; `--output` / `--log` menyimpan video dan prediksi |

---

## Arsitektur Sistem

**Base Station** (`basestation/`) menjalankan pipeline yang sama untuk beberapa kamera sekaligus
dan menampilkan hasilnya di browser.

```mermaid
flowchart TB
    CAM["📷 <b>Sumber kamera</b><br/>USB · kamera IP (RTSP) · file video"]

    subgraph ENG["🧠 basestation/engine.py — Engine"]
        direction LR
        W1["🎥 <b>CameraWorker 1</b><br/>YOLO-Pose + ByteTrack"]
        W2["🎥 <b>CameraWorker 2</b><br/>YOLO-Pose + ByteTrack"]
        WN["🎥 <b>CameraWorker N</b><br/>…"]
        LSTM[("🧠 <b>LSTM bersama</b><br/>satu model, dikunci")]
        WN --> LSTM
        W2 --> LSTM
        W1 --> LSTM
    end

    subgraph SRV["🌐 basestation/app.py — Flask"]
        API["<b>REST API</b> · <b>MJPEG stream</b><br/>unduhan · berhenti aman"]
    end

    subgraph UI["🖥️ Browser — HTML · CSS · JS"]
        direction LR
        G["📺 Grid kamera"]
        B["📊 Probabilitas<br/>+ kejadian 🔔"]
        R["📁 Data Rekaman"]
        ST["⚙️ Pengaturan"]
    end

    subgraph REC["💾 basestation/recorder.py"]
        direction LR
        XL["📗 <b>ExcelRecorder</b><br/>RAW · PERUBAHAN"]
        VD["🎬 <b>DangerVideoRecorder</b><br/>5 dtk sebelum + 5 dtk sesudah"]
    end

    DISK[("🗂️ <b>data/kamera_n/sesi_…</b><br/>xlsx · mp4 · info_sesi.json")]

    CAM --> ENG
    ENG <--> API
    API <-- "MJPEG · /api/status (0,5 dtk) · /api/*" --> UI
    ENG --> REC --> DISK

    classDef ui fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    classDef srv fill:#FFF3E0,stroke:#FB8C00,color:#4A2800
    classDef eng fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef mdl fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef rec fill:#FCE4EC,stroke:#D81B60,color:#4A0B22
    classDef ext fill:#F5F5F5,stroke:#757575,color:#222
    class G,B,R,ST ui
    class API srv
    class W1,W2,WN eng
    class LSTM mdl
    class XL,VD rec
    class CAM,DISK ext
    style UI fill:#F6FAFF,stroke:#90CAF9,color:#0D2A4A
    style SRV fill:#FFFBF5,stroke:#FFCC80,color:#4A2800
    style ENG fill:#F7FCF7,stroke:#A5D6A7,color:#123D17
    style REC fill:#FFF7FA,stroke:#F48FB1,color:#4A0B22
```

### 🔁 Yang dilakukan satu worker kamera pada setiap frame

```mermaid
flowchart LR
    A["📷 <b>Baca frame</b><br/>OpenCV"] --> B["🦴 <b>YOLO26-Pose</b><br/>+ ByteTrack"]
    B --> C["🪟 <b>Masuk jendela</b><br/>3,5 dtk terakhir"]
    C --> D{"tiap frame ke-3<br/>dan buffer ≥ 2,5 dtk?"}
    D -- ya --> E["🧠 <b>LSTM</b><br/>7 probabilitas"]
    E --> I{"kelas bahaya<br/>≥ ambang?"}
    I -- ya --> J["🚨 <b>Kejadian + alarm</b><br/>🎬 simpan klip"]
    D -- tidak --> F
    I -- tidak --> F
    J --> F["🖌️ <b>Gambar</b><br/>kerangka + panel"]
    F --> G["📺 <b>Stream</b><br/>JPEG, ≤ 15 FPS"]
    F --> H["📗 <b>Excel</b><br/>1 baris / detik"]
    classDef s fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef m fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef d fill:#FFF8E1,stroke:#F9A825,color:#4A3400
    classDef r fill:#FCE4EC,stroke:#D81B60,color:#4A0B22
    class A,B,C,F,G s
    class E m
    class D,I d
    class H,J r
```

### 🚨 Yang terjadi saat ada kejadian berbahaya

```mermaid
sequenceDiagram
    autonumber
    participant C as 📷 Kamera
    participant W as 🎥 CameraWorker
    participant L as 🧠 LSTM
    participant V as 🎬 DangerVideoRecorder
    participant B as 🖥️ Browser
    loop setiap frame
        C->>W: frame
        W->>V: frame ke ring buffer 5 dtk
    end
    W->>L: jendela 3,5 dtk (48 × 172)
    L-->>W: probabilitas
    Note over W: contoh: punching = 0,91 ≥ 0,8
    W->>V: picu
    V->>V: tulis 5 dtk sebelum + rekam 5 dtk sesudah
    V->>V: ffmpeg → H.264 mp4
    B->>W: GET /api/status
    W-->>B: kejadian baru
    Note over B: 🔔 suara alarm + kejadian di daftar
```

### ✨ Poin desain utama

| | Poin desain | Alasan |
|---|---|---|
| 🧵 | **Satu thread per kamera**, masing-masing dengan model YOLO-Pose dan tracker ByteTrack sendiri | orang dari kamera berbeda tidak pernah tercampur |
| 🧠 | **Satu LSTM bersama**, dilindungi lock | dimuat sekali, hemat memori |
| 🎯 | **Kode yang sama dengan `realtime_lstm.py`** (`window_features` + pra-proses `train_lstm`) | prediksi dashboard identik dengan skrip |
| 📺 | **Stream MJPEG** (`multipart/x-mixed-replace`), dibatasi `stream_fps` (default 15) | video langsung cukup dengan tag `<img>`, hemat CPU |
| 🔄 | Browser **meminta `/api/status` setiap 0,5 detik** | probabilitas, FPS, jumlah orang, dan kejadian baru |
| ⏪ | **Ring buffer** video 5 detik terakhir | klip bahaya ikut merekam kejadian *sebelum* pemicu |
| 🛡️ | Excel disimpan **secara atomik** (file sementara → rename) + **cadangan CSV tiap detik**; Ctrl+C menyimpan semuanya dulu | data tidak hilang saat crash |
| 🎞️ | **File video bisa dipakai sebagai kamera**, diputar sesuai kecepatan asli dan diulang | pengujian tanpa kamera |
| 📴 | **Tanpa CDN**; suara alarm dibuat dengan WebAudio | tetap berjalan offline setelah bobot YOLO terunduh |

<details>
<summary><b>REST API</b> (<code>basestation/app.py</code>), klik untuk membuka</summary>

| Endpoint | Metode | Kegunaan |
|---|---|---|
| `/` | GET | halaman dashboard |
| `/api/system` | GET | perangkat (CPU/GPU), model, dan daftar kelas |
| `/api/status` | GET | status setiap kamera + kejadian baru |
| `/api/cameras` | POST | menambah kamera |
| `/api/cameras/<id>` | PATCH / DELETE | mengubah atau menghapus kamera |
| `/api/cameras/<id>/start`, `/stop` | POST | menyalakan / mematikan kamera |
| `/api/all` | POST | mulai/berhenti merekam di semua kamera |
| `/api/scan` | GET | mencari kamera USB (dengan thumbnail) |
| `/api/settings` | POST | mengubah pengaturan |
| `/video/<id>` | GET | stream langsung MJPEG |
| `/snapshot/<id>` | GET | satu frame JPEG |
| `/api/data` | GET | daftar rekaman |
| `/data/<path>` | GET | memutar atau mengunduh rekaman |
| `/api/data/delete` | POST | menghapus rekaman |
| `/api/open_folder` | POST | membuka folder rekaman di file manager |

</details>

---

## Library

Library dibagi menjadi dua kelompok: library untuk **training model** (offline, dijalankan
sekali pada dataset) dan library untuk **deteksi otomatis di website** (Base Station, berjalan
terus-menerus pada kamera langsung). Beberapa library dipakai di kedua kelompok, tetapi untuk
pekerjaan yang berbeda.

```mermaid
flowchart TB
    subgraph TR["🧪 TRAINING — offline"]
        direction LR
        t1["🦴 Ultralytics<br/>ekstraksi keypoint"]
        t2["📄 pandas<br/>baca CSV"]
        t3["🧮 NumPy · SciPy<br/>pra-proses"]
        t4["🔥 PyTorch<br/>latih BiLSTM"]
        t5["📏 scikit-learn<br/>GroupKFold · metrik"]
        t6["📈 matplotlib<br/>confusion matrix"]
        t1 --> t2 --> t3 --> t4 --> t5 --> t6
    end
    M[("💾 lstm_interaction.pt")]
    subgraph WEB["🌐 WEBSITE — deteksi otomatis"]
        direction LR
        w1["📷 OpenCV<br/>baca kamera"]
        w2["🦴 Ultralytics<br/>pose + pelacakan"]
        w3["🧮 NumPy · SciPy<br/>pra-proses yang sama"]
        w4["🔥 PyTorch<br/>inferensi LSTM"]
        w5["🌐 Flask<br/>dashboard · API · stream"]
        w6["📗 openpyxl · 🎬 imageio-ffmpeg<br/>Excel · klip video"]
        w1 --> w2 --> w3 --> w4 --> w5
        w4 --> w6
    end
    TR ==> M ==> WEB
    classDef tr fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    classDef web fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef m fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    class t1,t2,t3,t4,t5,t6 tr
    class w1,w2,w3,w4,w5,w6 web
    class M m
    style TR fill:#F6FAFF,stroke:#90CAF9,color:#0D2A4A
    style WEB fill:#F7FCF7,stroke:#A5D6A7,color:#123D17
```

### 📋 Ringkasan

| Library | 🧪 Training | 🌐 Deteksi di website |
|---|:---:|:---:|
| PyTorch | ✅ training | ✅ inferensi |
| Ultralytics (YOLO26-Pose) | ✅ | ✅ |
| OpenCV | ✅ | ✅ |
| NumPy | ✅ | ✅ |
| SciPy | ✅ | ✅ |
| pandas | ✅ | ➖ |
| scikit-learn | ✅ | ➖ |
| matplotlib | ✅ | ➖ |
| MediaPipe | ⚪ hanya pembanding | – |
| Flask | – | ✅ |
| openpyxl | – | ✅ |
| imageio-ffmpeg | – | ✅ |

✅ dipakai · ➖ harus terpasang (di-import oleh `train_lstm.py`) tetapi tidak dipakai saat
deteksi · ⚪ opsional · – tidak dipakai

`realtime_lstm.py` (deteksi di jendela desktop) memakai library yang sama dengan website,
kecuali Flask, openpyxl, dan imageio-ffmpeg.

### 🧪 1. Library untuk training

Dipakai oleh `extract_keypoints.py` dan `train_lstm.py`. Instalasi: `requirements.txt`.

| Library | File | Fungsinya saat training |
|---|---|---|
| **Ultralytics** | `extract_keypoints.py` | menjalankan YOLO26-Pose (`yolo26m-pose.pt`, imgsz 640) + ByteTrack pada setiap video dataset untuk mendapatkan 17 keypoint setiap orang |
| **OpenCV** | `extract_keypoints.py` | membaca video dataset frame demi frame; menggambar dan menulis video visualisasi (`VideoWriter`) |
| **pandas** | `train_lstm.py` | membaca file CSV keypoint menjadi tabel |
| **NumPy** | `train_lstm.py` | interpolasi, normalisasi, resample ke 30 FPS, perhitungan kecepatan dan 172 fitur, augmentasi |
| **SciPy** | `train_lstm.py` | `linear_sum_assignment` (algoritma Hungarian) mencocokkan 2 orang ke slot A/B antar frame |
| **PyTorch** | `train_lstm.py` | mendefinisikan `LSTMClassifier`; melatihnya dengan AdamW, OneCycleLR, CrossEntropyLoss, dan gradient clipping di CPU, CUDA, atau MPS; menyimpan model dengan `torch.save` |
| **scikit-learn** | `train_lstm.py` | `GroupKFold` untuk cross-validation 10-fold; `classification_report` dan `confusion_matrix` untuk laporan |
| **matplotlib** | `train_lstm.py` | membuat `cv_confusion_matrix.png` dan `test_confusion_matrix.png` (backend `Agg`, tanpa jendela) |
| **MediaPipe** *(opsional)* | `pose_detection.py`, `compare_pose.py` | MediaPipe Pose, hanya untuk dibandingkan dengan YOLO-Pose saat memilih model pose |
| **lap**, **torchvision** | (dependensi) | dibutuhkan Ultralytics (pemecah assignment untuk ByteTrack, operasi gambar) |

Library standar: `argparse` (opsi), `glob` / `os` (mencari file), `csv` (CSV keypoint dan
laporan kualitas), `pickle` (cache `preprocessed*.pkl`), `json` (`config.json` model), `re`
(membaca nama file).

### 🌐 2. Library untuk deteksi otomatis di website

Dipakai oleh `basestation/` (yang juga meng-import `realtime_lstm.py` dan `train_lstm.py`).
Instalasi: `requirements.txt` + `basestation/requirements_basestation.txt`.

| Library | File | Fungsinya di website |
|---|---|---|
| **OpenCV** | `engine.py`, `recorder.py` | membuka kamera USB, kamera IP RTSP, dan file video (`VideoCapture`); menggambar kerangka dan panel; meng-encode setiap frame ke JPEG untuk stream langsung dan thumbnail kamera (`imencode`); menulis klip bahaya (`VideoWriter`) |
| **Ultralytics** | `engine.py` | satu model YOLO26-Pose + tracker ByteTrack **per kamera** (`model.track(..., persist=True)`), default `yolo26n-pose.pt` agar cepat |
| **NumPy** | `engine.py`, `train_lstm.py` | buffer keypoint jendela 3,5 detik dan fiturnya |
| **SciPy** | `train_lstm.py` | pencocokan slot yang sama seperti saat training, sehingga prediksi identik |
| **PyTorch** | `engine.py` | memuat model terlatih sekali (`torch.load`) dan hanya menjalankan **inferensi** (`torch.no_grad`, softmax), dipakai bersama semua kamera dengan lock |
| **Flask** | `app.py` | web server: halaman dashboard, REST API (`/api/...`), stream langsung MJPEG (`/video/<id>`), memutar dan mengunduh rekaman |
| **openpyxl** | `recorder.py` | menulis file Excel RAW dan PERUBAHAN beserta formatnya (lebar kolom, header berwarna, baris bahaya disorot) |
| **imageio-ffmpeg** | `recorder.py` | menyediakan `ffmpeg` bawaan untuk mengubah klip bahaya ke H.264 agar bisa diputar di browser |

Library standar: `threading` (satu thread per kamera, lock, penyimpanan di latar belakang),
`collections.deque` (jendela keypoint 3,5 detik, ring buffer video 5 detik, log kejadian),
`subprocess` (menjalankan ffmpeg, membuka folder rekaman), `signal` (Ctrl+C menyimpan semuanya
sebelum keluar), `webbrowser` (membuka dashboard), `base64` (thumbnail kamera), `json`
(`config.json`, `info_sesi.json`), `csv` (cadangan tiap detik), `pathlib` / `shutil` (folder
rekaman).

Front end (`basestation/static/`): **HTML, CSS, dan JavaScript** murni, tanpa framework dan
tanpa CDN. `fetch()` memanggil API dan meminta `/api/status` secara berkala,
`<img src="/video/<id>">` menampilkan stream, dan **WebAudio API** membuat suara peringatan.

---

## Hasil

Model final di `results_lstm_v3/` (7 kelas), dilatih dengan `data_train` (191 klip).

### Data uji (`data_uji`, 140 klip, tidak pernah dilihat saat training)

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| hand shake | 0,762 | 0,800 | 0,780 |
| hugging | 1,000 | 0,950 | 0,974 |
| kick | 0,941 | 0,800 | 0,865 |
| pointting | 0,700 | 0,700 | 0,700 |
| punching | 0,667 | 0,800 | 0,727 |
| push | 0,842 | 0,800 | 0,821 |
| random | 0,700 | 0,700 | 0,700 |
| **Akurasi** | | | **0,793** |
| **Rata-rata makro** | 0,802 | 0,793 | 0,795 |

![Confusion matrix data uji](results_lstm_v3/test_confusion_matrix.png)

### Cross-validation (10-fold pada `data_train`)

Akurasi keseluruhan **0,780**, F1 makro **0,783**. Akurasi per fold 0,782 ± 0,169: rentangnya
lebar karena setiap fold validasi hanya berisi sekitar 19 klip.

Laporan lengkap, confusion matrix, dan prediksi per video ada di `results_lstm_v3/`
(`test_*` untuk data uji, `cv_*` untuk cross-validation).

---

## Instalasi

Membutuhkan Python 3.10–3.12. GPU NVIDIA disarankan tetapi tidak wajib.

```bash
# clone lengkap (~730 MB, termasuk dataset kami)
git clone -b website https://github.com/bima23-aditya/Interaction2people.git
# atau hanya versi terbaru, lebih cepat:
# git clone --depth 1 -b website https://github.com/bima23-aditya/Interaction2people.git
cd Interaction2people

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# PyTorch dengan dukungan GPU (CUDA 12.8). Hanya CPU: pip install torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# khusus Base Station
pip install -r basestation/requirements_basestation.txt
```

Bobot YOLO-Pose (`yolo26n-pose.pt`, `yolo26s-pose.pt`, `yolo26m-pose.pt`) diunduh otomatis oleh
Ultralytics saat pertama kali dipakai, jadi jalankan pertama kali dengan koneksi internet.
YOLO26 membutuhkan versi `ultralytics` yang baru: bila bobot tidak ditemukan, jalankan
`pip install -U ultralytics`.

`mediapipe` hanya dibutuhkan untuk skrip pembanding `pose_detection.py` dan `compare_pose.py`.

---

## Cara Pakai

### 1. Deteksi real-time (webcam atau video)

```bash
# webcam bawaan (indeks 0), model terbaru, model pose cepat (cocok untuk CPU)
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26n-pose.pt

# model pose yang sama dengan saat ekstraksi dataset (lebih akurat, disarankan pakai GPU)
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26m-pose.pt --imgsz 640

# dari file video, menyimpan video beranotasi dan log prediksi
python ./realtime_lstm.py --source "data_interaction/data_uji/Kicking New/Kicking New_01.mp4" --model results_lstm_v3/lstm_interaction.pt --output result.mp4 --log predictions.csv

# tampilkan webcam yang tersedia, lalu pakai webcam lain
python ./realtime_lstm.py --list-cameras
python ./realtime_lstm.py --source 1 --model results_lstm_v3/lstm_interaction.pt
```

> **Selalu sertakan `--model results_lstm_v3/lstm_interaction.pt`.** Nilai default `--model`
> adalah model lama 6 kelas di `hasil_lstm/`, yang tidak punya kelas `random`.

Semua opsi:

| Opsi | Default | Keterangan |
|---|---|---|
| `--source` | `0` | indeks webcam atau path video |
| `--model` | `hasil_lstm/lstm_interaction.pt` | model LSTM (pakai `results_lstm_v3/...`, lihat di atas) |
| `--model-pose` | `yolo26m-pose.pt` | model YOLO-Pose (`n` tercepat di CPU, `m` paling tahan oklusi) |
| `--imgsz` | `480` | resolusi inferensi YOLO |
| `--conf` | `0.3` | confidence minimum deteksi orang |
| `--device` | `auto` | `auto`, `cpu`, atau `cuda` |
| `--half` | – | FP16 di GPU (lebih cepat) |
| `--window` | `3.5` | panjang jendela aksi (detik) |
| `--min-window` | `2.5` | minimal detik di buffer sebelum prediksi pertama |
| `--stride` | `3` | klasifikasi setiap N frame |
| `--min-prob` | `0.8` | ambang probabilitas; di bawahnya layar menampilkan "Tidak yakin" |
| `--display-width` | `800` | lebar tampilan (video dataset kecil diperbesar) |
| `--cam-backend` | `auto` | backend kamera OpenCV |
| `--cam-width`, `--cam-height` | `640`, `480` | resolusi webcam |
| `--list-cameras` | – | tampilkan webcam yang tersedia lalu keluar |
| `--mirror` | – | cerminkan gambar webcam |
| `--output` | – | simpan video beranotasi (mp4) |
| `--log` | – | simpan riwayat prediksi ke CSV |
| `--no-show` | – | tanpa jendela (mis. di server) |

Tombol: `q` / `Esc` untuk keluar, `r` untuk mengosongkan buffer.

### 2. Ekstraksi keypoint dataset

```bash
python ./extract_keypoints.py                    # semua video di data_interaction/ (latih + uji)
python ./extract_keypoints.py --skip-existing    # hanya video yang belum diekstrak
python ./extract_keypoints.py --only hugging     # satu kelas, atau satu nama video
python ./extract_keypoints.py --no-vis           # tanpa video visualisasi (lebih cepat)
```

Default: `--model yolo26m-pose.pt`, `--imgsz 640`, `--conf 0.25`. Sangat disarankan memakai GPU:
ekstraksi seluruh dataset di CPU memakan waktu lama.

Output:
- `keypoints/data_train/<kelas>/<video>_keypoints.csv` dan
  `keypoints/data_uji/<kelas>/<video>_keypoints.csv`: data latih dan data uji.
- `keypoints_vis/<split>/<kelas>/<video>.mp4`: video visualisasi tiap klip.
- `keypoints_vis/laporan_kualitas.csv`: ringkasan kualitas (BAGUS, CEK, JELEK), diurutkan dari
  yang terburuk, beserta rentang frame yang bermasalah.

Cara membaca video visualisasi:
- **A (cyan)** dan **B (magenta)** adalah dua orang yang dipakai untuk training. Kerangka abu-abu
  diabaikan.
- Warna keypoint menunjukkan confidence: hijau ≥ 0,5, kuning 0,3–0,5, merah < 0,3.
- Timeline di bawah video punya satu kolom per frame: hijau = bagus, kuning = keypoint lemah,
  ungu = lompatan posisi, merah = orang hilang.

Untuk mengecualikan suatu klip, hapus atau pindahkan CSV-nya keluar dari `keypoints/`.

### 3. Training

```bash
python ./train_lstm.py --out-dir results_lstm_v4      # CV pada data latih + model final + evaluasi data uji
python ./train_lstm.py --out-dir results_lstm_v4 --no-cv        # tanpa cross-validation
python ./train_lstm.py --out-dir results_lstm_v3 --test-only    # hanya evaluasi model tersimpan pada data uji
python ./train_lstm.py --out-dir results_lstm_v4 --device cpu   # paksa CPU
```

> **Selalu sertakan `--out-dir`.** Default-nya `hasil_lstm`, jadi training tanpa opsi ini akan
> menimpa model lama di sana. Pakai nama folder baru agar `results_lstm_v3/` tetap utuh.

| Opsi | Default | Keterangan |
|---|---|---|
| `--data` | `keypoints/data_train` | CSV data latih (satu subfolder per kelas) |
| `--test` | `keypoints/data_uji` | CSV data uji untuk evaluasi akhir |
| `--no-test` | – | lewati evaluasi data uji |
| `--test-only` | – | hanya evaluasi model tersimpan di `--out-dir` |
| `--out-dir` | `hasil_lstm` | folder output model dan laporan |
| `--seq-len` | `48` | jumlah frame per sekuens (di-resample) |
| `--hidden`, `--layers`, `--dropout` | `128`, `2`, `0.4` | ukuran LSTM |
| `--epochs`, `--batch-size` | `150`, `16` | |
| `--lr`, `--weight-decay` | `2e-3`, `1e-2` | |
| `--folds` | `10` | jumlah fold cross-validation |
| `--seed` | `42` | |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, atau `mps` |
| `--no-cv` | – | lewati cross-validation |
| `--predict` | – | prediksi satu CSV keypoint dengan model tersimpan |

Output di folder `--out-dir`:
- `lstm_interaction.pt` (model) dan `config.json` (opsi yang dipakai);
- `cv_report.txt`, `cv_confusion_matrix.png`, `cv_predictions.csv` (cross-validation pada data
  latih);
- `test_report.txt`, `test_confusion_matrix.png`, `test_predictions.csv` (data uji).

### 4. Memprediksi satu klip dari CSV-nya

```bash
python ./train_lstm.py --out-dir results_lstm_v3 --predict "keypoints/data_uji/kick/Kicking New_01_keypoints.csv"
```

### 5. Base Station (dashboard web)

Pasang paket tambahan (Flask, openpyxl, imageio-ffmpeg) sekali, lalu jalankan server dari folder
utama repository:

```bash
pip install -r basestation/requirements_basestation.txt
python basestation/app.py
```

Atau pakai launcher, yang mengaktifkan venv (di dalam repo atau di folder induknya), memasang
paket tambahan bila belum ada, lalu menjalankan server:
- **Windows:** klik dua kali `BaseStation_Interaction2people/JALANKAN_BASESTATION.bat`
- **Linux / macOS:** `bash BaseStation_Interaction2people/jalankan_basestation.sh`

Browser terbuka otomatis di **http://localhost:5000**. Untuk berhenti dengan aman, tekan
`Ctrl + C` di terminal: semua file Excel dan video disimpan sebelum program keluar.

| Opsi | Default | Keterangan |
|---|---|---|
| `--port` | `5000` | port web server |
| `--host` | `127.0.0.1` | pakai `0.0.0.0` agar dashboard bisa dibuka dari laptop/HP lain di jaringan yang sama (`http://<IP-komputer>:5000`) |
| `--data` | `data` | folder rekaman |
| `--config` | `basestation/config.json` | daftar kamera dan pengaturan |
| `--no-browser` | – | jangan buka browser otomatis |

> **Keamanan:** dashboard tidak memiliki login. Dengan `--host 0.0.0.0`, siapa pun di jaringan
> yang sama bisa melihat kamera, mengubah pengaturan, serta mengunduh atau menghapus rekaman.
> Gunakan hanya di jaringan yang tepercaya.

Cara pakai:
1. **Tambah Kamera** → **Cari Kamera Otomatis**, lalu klik salah satu kamera. Sumber juga bisa
   diketik manual: `0`, `1`, `2`, … untuk kamera USB, URL `rtsp://…` untuk kamera IP/CCTV, atau
   path file video untuk pengujian.
2. Setiap kamera menampilkan kerangka tubuh, interaksi yang terdeteksi, dan probabilitas ke-7
   kelas.
3. Setiap kamera punya dua sakelar:
   - **Simpan Excel**: menulis file `RAW` (satu baris per detik berisi probabilitas setiap
     kelas) dan file `PERUBAHAN` (satu baris setiap kali kelas teratas berganti, beserta
     durasinya, ditambah ringkasan durasi).
   - **Video Bahaya**: menyimpan klip ketika kelas berbahaya mencapai ambang (default 80%),
     termasuk 5 detik sebelum dan 5 detik sesudah kejadian (maksimal 120 detik per klip). Video
     diubah ke H.264 agar bisa diputar di browser.

   Bila kedua sakelar mati, kamera hanya melakukan deteksi langsung tanpa menyimpan apa pun.
4. **Rekam Semua / Stop Rekam Semua** menyalakan/mematikan perekaman di semua kamera.
5. Tab **Data Rekaman** menampilkan daftar rekaman untuk diunduh atau diputar.
6. Tab **Pengaturan** mengatur model YOLO-Pose, ambang confidence, kelas mana yang dianggap
   berbahaya, panjang klip, suara peringatan, dan autostart.

Pengaturan default (`basestation/config.json`): LSTM `results_lstm_v3/lstm_interaction.pt`,
YOLO-Pose `yolo26n-pose.pt` dengan imgsz 480, ambang 0,8. Secara default **semua kelas kecuali
`random` dianggap berbahaya**, termasuk hand shake dan hugging; hilangkan centang kelas yang
tidak perlu memicu peringatan di tab Pengaturan.

Daftar kamera dan pengaturan disimpan di `basestation/config.json`, sehingga kamera tidak perlu
ditambahkan ulang setelah restart.

Rekaman disimpan per kamera dan per sesi:

```
data/
└── kamera_0/
    └── sesi_20261220_222500/
        ├── RAW_kamera_0_20261220_222500.xlsx
        ├── PERUBAHAN_kamera_0_20261220_222500.xlsx
        ├── video_bahaya/20261220_222531_punching.mp4
        ├── info_sesi.json          (model, ambang, dan pengaturan yang dipakai)
        └── _cadangan_csv/          (cadangan CSV yang ditulis setiap detik)
```

Folder `data/` ada di `.gitignore`, sehingga rekaman tidak pernah ter-push ke GitHub.

Panduan performa: tanpa GPU, 1–2 kamera dengan `yolo26n` di imgsz 320–416; dengan GPU NVIDIA,
4+ kamera, bisa memakai `yolo26s`/`yolo26m` dengan FP16. Bila FPS turun di bawah sekitar 8,
turunkan imgsz atau jumlah kamera.

Detail lebih lanjut ada di
[`basestation/README_BASESTATION.md`](basestation/README_BASESTATION.md).

---

## Struktur Repository

| File | Kegunaan |
|---|---|
| `realtime_lstm.py` | deteksi interaksi real-time (YOLO-Pose + LSTM) |
| `extract_keypoints.py` | ekstraksi keypoint dataset dengan visualisasi dan laporan kualitas |
| `train_lstm.py` | pra-proses, training, dan evaluasi LSTM |
| `yolo_pose_detection.py` | deteksi pose YOLO pada satu video (eksperimen penanganan oklusi) |
| `pose_detection.py` | deteksi pose dengan MediaPipe (sebagai pembanding) |
| `compare_pose.py` | membandingkan hasil MediaPipe dan YOLO-Pose berdampingan |
| `basestation/app.py` | web server Base Station (Flask): API, stream video MJPEG, unduhan |
| `basestation/engine.py` | satu thread per kamera: YOLO-Pose → LSTM, pemicu bahaya |
| `basestation/recorder.py` | penulis Excel (RAW/PERUBAHAN) dan perekam video kejadian |
| `basestation/static/` | antarmuka dashboard (HTML/CSS/JS murni, bisa offline) |
| `basestation/config.json` | daftar kamera dan pengaturan Base Station yang tersimpan |
| `BaseStation_Interaction2people/` | skrip launcher (`.bat` untuk Windows, `.sh` untuk Linux/macOS) |
| `results_lstm_v3/` | model terbaru (7 kelas) beserta laporan data uji dan cross-validation |
| `hasil_lstm/`, `hasil_lstm_v2/` | model lama 6 kelas (tanpa `random`), lihat di bawah |
| `data_interaction/` | dataset milik kami (UT-Interaction harus ditambahkan dari Kaggle) |
| `keypoints_vis/laporan_kualitas.csv` | laporan kualitas keypoint setiap klip |
| `requirements.txt` | dependensi Python |

---

## Riwayat Model

| Folder | Kelas | Evaluasi | Akurasi |
|---|---|---|---|
| `hasil_lstm/` | 6 (tanpa `random`) | CV 10-fold | 0,916 ± 0,053 |
| `hasil_lstm_v2/` | 6 (tanpa `random`) | CV 10-fold | 0,781 (per fold 0,762 ± 0,269) |
| `results_lstm_v3/` | 7 | CV 10-fold / data uji terpisah | 0,780 / **0,793** |

Akurasi di atas tidak bisa dibandingkan langsung: model-model ini dievaluasi pada data dan
jumlah kelas yang berbeda, dan hanya v3 yang diuji pada data uji terpisah.
**Gunakan `results_lstm_v3/`.**

---

## Keterbatasan

- **Hugging** adalah kelas tersulit bagi deteksi pose: saat dua orang berpelukan, tubuh mereka
  menyatu dan YOLO-Pose sering hanya mendeteksi satu orang. Meski begitu, LSTM tetap
  mengklasifikasikannya dengan baik di data uji (F1 0,974).
- **Pointing dan random** paling sering tertukar (di data uji, 6 klip random diprediksi sebagai
  pointing dan 4 klip pointing sebagai random). Keduanya biasanya melibatkan satu orang yang
  hampir tidak bergerak.
- **Punching** kadang tertukar dengan hand shake dan push, yang juga melibatkan lengan yang
  menjulur ke arah orang lain.
- Perilaku tanpa interaksi hanya diwakili oleh kelas `random`. Aktivitas yang tidak mirip
  ke-7 kelas tetap bisa dimasukkan ke salah satunya bila probabilitasnya ≥ 80%.
- Model hanya melihat **2 orang terbesar** di frame. Di keramaian, interaksi antara orang lain
  diabaikan.
- Data uji (140 klip) direkam oleh tim yang sama dan dalam kondisi yang mirip dengan klip latih
  milik kami, sehingga akurasi pada kamera, sudut, atau pencahayaan yang sangat berbeda bisa
  lebih rendah.

---

## Pemecahan Masalah

| Masalah | Solusi |
|---|---|
| Webcam tidak ditemukan / gambar hitam | `python realtime_lstm.py --list-cameras`, lalu coba `--source` atau `--cam-backend` lain |
| Prediksi selalu "Tidak yakin" | pastikan memakai `--model results_lstm_v3/lstm_interaction.pt`; kedua orang harus terlihat utuh; coba `--min-prob 0.6` |
| FPS sangat rendah di CPU | pakai `--model-pose yolo26n-pose.pt --imgsz 320` |
| Bobot YOLO gagal diunduh | periksa koneksi internet, atau `pip install -U ultralytics` |
| Port Base Station sudah dipakai | `python basestation/app.py --port 5001` |
| Video bahaya tidak bisa diputar di browser | pastikan `imageio-ffmpeg` terpasang (`pip install -r basestation/requirements_basestation.txt`) |

---

## Sitasi dan Ucapan Terima Kasih

- **Dataset UT-Interaction:** M. S. Ryoo dan J. K. Aggarwal, *UT-Interaction Dataset, ICPR
  contest on Semantic Description of Human Activities (SDHA)*, 2010. Dipakai melalui salinan
  Kaggle yang ditautkan di atas; ikuti ketentuan penggunaan dataset aslinya.
- **YOLO26-Pose dan ByteTrack:** [Ultralytics](https://github.com/ultralytics/ultralytics).
- **MediaPipe Pose** (hanya pembanding): [Google MediaPipe](https://github.com/google-ai-edge/mediapipe).

Jika Anda memakai proyek ini, mohon sitasi sebagai:

```
<!-- TODO: penulis, judul, institusi, tahun -->
```

Penulis: <!-- TODO: nama, NIM/afiliasi, kontak -->

---

## Lisensi

<!-- TODO: pilih lisensi dan tambahkan file LICENSE.
Catatan: Ultralytics (YOLO) berlisensi AGPL-3.0, yang memengaruhi cara proyek ini boleh
didistribusikan. Video di data_interaction/ mungkin memerlukan lisensi tersendiri. -->
Lisensi belum dipilih. Sampai lisensi ditambahkan, seluruh hak cipta dimiliki oleh penulis.
