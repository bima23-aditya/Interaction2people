# Interaction2people

**English** | [Bahasa Indonesia](README.id.md)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26--Pose-111F68" alt="YOLO26-Pose">
  <img src="https://img.shields.io/badge/OpenCV-video-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Flask-Base%20Station-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/test%20accuracy-79.3%25-2E7D32" alt="Accuracy">
</p>

Real-time recognition of **two-person interactions** from video or a webcam.
Each person's body pose is detected with **YOLO-Pose**, the keypoints are assembled into
motion sequences, and the sequences are classified with an **LSTM**.

The project also includes a **Base Station**: a local web dashboard that monitors several
cameras at once, shows the detected interaction for each camera in real time, and can record
the detections to Excel and save video clips of dangerous events.

> **Branch note:** the Base Station (`basestation/`, `BaseStation_Interaction2people/`) only
> exists on the **`website`** branch. The `main` branch contains the pose → LSTM pipeline only.

<!-- TODO: add a screenshot or GIF of realtime_lstm.py and of the Base Station dashboard here, e.g.
![Base Station dashboard](docs/basestation.png)
-->

Recognized interaction classes:

| Code | Class | Description |
|---|---|---|
| 0 | `hand shake` | shaking hands |
| 1 | `hugging` | hugging |
| 2 | `kick` | kicking |
| 3 | `pointting` | pointing (the spelling `pointting` is the class name used in code and folders) |
| 4 | `punching` | punching |
| 5 | `push` | pushing |
| 6 | `random` | no interaction (people walking, standing, etc.) |

---

## Table of Contents

- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [System Architecture](#system-architecture)
- [Libraries](#libraries)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Repository Structure](#repository-structure)
- [Model History](#model-history)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Citation and Acknowledgements](#citation-and-acknowledgements)
- [License](#license)

---

## Quick Start

Run the trained model on a webcam in four commands (the trained model is included, no
dataset download needed):

```bash
# shallow clone of the website branch (the full history is ~730 MB because of the videos)
git clone --depth 1 -b website https://github.com/bima23-aditya/Interaction2people.git
cd Interaction2people
pip install torch torchvision && pip install -r requirements.txt
python realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26n-pose.pt
```

Or start the multi-camera web dashboard:

```bash
pip install -r basestation/requirements_basestation.txt
python basestation/app.py          # opens http://localhost:5000
```

---

## Dataset

The data comes from two sources:

1. **UT-Interaction**, obtained from Kaggle
   ([duynm619/utinteraction](https://www.kaggle.com/datasets/duynm619/utinteraction/data)):
   120 video clips (20 sequences × 6 classes), 30 FPS, low resolution (about 400×270 px).
2. **Our own dataset**: 211 clips covering every class, including the `random`
   (no interaction) class (720p/1080p, 24–30 FPS).

The data is split into a **training set** and a separate **test set**. The test set is never
used during training.

| Class | Train (`data_train`) | of which our own | Test (`data_uji`, all our own) |
|---|---|---|---|
| hand shake | 24 | 4 | 20 |
| hugging | 25 | 5 | 20 |
| kick | 28 | 8 | 20 |
| pointting | 32 | 12 | 20 |
| punching | 34 | 14 | 20 |
| push | 29 | 9 | 20 |
| random | 19 | 19 | 20 |
| **Total** | **191** | **71** | **140** |

The training set contains all 120 UT-Interaction clips plus 71 of our own clips.

**Our own dataset is included in this repository** under `data_interaction/` (~720 MB).
**UT-Interaction is not included**: download it from Kaggle and copy the clips, with their
original file names, into the matching class folders under `data_interaction/data_train/`:

```
data_interaction/
├── data_train/
│   ├── hand shake/   Handshake AI_1.mp4, ...   + UT clips 4_1_0.avi, 8_2_0.avi, ...
│   ├── hugging/                                + UT clips 2_1_1.avi, ...
│   ├── ...
│   └── random/       video_001.mp4, ...
└── data_uji/
    ├── Handshake/
    ├── Hugging/
    ├── Kicking New/
    ├── ...
    └── random/
```

Class folder names are normalized automatically. For example `Handshake` becomes
`hand shake`, `Kicking New` becomes `kick` and `Pushing` becomes `push`, so the train and test
folders may use different names.

File naming:
- UT-Interaction clips follow the pattern `<id>_<sequence>_<class code>`, e.g. `13_3_2.avi`
  (sequence 3, class 2 = kick).
- Other clips can have any name, e.g. `Kicking 3.mp4`. Their label is taken from the folder
  name, and their cross-validation group is the name without the trailing number.

<!-- TODO: state that everyone appearing in our own videos agreed to their publication. -->

---

## Pipeline

The project has two phases. The **offline phase** builds the model from the dataset, and the
**online phase** uses that model on live video. Both phases use the same preprocessing code
(`train_lstm.py`), so the model sees exactly the same kind of input in training and in real time.

> **Diagram colors:** 🟦 data / input · 🟩 processing · 🟪 model · 🟨 decision / output ·
> 🟥 recording

### 🧪 Offline: building the model

```mermaid
flowchart LR
    V["🎞️ <b>Dataset videos</b><br/>data_interaction/"]
    E["🦴 <b>extract_keypoints.py</b><br/>YOLO26-Pose + ByteTrack"]
    C["📄 <b>Keypoint CSV</b><br/>17 keypoints / person"]
    Q["📊 <b>Quality report</b><br/>+ visualization videos"]
    P["⚙️ <b>Preprocessing</b><br/>train_lstm.py"]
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

### 🎥 Online: real-time use

```mermaid
flowchart LR
    S["📷 <b>Camera</b><br/>webcam · IP cam<br/>video file"]
    Y["🦴 <b>YOLO26-Pose</b><br/>+ ByteTrack"]
    W["🪟 <b>Sliding window</b><br/>last 3.5 s"]
    P["⚙️ <b>Preprocessing</b><br/>same as training"]
    L["🧠 <b>LSTM</b><br/>every 3 frames"]
    M[("💾 lstm_interaction.pt")]
    D{"top prob.<br/>≥ 0.8 ?"}
    OK["✅ <b>Interaction</b><br/>class shown"]
    NO["❔ <b>Tidak yakin</b><br/>(not sure)"]
    S --> Y --> W --> P --> L --> D
    M -.-> L
    D -- yes --> OK
    D -- no --> NO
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

### 🦴 Step 1 · Pose detection

| | |
|---|---|
| **Tool** | YOLO26-Pose + ByteTrack (Ultralytics) |
| **Call** | `model.track(frame, persist=True, tracker="bytetrack.yaml")` |
| **Output per person** | bounding box · **track ID** · **17 COCO keypoints** (x, y, confidence) |
| **Keypoints** | nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles |

ByteTrack keeps each person's track ID the same from frame to frame.

### 📊 Step 2 · Keypoint extraction and quality check

`extract_keypoints.py` runs step 1 on every dataset video and writes **one CSV per video**. For
each clip it also draws a **visualization video** and adds a row to the **quality report**
`keypoints_vis/laporan_kualitas.csv`:

| Flag | Meaning |
|---|---|
| 🔴 person missing | one person not detected, e.g. hidden behind the other |
| 🟡 weak keypoints | too many keypoints with low confidence |
| 🟣 position jump | the two people probably swapped identities |

Each clip is rated **BAGUS** (good), **CEK** (check) or **JELEK** (bad), so bad clips can be
removed before training.

### ⚙️ Step 3 · Preprocessing (`train_lstm.py`)

```mermaid
flowchart LR
    A["📄 <b>Raw keypoints</b><br/>all people, every frame"]
    B["👥 <b>Pick 2 people</b><br/>2 largest boxes<br/>slots A / B<br/><i>Hungarian matching</i>"]
    C["🩹 <b>Fill gaps</b><br/>linear interpolation<br/>of missing frames"]
    D["📐 <b>Normalize</b><br/>center on hips<br/>÷ body height"]
    E["⏱️ <b>Resample</b><br/>to 30 FPS"]
    F["🧮 <b>Features</b><br/>172 per frame"]
    G["🎞️ <b>Sequence</b><br/>48 × 172"]
    A --> B --> C --> D --> E --> F --> G
    classDef s fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef io fill:#E3F2FD,stroke:#1E88E5,color:#0D2A4A
    class B,C,D,E,F s
    class A,G io
```

| Function | What it does |
|---|---|
| `canonical_class`, `parse_name` | reads the class from the folder name or the UT-Interaction file name, plus the cross-validation group |
| `select_two_persons_arrays` | keeps the **2 largest people** per frame and matches them to fixed slots A/B with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`), so the slots survive swapped or lost track IDs |
| `fill_and_normalize` | fills missing frames by **linear interpolation**, centers the coordinates on the mean hip position and divides by the median body height, so resolution and camera distance do not matter |
| `resample_fps` | resamples clips that are not 30 FPS to **30 FPS**, so velocities are comparable |
| `make_features` | builds the **172 features** per frame (see chart below) |
| `load_dataset` | runs all of the above for a folder and caches the result in `preprocessed*.pkl` (rebuilt when the CSVs change) |

```mermaid
%%{init: {"theme": "base", "themeVariables": {"pie1": "#64B5F6", "pie2": "#81C784", "pie3": "#BA68C8", "pie4": "#FFB74D", "pieStrokeColor": "#ffffff", "pieOuterStrokeColor": "#cfd8dc", "pieSectionTextColor": "#102027", "pieTitleTextSize": "18px", "pieLegendTextSize": "14px"}}}%%
pie showData
    title 172 features per frame
    "Position (2 × 17 × 2)" : 68
    "Velocity (2 × 17 × 2)" : 68
    "Confidence (2 × 17)" : 34
    "Person present (2)" : 2
```

### 🧠 Step 4 · Model and training (`train_lstm.py`)

Each clip becomes a sequence of **48 frames × 172 features**, classified by `LSTMClassifier`:

```mermaid
flowchart LR
    I["🎞️ <b>Input</b><br/>48 × 172"]
    N["LayerNorm"]
    P["Linear 172 → 128<br/>ReLU · Dropout 0.4"]
    L["🔁 <b>BiLSTM</b><br/>2 layers<br/>128 × 2 directions"]
    A["🎯 <b>Attention pooling</b>"]
    M["➗ <b>Mean pooling</b>"]
    C["⊕ concat<br/>512"]
    H["Dropout · Linear 512 → 7"]
    S["📊 <b>Softmax</b><br/>7 class probabilities"]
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

| Training setting | Value |
|---|---|
| Loss | cross-entropy, label smoothing 0.1 |
| Optimizer | AdamW, lr 2e-3, weight decay 1e-2 |
| LR schedule | OneCycle |
| Gradient clipping | 1.0 |
| Epochs · batch size · seed | 150 · 16 · 42 |

**Augmentation** (training only, in the `Dataset` class):

| Augmentation | Setting |
|---|---|
| ✂️ temporal crop | keep a random 80–100% of the clip |
| 🪞 horizontal flip | 50% chance; left/right keypoints and slots A/B swapped |
| 🔄 rotation · scale · shift | ±10° · 0.85–1.15 · ±0.15 |
| 🌫️ noise | Gaussian, σ 0.01 |
| 🙈 occlusion | 5% of keypoints dropped |

**Evaluation**
- **10-fold GroupKFold cross-validation** on the training set (`cross_validate`, `cv_groups`).
  UT-Interaction clips are grouped by sequence and our own clips by name, so related clips never
  appear in both the training and the validation split of a fold. Exception: when every clip of
  a class falls in one group (the `random` class), each clip becomes its own group.
- The final model is trained on the whole training set and evaluated on the **separate test
  set** `data_uji` (`evaluate_test`).

### 🎥 Step 5 · Real-time inference (`realtime_lstm.py`)

| # | What happens |
|---|---|
| 1 | `open_camera` opens a webcam (trying several OpenCV backends) or a video file |
| 2 | each frame goes through step 1; detections go into a `deque` holding the last **3.5 s** |
| 3 | every **3 frames**, once **≥ 2.5 s** is buffered, `window_features` applies the exact step 3 preprocessing |
| 4 | the LSTM returns 7 probabilities; the top class is shown if **≥ 0.8**, otherwise "Tidak yakin" |
| 5 | `draw_skeleton` and `draw_panel` draw skeletons and probability bars; `--output` / `--log` save video and predictions |

---

## System Architecture

The **Base Station** (`basestation/`) runs the same pipeline for several cameras at once and
shows the results in a browser.

```mermaid
flowchart TB
    CAM["📷 <b>Camera sources</b><br/>USB · IP camera (RTSP) · video file"]

    subgraph ENG["🧠 basestation/engine.py — Engine"]
        direction LR
        W1["🎥 <b>CameraWorker 1</b><br/>YOLO-Pose + ByteTrack"]
        W2["🎥 <b>CameraWorker 2</b><br/>YOLO-Pose + ByteTrack"]
        WN["🎥 <b>CameraWorker N</b><br/>…"]
        LSTM[("🧠 <b>Shared LSTM</b><br/>one model, locked")]
        WN --> LSTM
        W2 --> LSTM
        W1 --> LSTM
    end

    subgraph SRV["🌐 basestation/app.py — Flask"]
        API["<b>REST API</b> · <b>MJPEG stream</b><br/>downloads · safe shutdown"]
    end

    subgraph UI["🖥️ Browser — HTML · CSS · JS"]
        direction LR
        G["📺 Camera grid"]
        B["📊 Probabilities<br/>+ events 🔔"]
        R["📁 Data Rekaman"]
        ST["⚙️ Pengaturan"]
    end

    subgraph REC["💾 basestation/recorder.py"]
        direction LR
        XL["📗 <b>ExcelRecorder</b><br/>RAW · PERUBAHAN"]
        VD["🎬 <b>DangerVideoRecorder</b><br/>5 s before + 5 s after"]
    end

    DISK[("🗂️ <b>data/kamera_n/sesi_…</b><br/>xlsx · mp4 · info_sesi.json")]

    CAM --> ENG
    ENG <--> API
    API <-- "MJPEG · /api/status (0.5 s) · /api/*" --> UI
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

### 🔁 What one camera worker does with every frame

```mermaid
flowchart LR
    A["📷 <b>Read frame</b><br/>OpenCV"] --> B["🦴 <b>YOLO26-Pose</b><br/>+ ByteTrack"]
    B --> C["🪟 <b>Add to window</b><br/>last 3.5 s"]
    C --> D{"every 3rd frame<br/>and ≥ 2.5 s buffered?"}
    D -- yes --> E["🧠 <b>LSTM</b><br/>7 probabilities"]
    E --> I{"danger class<br/>≥ threshold?"}
    I -- yes --> J["🚨 <b>Event + alert</b><br/>🎬 save clip"]
    D -- no --> F
    I -- no --> F
    J --> F["🖌️ <b>Draw</b><br/>skeletons + panel"]
    F --> G["📺 <b>Stream</b><br/>JPEG, ≤ 15 FPS"]
    F --> H["📗 <b>Excel</b><br/>1 row / second"]
    classDef s fill:#E8F5E9,stroke:#43A047,color:#123D17
    classDef m fill:#F3E5F5,stroke:#8E24AA,color:#3A0F45
    classDef d fill:#FFF8E1,stroke:#F9A825,color:#4A3400
    classDef r fill:#FCE4EC,stroke:#D81B60,color:#4A0B22
    class A,B,C,F,G s
    class E m
    class D,I d
    class H,J r
```

### 🚨 What happens on a danger event

```mermaid
sequenceDiagram
    autonumber
    participant C as 📷 Camera
    participant W as 🎥 CameraWorker
    participant L as 🧠 LSTM
    participant V as 🎬 DangerVideoRecorder
    participant B as 🖥️ Browser
    loop every frame
        C->>W: frame
        W->>V: frame into 5 s ring buffer
    end
    W->>L: 3.5 s window (48 × 172)
    L-->>W: probabilities
    Note over W: example: punching = 0.91 ≥ 0.8
    W->>V: trigger
    V->>V: write 5 s before + keep recording 5 s after
    V->>V: ffmpeg → H.264 mp4
    B->>W: GET /api/status
    W-->>B: new event
    Note over B: 🔔 alert sound + event in list
```

### ✨ Key design points

| | Design point | Why |
|---|---|---|
| 🧵 | **One thread per camera**, each with its own YOLO-Pose model and ByteTrack tracker | people from different cameras never get mixed up |
| 🧠 | **One shared LSTM**, protected by a lock | loaded once, saves memory |
| 🎯 | **Same code as `realtime_lstm.py`** (`window_features` + `train_lstm` preprocessing) | dashboard predictions are identical to the script |
| 📺 | **MJPEG stream** (`multipart/x-mixed-replace`), limited to `stream_fps` (default 15) | live video in a plain `<img>` tag, low CPU |
| 🔄 | Browser **polls `/api/status` every 0.5 s** | probabilities, FPS, people count and new events |
| ⏪ | **Ring buffer** of the last 5 s of video | danger clips include what happened *before* the event |
| 🛡️ | Excel saved **atomically** (temp file → rename) + **CSV backup every second**; Ctrl+C saves everything first | no data lost on a crash |
| 🎞️ | **Video files can act as cameras**, played at real speed and looped | testing without a camera |
| 📴 | **No CDN**; the alert sound is generated with WebAudio | works offline once the YOLO weights are downloaded |

<details>
<summary><b>REST API</b> (<code>basestation/app.py</code>), click to expand</summary>

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | dashboard page |
| `/api/system` | GET | device (CPU/GPU), model and class list |
| `/api/status` | GET | state of every camera + new events |
| `/api/cameras` | POST | add a camera |
| `/api/cameras/<id>` | PATCH / DELETE | change or remove a camera |
| `/api/cameras/<id>/start`, `/stop` | POST | start / stop a camera |
| `/api/all` | POST | start/stop recording on all cameras |
| `/api/scan` | GET | find USB cameras (with thumbnails) |
| `/api/settings` | POST | change settings |
| `/video/<id>` | GET | MJPEG live stream |
| `/snapshot/<id>` | GET | single JPEG frame |
| `/api/data` | GET | list recordings |
| `/data/<path>` | GET | play or download a recording |
| `/api/data/delete` | POST | delete a recording |
| `/api/open_folder` | POST | open the recordings folder in the file manager |

</details>

---

## Libraries

The libraries fall into two groups: those used to **train the model** (offline, run once on
the dataset) and those used for **automatic detection on the website** (the Base Station,
running continuously on live cameras). Some libraries are used in both groups, but for
different jobs.

```mermaid
flowchart TB
    subgraph TR["🧪 TRAINING — offline"]
        direction LR
        t1["🦴 Ultralytics<br/>extract keypoints"]
        t2["📄 pandas<br/>read CSV"]
        t3["🧮 NumPy · SciPy<br/>preprocessing"]
        t4["🔥 PyTorch<br/>train BiLSTM"]
        t5["📏 scikit-learn<br/>GroupKFold · metrics"]
        t6["📈 matplotlib<br/>confusion matrix"]
        t1 --> t2 --> t3 --> t4 --> t5 --> t6
    end
    M[("💾 lstm_interaction.pt")]
    subgraph WEB["🌐 WEBSITE — automatic detection"]
        direction LR
        w1["📷 OpenCV<br/>read cameras"]
        w2["🦴 Ultralytics<br/>pose + tracking"]
        w3["🧮 NumPy · SciPy<br/>same preprocessing"]
        w4["🔥 PyTorch<br/>LSTM inference"]
        w5["🌐 Flask<br/>dashboard · API · stream"]
        w6["📗 openpyxl · 🎬 imageio-ffmpeg<br/>Excel · video clips"]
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

### 📋 Overview

| Library | 🧪 Training | 🌐 Website detection |
|---|:---:|:---:|
| PyTorch | ✅ train | ✅ inference |
| Ultralytics (YOLO26-Pose) | ✅ | ✅ |
| OpenCV | ✅ | ✅ |
| NumPy | ✅ | ✅ |
| SciPy | ✅ | ✅ |
| pandas | ✅ | ➖ |
| scikit-learn | ✅ | ➖ |
| matplotlib | ✅ | ➖ |
| MediaPipe | ⚪ comparison only | – |
| Flask | – | ✅ |
| openpyxl | – | ✅ |
| imageio-ffmpeg | – | ✅ |

✅ used · ➖ must be installed (imported by `train_lstm.py`) but not used during detection ·
⚪ optional · – not used

`realtime_lstm.py` (detection in a desktop window) uses the same libraries as the website
except Flask, openpyxl and imageio-ffmpeg.

### 🧪 1. Libraries for training

Used by `extract_keypoints.py` and `train_lstm.py`. Install: `requirements.txt`.

| Library | File | What it does in training |
|---|---|---|
| **Ultralytics** | `extract_keypoints.py` | runs YOLO26-Pose (`yolo26m-pose.pt`, imgsz 640) + ByteTrack on every dataset video to get the 17 keypoints of each person |
| **OpenCV** | `extract_keypoints.py` | reads the dataset videos frame by frame; draws and writes the visualization videos (`VideoWriter`) |
| **pandas** | `train_lstm.py` | reads the keypoint CSV files into tables |
| **NumPy** | `train_lstm.py` | interpolation, normalization, 30 FPS resampling, velocity and the 172 features, augmentation |
| **SciPy** | `train_lstm.py` | `linear_sum_assignment` (Hungarian algorithm) matches the 2 people to slots A/B across frames |
| **PyTorch** | `train_lstm.py` | defines `LSTMClassifier`; trains it with AdamW, OneCycleLR, CrossEntropyLoss and gradient clipping on CPU, CUDA or MPS; saves the model with `torch.save` |
| **scikit-learn** | `train_lstm.py` | `GroupKFold` for 10-fold cross-validation; `classification_report` and `confusion_matrix` for the reports |
| **matplotlib** | `train_lstm.py` | draws `cv_confusion_matrix.png` and `test_confusion_matrix.png` (`Agg` backend, no window) |
| **MediaPipe** *(optional)* | `pose_detection.py`, `compare_pose.py` | MediaPipe Pose, only used to compare against YOLO-Pose when choosing the pose model |
| **lap**, **torchvision** | (dependencies) | needed by Ultralytics (ByteTrack's assignment solver, image ops) |

Standard library: `argparse` (options), `glob` / `os` (finding files), `csv` (keypoint CSVs and
quality report), `pickle` (cache `preprocessed*.pkl`), `json` (`config.json` of the model),
`re` (parsing file names).

### 🌐 2. Libraries for automatic detection on the website

Used by `basestation/` (which also imports `realtime_lstm.py` and `train_lstm.py`). Install:
`requirements.txt` + `basestation/requirements_basestation.txt`.

| Library | File | What it does on the website |
|---|---|---|
| **OpenCV** | `engine.py`, `recorder.py` | opens USB cameras, RTSP IP cameras and video files (`VideoCapture`); draws skeletons and panels; encodes each frame to JPEG for the live stream and camera thumbnails (`imencode`); writes the danger clips (`VideoWriter`) |
| **Ultralytics** | `engine.py` | one YOLO26-Pose model + ByteTrack tracker **per camera** (`model.track(..., persist=True)`), default `yolo26n-pose.pt` for speed |
| **NumPy** | `engine.py`, `train_lstm.py` | keypoint buffer of the 3.5 s window and its features |
| **SciPy** | `train_lstm.py` | same slot matching as in training, so predictions are identical |
| **PyTorch** | `engine.py` | loads the trained model once (`torch.load`) and runs **inference only** (`torch.no_grad`, softmax), shared by all cameras behind a lock |
| **Flask** | `app.py` | web server: dashboard page, REST API (`/api/...`), MJPEG live stream (`/video/<id>`), playing and downloading recordings |
| **openpyxl** | `recorder.py` | writes the RAW and PERUBAHAN Excel files with formatting (column widths, colored header, danger rows highlighted) |
| **imageio-ffmpeg** | `recorder.py` | provides a bundled `ffmpeg` to convert danger clips to H.264 so they play in the browser |

Standard library: `threading` (one thread per camera, locks, background saving),
`collections.deque` (3.5 s keypoint window, 5 s video ring buffer, event log), `subprocess`
(runs ffmpeg, opens the recordings folder), `signal` (Ctrl+C saves everything before exit),
`webbrowser` (opens the dashboard), `base64` (camera thumbnails), `json` (`config.json`,
`info_sesi.json`), `csv` (backup every second), `pathlib` / `shutil` (recording folders).

Front end (`basestation/static/`): plain **HTML, CSS and JavaScript**, no framework and no CDN.
`fetch()` calls the API and polls `/api/status`, `<img src="/video/<id>">` shows the stream, and
the **WebAudio API** generates the alert sound.

---

## Results

Final model in `results_lstm_v3/` (7 classes), trained on `data_train` (191 clips).

### Test set (`data_uji`, 140 clips, never seen during training)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| hand shake | 0.762 | 0.800 | 0.780 |
| hugging | 1.000 | 0.950 | 0.974 |
| kick | 0.941 | 0.800 | 0.865 |
| pointting | 0.700 | 0.700 | 0.700 |
| punching | 0.667 | 0.800 | 0.727 |
| push | 0.842 | 0.800 | 0.821 |
| random | 0.700 | 0.700 | 0.700 |
| **Accuracy** | | | **0.793** |
| **Macro avg** | 0.802 | 0.793 | 0.795 |

![Test confusion matrix](results_lstm_v3/test_confusion_matrix.png)

### Cross-validation (10-fold on `data_train`)

Overall accuracy **0.780**, macro F1 **0.783**. Per-fold accuracy is 0.782 ± 0.169: the
spread is large because each validation fold holds only about 19 clips.

Full reports, confusion matrices and per-video predictions are in `results_lstm_v3/`
(`test_*` for the test set, `cv_*` for cross-validation).

---

## Installation

Requires Python 3.10–3.12. An NVIDIA GPU is recommended but not required.

```bash
# full clone (~730 MB, includes our dataset)
git clone -b website https://github.com/bima23-aditya/Interaction2people.git
# or only the latest version, faster:
# git clone --depth 1 -b website https://github.com/bima23-aditya/Interaction2people.git
cd Interaction2people

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# PyTorch with GPU support (CUDA 12.8). CPU only: pip install torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# only for the Base Station
pip install -r basestation/requirements_basestation.txt
```

The YOLO-Pose weights (`yolo26n-pose.pt`, `yolo26s-pose.pt`, `yolo26m-pose.pt`) are downloaded
automatically by Ultralytics the first time they are used, so the first run needs internet
access. YOLO26 needs a recent `ultralytics` version: if the weights cannot be found, run
`pip install -U ultralytics`.

`mediapipe` is only needed for the comparison scripts `pose_detection.py` and
`compare_pose.py`.

---

## Usage

### 1. Real-time detection (webcam or video)

```bash
# default webcam (index 0), latest model, fast pose model (good for CPU)
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26n-pose.pt

# same pose model as used for dataset extraction (more accurate, GPU recommended)
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26m-pose.pt --imgsz 640

# from a video file, saving the annotated video and a prediction log
python ./realtime_lstm.py --source "data_interaction/data_uji/Kicking New/Kicking New_01.mp4" --model results_lstm_v3/lstm_interaction.pt --output result.mp4 --log predictions.csv

# list available webcams, then use another one
python ./realtime_lstm.py --list-cameras
python ./realtime_lstm.py --source 1 --model results_lstm_v3/lstm_interaction.pt
```

> **Always pass `--model results_lstm_v3/lstm_interaction.pt`.** The default `--model` is the
> old 6-class model in `hasil_lstm/`, which has no `random` class.

All options:

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | webcam index or video path |
| `--model` | `hasil_lstm/lstm_interaction.pt` | LSTM model (use `results_lstm_v3/...`, see above) |
| `--model-pose` | `yolo26m-pose.pt` | YOLO-Pose model (`n` is fastest on CPU, `m` handles occlusion best) |
| `--imgsz` | `480` | YOLO inference resolution |
| `--conf` | `0.3` | minimum person detection confidence |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--half` | – | FP16 on GPU (faster) |
| `--window` | `3.5` | action window length (seconds) |
| `--min-window` | `2.5` | minimum buffered seconds before the first prediction |
| `--stride` | `3` | classify every N frames |
| `--min-prob` | `0.8` | probability threshold; below it the screen shows "Tidak yakin" |
| `--display-width` | `800` | display width (small dataset videos are enlarged) |
| `--cam-backend` | `auto` | OpenCV camera backend |
| `--cam-width`, `--cam-height` | `640`, `480` | webcam resolution |
| `--list-cameras` | – | list available webcams and exit |
| `--mirror` | – | mirror the webcam image |
| `--output` | – | save the annotated video (mp4) |
| `--log` | – | save the prediction history to CSV |
| `--no-show` | – | no window (e.g. on a server) |

Keys: `q` / `Esc` to quit, `r` to clear the buffer.

### 2. Dataset keypoint extraction

```bash
python ./extract_keypoints.py                    # all videos in data_interaction/ (train + test)
python ./extract_keypoints.py --skip-existing    # only videos not extracted yet
python ./extract_keypoints.py --only hugging     # one class, or one video name
python ./extract_keypoints.py --no-vis           # without visualization videos (faster)
```

Defaults: `--model yolo26m-pose.pt`, `--imgsz 640`, `--conf 0.25`. A GPU is strongly
recommended: extracting the whole dataset on CPU takes a long time.

Output:
- `keypoints/data_train/<class>/<video>_keypoints.csv` and
  `keypoints/data_uji/<class>/<video>_keypoints.csv`: training and test data.
- `keypoints_vis/<split>/<class>/<video>.mp4`: visualization video for each clip.
- `keypoints_vis/laporan_kualitas.csv`: quality summary (BAGUS = good, CEK = check,
  JELEK = bad), sorted worst first, with the frame ranges that have problems.

How to read the visualization videos:
- **A (cyan)** and **B (magenta)** are the two people used for training. Gray skeletons are
  ignored.
- Keypoint color shows confidence: green ≥ 0.5, yellow 0.3–0.5, red < 0.3.
- The timeline below the video has one column per frame: green = good, yellow = weak
  keypoints, purple = position jump, red = person missing.

To exclude a clip, delete or move its CSV out of `keypoints/`.

### 3. Training

```bash
python ./train_lstm.py --out-dir results_lstm_v4      # CV on train set + final model + test set evaluation
python ./train_lstm.py --out-dir results_lstm_v4 --no-cv        # skip cross-validation
python ./train_lstm.py --out-dir results_lstm_v3 --test-only    # only evaluate a saved model on the test set
python ./train_lstm.py --out-dir results_lstm_v4 --device cpu   # force CPU
```

> **Always pass `--out-dir`.** Its default is `hasil_lstm`, so training without it overwrites
> the old model there. Use a new folder name to keep `results_lstm_v3/` intact.

| Option | Default | Description |
|---|---|---|
| `--data` | `keypoints/data_train` | training CSVs (one subfolder per class) |
| `--test` | `keypoints/data_uji` | test CSVs for the final evaluation |
| `--no-test` | – | skip the test set evaluation |
| `--test-only` | – | only evaluate the saved model in `--out-dir` |
| `--out-dir` | `hasil_lstm` | output folder for the model and reports |
| `--seq-len` | `48` | frames per sequence (resampled) |
| `--hidden`, `--layers`, `--dropout` | `128`, `2`, `0.4` | LSTM size |
| `--epochs`, `--batch-size` | `150`, `16` | |
| `--lr`, `--weight-decay` | `2e-3`, `1e-2` | |
| `--folds` | `10` | number of cross-validation folds |
| `--seed` | `42` | |
| `--device` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `--no-cv` | – | skip cross-validation |
| `--predict` | – | predict one keypoint CSV with the saved model |

Output in the `--out-dir` folder:
- `lstm_interaction.pt` (model) and `config.json` (the options used);
- `cv_report.txt`, `cv_confusion_matrix.png`, `cv_predictions.csv` (cross-validation on the
  training set);
- `test_report.txt`, `test_confusion_matrix.png`, `test_predictions.csv` (test set).

### 4. Predicting a single clip from its CSV

```bash
python ./train_lstm.py --out-dir results_lstm_v3 --predict "keypoints/data_uji/kick/Kicking New_01_keypoints.csv"
```

### 5. Base Station (web dashboard)

Install the extra packages (Flask, openpyxl, imageio-ffmpeg) once, then start the server from
the repository root:

```bash
pip install -r basestation/requirements_basestation.txt
python basestation/app.py
```

Or use the launcher, which activates the venv (inside the repo or in its parent folder),
installs the extra packages if missing, and starts the server:
- **Windows:** double-click `BaseStation_Interaction2people/JALANKAN_BASESTATION.bat`
- **Linux / macOS:** `bash BaseStation_Interaction2people/jalankan_basestation.sh`

The browser opens automatically at **http://localhost:5000**. To stop safely, press
`Ctrl + C` in the terminal: all Excel files and videos are saved before the program exits.

| Option | Default | Description |
|---|---|---|
| `--port` | `5000` | web server port |
| `--host` | `127.0.0.1` | use `0.0.0.0` to open the dashboard from another laptop/phone on the same network (`http://<computer-IP>:5000`) |
| `--data` | `data` | folder for recordings |
| `--config` | `basestation/config.json` | camera list and settings |
| `--no-browser` | – | do not open the browser automatically |

> **Security:** the dashboard has no login. With `--host 0.0.0.0`, anyone on the same network
> can watch the cameras, change settings and download or delete recordings. Only use it on a
> trusted network.

How to use:
1. **Tambah Kamera** (add camera) → **Cari Kamera Otomatis** (find cameras automatically),
   then click a camera. A source can also be typed manually: `0`, `1`, `2`, … for USB cameras,
   an `rtsp://…` URL for IP cameras/CCTV, or a video file path for testing.
2. Each camera shows the skeletons, the detected interaction and the probability of all 7
   classes.
3. Each camera has two switches:
   - **Simpan Excel** (save Excel): writes a `RAW` file (one row per second with the
     probability of every class) and a `PERUBAHAN` file (one row each time the top class
     changes, with its duration, plus a duration summary).
   - **Video Bahaya** (danger video): saves a clip when a dangerous class reaches the threshold
     (default 80%), including 5 s before and 5 s after the event (at most 120 s per clip).
     Videos are converted to H.264 so they play in the browser.

   With both switches off, the camera only does live detection and saves nothing.
4. **Rekam Semua / Stop Rekam Semua** turn recording on/off for all cameras.
5. The **Data Rekaman** tab lists recordings to download or play.
6. The **Pengaturan** (settings) tab sets the YOLO-Pose model, confidence threshold, which
   classes count as dangerous, clip lengths, alert sound and autostart.

Default settings (`basestation/config.json`): LSTM `results_lstm_v3/lstm_interaction.pt`,
YOLO-Pose `yolo26n-pose.pt` at imgsz 480, threshold 0.8. By default **every class except
`random` counts as dangerous**, including hand shake and hugging; untick the classes you do not
want alerts for in the Pengaturan tab.

The camera list and settings are stored in `basestation/config.json`, so cameras do not have to
be added again after a restart.

Recordings are saved per camera and per session:

```
data/
└── kamera_0/
    └── sesi_20261220_222500/
        ├── RAW_kamera_0_20261220_222500.xlsx
        ├── PERUBAHAN_kamera_0_20261220_222500.xlsx
        ├── video_bahaya/20261220_222531_punching.mp4
        ├── info_sesi.json          (model, threshold and settings used)
        └── _cadangan_csv/          (CSV backup written every second)
```

The `data/` folder is in `.gitignore`, so recordings are never pushed to GitHub.

Performance guide: without a GPU, 1–2 cameras with `yolo26n` at imgsz 320–416; with an NVIDIA
GPU, 4+ cameras, optionally `yolo26s`/`yolo26m` with FP16. If FPS drops below about 8, lower
imgsz or the number of cameras.

More details (in Indonesian) are in
[`basestation/README_BASESTATION.md`](basestation/README_BASESTATION.md).

---

## Repository Structure

| File | Purpose |
|---|---|
| `realtime_lstm.py` | real-time interaction detection (YOLO-Pose + LSTM) |
| `extract_keypoints.py` | dataset keypoint extraction with visualization and quality report |
| `train_lstm.py` | preprocessing, training and evaluation of the LSTM |
| `yolo_pose_detection.py` | YOLO pose detection on a single video (occlusion-handling experiments) |
| `pose_detection.py` | pose detection with MediaPipe (for comparison) |
| `compare_pose.py` | compares MediaPipe and YOLO-Pose results side by side |
| `basestation/app.py` | Base Station web server (Flask): API, MJPEG video stream, downloads |
| `basestation/engine.py` | one thread per camera: YOLO-Pose → LSTM, danger trigger |
| `basestation/recorder.py` | Excel (RAW/PERUBAHAN) writer and event video recorder |
| `basestation/static/` | dashboard UI (plain HTML/CSS/JS, works offline) |
| `basestation/config.json` | saved camera list and Base Station settings |
| `BaseStation_Interaction2people/` | launcher scripts (`.bat` for Windows, `.sh` for Linux/macOS) |
| `results_lstm_v3/` | latest model (7 classes) with test and cross-validation reports |
| `hasil_lstm/`, `hasil_lstm_v2/` | older 6-class models (without `random`), see below |
| `data_interaction/` | our own dataset (UT-Interaction must be added from Kaggle) |
| `keypoints_vis/laporan_kualitas.csv` | keypoint quality report for every clip |
| `requirements.txt` | Python dependencies |

---

## Model History

| Folder | Classes | Evaluation | Accuracy |
|---|---|---|---|
| `hasil_lstm/` | 6 (no `random`) | 10-fold CV | 0.916 ± 0.053 |
| `hasil_lstm_v2/` | 6 (no `random`) | 10-fold CV | 0.781 (per fold 0.762 ± 0.269) |
| `results_lstm_v3/` | 7 | 10-fold CV / separate test set | 0.780 / **0.793** |

The accuracies are not directly comparable: the models were evaluated on different data and
class sets, and only v3 was tested on a separate test set. **Use `results_lstm_v3/`.**

---

## Limitations

- **Hugging** is the hardest class for pose detection: when two people hug, their bodies
  merge and YOLO-Pose often detects only one person. The LSTM still classifies it well on the
  test set (F1 0.974).
- **Pointing and random** are most often confused with each other (in the test set, 6 random
  clips were predicted as pointing and 4 pointing clips as random). Both usually involve one
  person who barely moves.
- **Punching** is sometimes confused with hand shake and push, which also involve an arm
  reaching toward the other person.
- Non-interaction behavior is only covered by the `random` class. Activities that look like
  none of the 7 classes can still be assigned to one of them if its probability is ≥ 80%.
- The model only looks at **the 2 largest people** in the frame. In crowded scenes,
  interactions between other people are ignored.
- The test set (140 clips) was recorded by the same team and in similar settings as our
  training clips, so accuracy on very different cameras, angles or lighting may be lower.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Webcam not found / black image | `python realtime_lstm.py --list-cameras`, then try another `--source` or `--cam-backend` |
| Prediction always "Tidak yakin" | make sure `--model results_lstm_v3/lstm_interaction.pt` is used; both people must be fully visible; try `--min-prob 0.6` |
| Very low FPS on CPU | use `--model-pose yolo26n-pose.pt --imgsz 320` |
| YOLO weights fail to download | check the internet connection, or `pip install -U ultralytics` |
| Base Station port already in use | `python basestation/app.py --port 5001` |
| Danger videos do not play in the browser | check that `imageio-ffmpeg` is installed (`pip install -r basestation/requirements_basestation.txt`) |

---

## Citation and Acknowledgements

- **UT-Interaction dataset:** M. S. Ryoo and J. K. Aggarwal, *UT-Interaction Dataset, ICPR
  contest on Semantic Description of Human Activities (SDHA)*, 2010. Used here via the Kaggle
  copy linked above; please follow the original dataset's terms of use.
- **YOLO26-Pose and ByteTrack:** [Ultralytics](https://github.com/ultralytics/ultralytics).
- **MediaPipe Pose** (comparison only): [Google MediaPipe](https://github.com/google-ai-edge/mediapipe).

If you use this project, please cite it as:

```
<!-- TODO: authors, title, institution, year -->
```

Authors: <!-- TODO: names, NIM/affiliation, contact -->

---

## License

<!-- TODO: choose a license and add a LICENSE file.
Note: Ultralytics (YOLO) is licensed under AGPL-3.0, which affects how this project
can be distributed. The videos in data_interaction/ may need a separate license. -->
No license has been chosen yet. Until one is added, all rights are reserved by the authors.
