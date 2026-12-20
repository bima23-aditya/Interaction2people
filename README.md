# Interaction2people

Real-time recognition of **two-person interactions** from video or a webcam.
Each person's body pose is detected with **YOLO-Pose**, the keypoints are assembled into
motion sequences, and the sequences are classified with an **LSTM**.

Recognized interaction classes:

| Code | Class | Description |
|---|---|---|
| 0 | `hand shake` | shaking hands |
| 1 | `hugging` | hugging |
| 2 | `kick` | kicking |
| 3 | `pointting` | pointing |
| 4 | `punching` | punching |
| 5 | `push` | pushing |
| 6 | `random` | no interaction (people walking, standing, etc.) |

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

| Class | Train (`data_train`) | Test (`data_uji`) |
|---|---|---|
| hand shake | 24 | 20 |
| hugging | 25 | 20 |
| kick | 28 | 20 |
| pointting | 32 | 20 |
| punching | 34 | 20 |
| push | 29 | 20 |
| random | 19 | 20 |
| **Total** | **191** | **140** |

The training set contains all 120 UT-Interaction clips plus 71 of our own clips. The test set
consists only of our own clips (140).

**Our own dataset is included in this repository** under `data_interaction/`.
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
  name.

---

## Pipeline

```
Video ──► YOLO-Pose ──► 17 keypoints ──► Preprocessing ──► LSTM ──► Interaction class
          (per frame)   per person (CSV)  2 main people,
                                          normalization, 30 FPS
```

### 1. Pose detection with YOLO-Pose
Every frame is processed by **YOLO26-Pose** (Ultralytics). For each person it returns a
bounding box and **17 COCO keypoints** (nose, eyes, ears, shoulders, elbows, wrists, hips,
knees, ankles), each with a confidence score. People are tracked across frames with
**ByteTrack** so that their identities stay consistent.

### 2. Keypoint extraction and quality check
`extract_keypoints.py` runs step 1 on the whole dataset and saves each video's keypoints to a
CSV file. It also creates a **visualization video** and a **quality report** for every clip,
so that clips with broken keypoints can be reviewed before training. The report flags:
- missing people (not detected), e.g. when one body hides the other;
- keypoints with low confidence;
- position jumps (likely an identity swap between people).

### 3. Preprocessing
- The **2 main people** are selected in each frame (small people in the background are
  ignored) and assigned to fixed slots: A (left) and B (right).
- Frames where a person is missing are filled with **linear interpolation**.
- Coordinates are **normalized** (centered on the hips, scaled by body height), so they do not
  depend on video resolution or camera position.
- Videos that are not 30 FPS are **resampled to 30 FPS** so that velocity features are
  comparable.

Features per frame (172 values): position, velocity and confidence of the 17 keypoints for
both people, plus a flag for whether each person is present.

### 4. LSTM training
- Model: a 2-layer **bidirectional LSTM** (hidden size 128) with *attention pooling*. Each
  clip is resampled to a sequence of 48 frames.
- Augmentation: random temporal cropping, horizontal flipping, rotation/scale/translation,
  noise, and simulated occlusion.
- Evaluation, in two parts:
  - **10-fold GroupKFold cross-validation** on the training set. Clips from the same sequence
    or source never appear in both the training and the validation split of a fold.
  - The final model, trained on the whole training set, is evaluated on the **separate test
    set** (`data_uji`).

### 5. Real-time testing
`realtime_lstm.py` reads from a webcam or a video file. YOLO-Pose keypoints are kept in a
**3.5-second sliding window**, preprocessed exactly as in training, and classified by the
LSTM every 3 frames. The most likely class is shown if its probability is **≥ 80%**;
otherwise the screen shows "Tidak yakin" (not sure).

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

### Cross-validation (10-fold on `data_train`)

Overall accuracy **0.780** (per fold 0.782 ± 0.169).

Full reports, confusion matrices and per-video predictions are in `results_lstm_v3/`
(`test_*` for the test set, `cv_*` for cross-validation).

---

## Installation

Requires Python 3.10–3.12. An NVIDIA GPU is recommended but not required.

```bash
git clone https://github.com/bima23-aditya/Interaction2people.git
cd Interaction2people

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# PyTorch with GPU support (CUDA 12.8). CPU only: pip install torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The YOLO-Pose weights (`yolo26n-pose.pt`, `yolo26s-pose.pt`, `yolo26m-pose.pt`) are downloaded
automatically by Ultralytics the first time they are used.

---

## Usage

### 1. Real-time detection (webcam or video)

```bash
# default webcam (index 0), using the latest trained model
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt

# same pose model as used for dataset extraction (more accurate, GPU recommended)
python ./realtime_lstm.py --model results_lstm_v3/lstm_interaction.pt --model-pose yolo26m-pose.pt --imgsz 640

# from a video file, saving the annotated video and a prediction log
python ./realtime_lstm.py --source "data_interaction/data_uji/Kicking New/Kicking New_01.mp4" --model results_lstm_v3/lstm_interaction.pt --output result.mp4 --log predictions.csv

# list available webcams, then use another one
python ./realtime_lstm.py --list-cameras
python ./realtime_lstm.py --source 1
```

Main options:

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | webcam index or video path |
| `--model` | `hasil_lstm/lstm_interaction.pt` | LSTM model |
| `--model-pose` | `yolo26n-pose.pt` | YOLO-Pose model (`n` is fastest, `m` handles occlusion best) |
| `--imgsz` | `480` | YOLO inference resolution |
| `--min-prob` | `0.8` | probability threshold; below it the screen shows "Tidak yakin" |
| `--window` | `3.5` | action window length (seconds) |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--half` | – | FP16 on GPU (faster) |
| `--mirror` | – | mirror the webcam image |

Keys: `q` / `Esc` to quit, `r` to clear the buffer.

### 2. Dataset keypoint extraction

```bash
python ./extract_keypoints.py                    # all videos in data_interaction/ (train + test)
python ./extract_keypoints.py --skip-existing    # only videos not extracted yet
python ./extract_keypoints.py --only hugging     # one class, or one video name
```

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
python ./train_lstm.py --out-dir results_lstm_v3      # CV on train set + final model + test set evaluation
python ./train_lstm.py --out-dir results_lstm_v3 --no-cv        # skip cross-validation
python ./train_lstm.py --out-dir results_lstm_v3 --test-only    # only evaluate a saved model on the test set
python ./train_lstm.py --device cpu                 # force CPU
```

By default the training set is read from `keypoints/data_train` (`--data`) and the test set
from `keypoints/data_uji` (`--test`).

Output in the `--out-dir` folder:
- `lstm_interaction.pt` (model) and `config.json`;
- `cv_report.txt`, `cv_confusion_matrix.png`, `cv_predictions.csv` (cross-validation on the
  training set);
- `test_report.txt`, `test_confusion_matrix.png`, `test_predictions.csv` (test set).

### 4. Predicting a single clip from its CSV

```bash
python ./train_lstm.py --out-dir results_lstm_v3 --predict "keypoints/data_uji/kick/Kicking New_01_keypoints.csv"
```

---

## Repository Structure

| File | Purpose |
|---|---|
| `realtime_lstm.py` | real-time interaction detection (YOLO-Pose + LSTM) |
| `extract_keypoints.py` | dataset keypoint extraction with visualization and quality report |
| `train_lstm.py` | preprocessing, training and evaluation of the LSTM |
| `yolo_pose_detection.py` | YOLO pose detection on a single video (occlusion-handling experiments) |
| `pose_detection.py` | pose detection with MediaPipe (for comparison) |
| `compare_pose.py` | compares MediaPipe and YOLO-Pose results |
| `results_lstm_v3/` | latest model (7 classes) with test and cross-validation reports |
| `hasil_lstm/`, `hasil_lstm_v2/` | older 6-class models (without `random`) |
| `data_interaction/` | our own dataset (UT-Interaction must be added from Kaggle) |
| `keypoints_vis/laporan_kualitas.csv` | keypoint quality report for every clip |
| `requirements.txt` | Python dependencies |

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
