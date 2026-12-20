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

---

## Dataset

Training and testing use a combination of two data sources:

1. **UT-Interaction**, obtained from Kaggle
   ([duynm619/utinteraction](https://www.kaggle.com/datasets/duynm619/utinteraction/data)):
   120 video clips (20 sequences × 6 classes), 30 FPS, low resolution (about 400×270 px).
2. **Our own dataset**: 35 additional clips (720p/1080p, 24–30 FPS).

| Class | UT-Interaction | Our dataset | Total |
|---|---|---|---|
| hand shake | 20 | 2 | 22 |
| hugging | 20 | 3 | 23 |
| kick | 20 | 5 | 25 |
| pointting | 20 | 13 | 33 |
| punching | 20 | 8 | 28 |
| push | 20 | 4 | 24 |
| **Total** | **120** | **35** | **155** |

The videos are **not included in this repository** because of their size. Place them in
`data_interaction/`, with one subfolder per class:

```
data_interaction/
├── hand shake/   14_13_1.avi, Handshake AI_1.mp4, ...
├── hugging/
├── kick/
├── pointting/
├── punching/
└── push/
```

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
- Evaluation: **10-fold GroupKFold cross-validation**. Clips from the same sequence or source
  never appear in both the training and the test split, so the accuracy reflects performance
  on new people and locations.

### 5. Real-time testing
`realtime_lstm.py` reads from a webcam or a video file. YOLO-Pose keypoints are kept in a
**3.5-second sliding window**, preprocessed exactly as in training, and classified by the
LSTM every 3 frames. The most likely class is shown if its probability is **≥ 80%**;
otherwise the screen shows "Tidak yakin" (not sure).

---

## Results

10-fold cross-validation on 155 clips (`hasil_lstm_v2/`):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| hand shake | 0.714 | 0.909 | 0.800 |
| hugging | 0.909 | 0.870 | 0.889 |
| kick | 0.629 | 0.880 | 0.733 |
| pointting | 0.864 | 0.576 | 0.691 |
| punching | 0.750 | 0.643 | 0.692 |
| push | 0.917 | 0.917 | 0.917 |
| **Accuracy** | | | **0.781** |

The full confusion matrix is in `hasil_lstm_v2/confusion_matrix.png`, and the per-video
predictions are in `hasil_lstm_v2/cv_predictions.csv`.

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
python ./realtime_lstm.py --model hasil_lstm_v2/lstm_interaction.pt

# same pose model as used for dataset extraction (more accurate, GPU recommended)
python ./realtime_lstm.py --model hasil_lstm_v2/lstm_interaction.pt --model-pose yolo26m-pose.pt --imgsz 640

# from a video file, saving the annotated video and a prediction log
python ./realtime_lstm.py --source "data_interaction/kick/13_3_2.avi" --model hasil_lstm_v2/lstm_interaction.pt --output result.mp4 --log predictions.csv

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
python ./extract_keypoints.py                    # all videos in data_interaction/
python ./extract_keypoints.py --skip-existing    # only videos not extracted yet
python ./extract_keypoints.py --only hugging     # one class, or one video name
```

Output:
- `keypoints/<class>/<video>_keypoints.csv`: training data.
- `keypoints_vis/<class>/<video>.mp4`: visualization video for each clip.
- `keypoints_vis/laporan_kualitas.csv`: quality summary (BAGUS = good, CEK = check,
  JELEK = bad), sorted worst first, with the frame ranges that have problems.

How to read the visualization videos:
- **A (cyan)** and **B (magenta)** are the two people used for training. Gray skeletons are
  ignored.
- Keypoint color shows confidence: green ≥ 0.5, yellow 0.3–0.5, red < 0.3.
- The timeline below the video has one column per frame: green = good, yellow = weak
  keypoints, purple = position jump, red = person missing.

To exclude a clip from training, delete or move its CSV out of `keypoints/`.

### 3. Training

```bash
python ./train_lstm.py                              # 10-fold cross-validation + final model
python ./train_lstm.py --out-dir hasil_lstm_v3      # save to a new folder (keeps the old model)
python ./train_lstm.py --no-cv                      # train the final model only
python ./train_lstm.py --device cpu                 # force CPU
```

Output in the `--out-dir` folder: `lstm_interaction.pt` (model), `cv_report.txt`,
`confusion_matrix.png`, `cv_predictions.csv` and `config.json`.

### 4. Predicting a single clip from its CSV

```bash
python ./train_lstm.py --out-dir hasil_lstm_v2 --predict "keypoints/kick/13_3_2_keypoints.csv"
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
| `hasil_lstm/`, `hasil_lstm_v2/` | trained models and reports |
| `requirements.txt` | Python dependencies |

---

## Limitations

- **Hugging** is the hardest class for pose detection. When two people hug, their bodies
  merge and YOLO-Pose often detects only one person.
- The LSTM has no "no action" class, so even people standing still can be assigned to one of
  the classes if its probability is ≥ 80%.
