"""
Bandingkan hasil MediaPipe (pose_detection.py) dan YOLO-Pose (yolo_pose_detection.py).

Jalankan kedua skrip deteksi terlebih dahulu, lalu:
    python compare_pose.py

Output: tabel metrik di terminal + video berdampingan (comparison.mp4).
Catatan: tanpa label ground truth, metrik ini mengukur kelengkapan deteksi dan kestabilan,
bukan ketepatan posisi keypoint secara absolut.
"""
import argparse

import cv2
import numpy as np
import pandas as pd

# 12 keypoint badan yang ada di kedua model: bahu, siku, pergelangan, pinggul, lutut, pergelangan kaki
COMMON = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
TORSO = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]


def metrics(csv_path, frame_width, n_frames):
    d = pd.read_csv(csv_path)
    d = d[d.landmark_name.isin(COMMON)]

    # pusat badan tiap orang per frame
    centers = d[d.landmark_name.isin(TORSO)].groupby(["frame", "person"])[["x_px", "y_px"]].mean()
    per_frame = centers.groupby("frame").size()

    # kerangka dobel: dua pose dengan pusat badan < 5% lebar frame
    duplicates = 0
    for _, g in centers.groupby("frame"):
        v = g.values
        if len(v) >= 2 and any(np.hypot(*(v[i] - v[j])) < 0.05 * frame_width
                               for i in range(len(v)) for j in range(i + 1, len(v))):
            duplicates += 1

    # jitter: median |percepatan| keypoint (px/frame²) pada frame berurutan, keypoint terlihat
    v = d[d.visibility > 0.5].sort_values(["person", "landmark_name", "frame"])
    g = v.groupby(["person", "landmark_name"])
    step = g.frame.diff()
    consecutive = (step == 1) & (step.groupby([v.person, v.landmark_name]).shift(1) == 1)
    ax = g.x_px.diff().groupby([v.person, v.landmark_name]).diff()
    ay = g.y_px.diff().groupby([v.person, v.landmark_name]).diff()
    jitter = np.hypot(ax, ay)[consecutive].median()

    return {
        "frame dengan >=1 orang": f"{(per_frame >= 1).sum()}/{n_frames}",
        "frame dengan >=2 orang": f"{(per_frame >= 2).sum()}/{n_frames}",
        "frame kerangka dobel": duplicates,
        "jumlah ID unik": d.person.nunique(),
        "keypoint terlihat (vis>0.5)": f"{(d.visibility > 0.5).mean() * 100:.1f}%",
        "jitter (px)": round(float(jitter), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="video_sample.mp4")
    parser.add_argument("--mp-csv", default="keypoints.csv")
    parser.add_argument("--yolo-csv", default="keypoints_yolo.csv")
    parser.add_argument("--mp-video", default="output_pose.mp4")
    parser.add_argument("--yolo-video", default="output_yolo_pose.mp4")
    parser.add_argument("--output", default="comparison.mp4")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    width, n_frames, fps = int(cap.get(3)), int(cap.get(7)), cap.get(5)
    cap.release()

    table = pd.DataFrame({"MediaPipe": metrics(args.mp_csv, width, n_frames),
                          "YOLO-Pose": metrics(args.yolo_csv, width, n_frames)})
    print(table.to_string())

    # video berdampingan
    a, b = cv2.VideoCapture(args.mp_video), cv2.VideoCapture(args.yolo_video)
    writer = None
    while True:
        ok1, f1 = a.read()
        ok2, f2 = b.read()
        if not (ok1 and ok2):
            break
        for f, label in ((f1, "MediaPipe"), (f2, "YOLO-Pose")):
            cv2.putText(f, label, (10, f.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(f, label, (10, f.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        frame = np.hstack([f1, f2])
        if writer is None:
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    if writer is not None:
        writer.release()
    print(f"\nVideo perbandingan: {args.output}")


if __name__ == "__main__":
    main()
