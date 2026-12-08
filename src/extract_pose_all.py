import os
import sys
import csv
import numpy as np
import pandas as pd
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")
from cpr_data import video_file

PROJECT = Path("/projectnb/cs541/students") / os.environ["USER"] / "cpr_challenge"
DATA_FILE = PROJECT / "data_split.csv"
MODEL_FILE = PROJECT / "models/pose/yolo11n-pose.pt"
OUTPUT_DIR = PROJECT / "results/pose_all"

NUM_FRAMES = 32
IMG_SIZE = 640
BATCH_SIZE = 8

def atomic_save(array, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise IOError(f"Invalid video: {video_path}")

    indices = np.linspace(0, total - 1, NUM_FRAMES).astype(int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        success, frame = cap.read()

        if not success:
            if frames:
                frames.append(frames[-1].copy())
                continue
            cap.release()
            raise IOError(f"Could not read frame {idx}: {video_path}")

        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    return frames

def predict_video(model, frames):
    # 32 frames x 17 keypoints x (x, y, confidence)
    features = np.zeros((NUM_FRAMES, 17, 3), dtype=np.float32)

    for start in range(0, NUM_FRAMES, BATCH_SIZE):
        batch = frames[start:start + BATCH_SIZE]

        results = model.predict(
            batch,
            imgsz=IMG_SIZE,
            conf=0.25,
            device=0,
            verbose=False
        )

        for j, result in enumerate(results):
            frame_idx = start + j

            if result.boxes is None or len(result.boxes) == 0:
                continue

            # Select the person with the highest detection confidence
            person_idx = int(torch.argmax(result.boxes.conf).item())

            xy = result.keypoints.xy[person_idx].cpu().numpy()
            scores = result.keypoints.conf[person_idx].cpu().numpy()

            if len(xy) < 17 or scores is None:
                continue

            h, w = result.orig_shape

            # Normalize coordinates to [0, 1]
            features[frame_idx, :, 0] = xy[:17, 0] / w
            features[frame_idx, :, 1] = xy[:17, 1] / h
            features[frame_idx, :, 2] = scores[:17]

    return features

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    n = len(df)

    features_path = OUTPUT_DIR / "pose_features.npy"
    done_path = OUTPUT_DIR / "pose_done.npy"

    if features_path.exists() and done_path.exists():
        features = np.load(features_path)
        done = np.load(done_path)

        if features.shape != (n, NUM_FRAMES, 17, 3) or done.shape != (n,):
            raise ValueError("Existing checkpoint has incompatible dimensions.")
    else:
        features = np.zeros((n, NUM_FRAMES, 17, 3), dtype=np.float32)
        done = np.zeros(n, dtype=bool)

    print("Videos:", n)
    print("Already processed:", int(done.sum()))
    print("Loading YOLO11n-Pose...", flush=True)

    model = YOLO(str(MODEL_FILE))

    for i, row in enumerate(tqdm(df.itertuples(index=False), total=n)):
        if done[i]:
            continue

        video_id = row.video_id
        path = video_file(video_id, "train")

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        frames = extract_frames(path)
        features[i] = predict_video(model, frames)
        done[i] = True

        # Save progress after every video
        atomic_save(features, features_path)
        atomic_save(done, done_path)

        if (i + 1) % 25 == 0:
            print(
                f"Processed {int(done.sum())}/{n} videos",
                flush=True
            )

    metadata = df.copy()
    metadata["pose_detection_rate"] = [
        float(np.mean(features[i, :, :, 2].max(axis=1) > 0))
        for i in range(n)
    ]
    metadata.to_csv(OUTPUT_DIR / "pose_metadata.csv", index=False)

    print("\nPOSE EXTRACTION COMPLETE")
    print("Videos:", int(done.sum()))
    print("Feature shape:", features.shape)
    print("Mean detection rate:", metadata["pose_detection_rate"].mean())
    print("Saved in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
