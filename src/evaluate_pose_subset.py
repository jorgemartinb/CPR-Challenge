import os
import csv
import pickle
import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

DATA_ROOT = Path(
    "/projectnb/cs541/materials/cpr_challenge/flow_pose_subset"
)
KEYPOINTS_FILE = DATA_ROOT / "keypoints.pkl"
MODEL_FILE = Path("models/pose/yolo11n-pose.pt")
OUTPUT_DIR = Path("results/pose")

N_FRAMES = 32
IMG_SIZE = 640
CONFIDENCE = 0.25

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(8)

    print("Loading reference keypoints...")
    with open(KEYPOINTS_FILE, "rb") as f:
        annotations = pickle.load(f)

    print("Loading YOLO11n-Pose...")
    model = YOLO(str(MODEL_FILE))

    video_results = []

    total_detected = 0
    total_frames = 0
    total_keypoints = 0
    total_error = 0.0
    total_pck05 = 0
    total_pck10 = 0

    for video in tqdm(annotations, desc="Processing videos"):
        frame_dir = DATA_ROOT / video["frame_dir"]

        frames = sorted(
            frame_dir.glob("*.jpg"),
            key=lambda p: int(p.stem)
        )

        total_reference_frames = video["total_frames"]
        n = min(len(frames), total_reference_frames)

        if n == 0:
            continue

        indices = np.unique(
            np.linspace(0, n - 1, min(N_FRAMES, n), dtype=int)
        )

        reference = video["keypoint"][0, :, :17, :] / 4.0
        reference_scores = video["keypoint_score"][0, :, :17]

        video_errors = []
        video_pck05 = []
        video_pck10 = []
        detected_frames = 0
        evaluated_frames = 0

        for idx in indices:
            image_path = frames[idx]
            image = cv2.imread(str(image_path))

            if image is None:
                continue

            gt = reference[idx]
            gt_scores = reference_scores[idx]

            valid = (
                (gt_scores > 0) &
                np.isfinite(gt).all(axis=1)
            )

            if valid.sum() == 0:
                continue

            results = model.predict(
                image,
                imgsz=IMG_SIZE,
                conf=CONFIDENCE,
                device=0,
                verbose=False
            )

            evaluated_frames += 1

            if len(results[0].boxes) == 0:
                continue

            boxes_conf = results[0].boxes.conf.cpu().numpy()
            person_idx = int(np.argmax(boxes_conf))

            pred = (
                results[0].keypoints.xy[person_idx]
                .cpu().numpy()
            )

            pred_conf = (
                results[0].keypoints.conf[person_idx]
                .cpu().numpy()
            )

            detected_frames += 1

            distances = np.linalg.norm(
                pred[valid] - gt[valid], axis=1
            )

            # Normalize by the diagonal of the reference person bbox.
            visible_gt = gt[valid]
            bbox_size = np.linalg.norm(
                visible_gt.max(axis=0) -
                visible_gt.min(axis=0)
            )
            bbox_size = max(float(bbox_size), 1.0)

            normalized_distances = distances / bbox_size

            video_errors.extend(distances.tolist())
            video_pck05.extend(
                (normalized_distances <= 0.05).tolist()
            )
            video_pck10.extend(
                (normalized_distances <= 0.10).tolist()
            )

        if not video_errors:
            continue

        errors = np.array(video_errors)
        pck05 = np.array(video_pck05)
        pck10 = np.array(video_pck10)

        total_error += errors.sum()
        total_keypoints += len(errors)
        total_pck05 += int(pck05.sum())
        total_pck10 += int(pck10.sum())
        total_detected += detected_frames
        total_frames += evaluated_frames

        video_results.append({
            "video": video["frame_dir"],
            "sampled_frames": len(indices),
            "evaluated_frames": evaluated_frames,
            "detected_frames": detected_frames,
            "detection_rate": (
                detected_frames / evaluated_frames
                if evaluated_frames else 0
            ),
            "mean_keypoint_error_px": errors.mean(),
            "PCK_0.05": pck05.mean(),
            "PCK_0.10": pck10.mean(),
            "keypoints_evaluated": len(errors)
        })

    if not video_results:
        raise RuntimeError("No valid pose comparisons were produced.")

    with open(OUTPUT_DIR / "per_video.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=video_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(video_results)

    summary = {
        "videos_evaluated": len(video_results),
        "frames_evaluated": total_frames,
        "frames_with_detection": total_detected,
        "detection_rate": total_detected / total_frames,
        "keypoints_evaluated": total_keypoints,
        "mean_keypoint_error_px": total_error / total_keypoints,
        "PCK_0.05": total_pck05 / total_keypoints,
        "PCK_0.10": total_pck10 / total_keypoints
    }

    with open(OUTPUT_DIR / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    print("\nPOSE EVALUATION RESULTS")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nSaved results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
