import os
import sys
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parent.parent / "external/SEA-RAFT"
PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "core"))

from config.parser import parse_args
from raft import RAFT

VIDEO_ROOT = Path("/projectnb/cs541/materials/cpr_challenge/videos")

MODEL_URL = "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"

NUM_FRAMES = 32
FLOW_SIZE = 56


def extract_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))

    frames = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) < NUM_FRAMES:
        return None

    indices = np.linspace(
        0, len(frames) - 1, NUM_FRAMES
    ).astype(int)

    return [frames[i] for i in indices]


@torch.no_grad()
def calculate_flow(model, args, frame1, frame2, device):

    img1 = torch.from_numpy(frame1).permute(2, 0, 1)
    img2 = torch.from_numpy(frame2).permute(2, 0, 1)

    img1 = img1.float()[None].to(device)
    img2 = img2.float()[None].to(device)

    h, w = frame1.shape[:2]

    scale = 2 ** args.scale

    img1 = F.interpolate(
        img1, scale_factor=scale,
        mode="bilinear", align_corners=False
    )

    img2 = F.interpolate(
        img2, scale_factor=scale,
        mode="bilinear", align_corners=False
    )

    output = model(
        img1,
        img2,
        iters=args.iters,
        test_mode=True
    )

    flow = output["flow"][-1]

    flow = F.interpolate(
        flow,
        size=(h, w),
        mode="bilinear",
        align_corners=False
    )

    # Convert displacement to the 56x56 coordinate system
    flow = F.interpolate(
        flow,
        size=(FLOW_SIZE, FLOW_SIZE),
        mode="bilinear",
        align_corners=False
    )

    flow[:, 0] *= FLOW_SIZE / w
    flow[:, 1] *= FLOW_SIZE / h

    return flow[0].cpu().numpy().astype(np.float16)


def process_video(model, args, video_path, output_path, device):

    frames = extract_frames(video_path)

    if frames is None:
        print(f"WARNING: Could not decode {video_path}")
        return False

    flows = []

    for i in range(NUM_FRAMES - 1):
        flow = calculate_flow(
            model, args,
            frames[i], frames[i + 1],
            device
        )
        flows.append(flow)

    flows = np.stack(flows, axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".tmp.npy")
    np.save(temporary_path, flows)
    os.replace(temporary_path, output_path)

    return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--cfg", required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-dir", default="results/flow_features")

    args = parse_args(parser)

    args.gpus = [0]

    torch.set_num_threads(1)

    device = torch.device("cuda")

    print("Loading SEA-RAFT...")
    model = RAFT.from_pretrained(MODEL_URL, args=args)
    model = model.to(device).eval()
    print("SEA-RAFT loaded.")

    video_dir = VIDEO_ROOT / args.split
    output_dir = PROJECT_DIR / args.output_dir / args.split

    videos = sorted(video_dir.glob("*.mp4"))

    print(f"Split: {args.split}")
    print(f"Videos found: {len(videos)}")
    print(f"Output: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failed = 0

    for video_path in tqdm(videos):

        output_path = output_dir / f"{video_path.stem}.npy"

        if output_path.exists():
            skipped += 1
            continue

        try:
            success = process_video(
                model, args,
                video_path, output_path,
                device
            )

            if success:
                completed += 1
            else:
                failed += 1

        except Exception as e:
            failed += 1
            print(f"\nERROR {video_path.name}: {e}")

    print("\nExtraction finished.")
    print(f"Newly processed: {completed}")
    print(f"Already processed: {skipped}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
