import sys
import cv2
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

# Access to the professor's data utilities
sys.path.insert(0, '/projectnb/cs541/materials/cpr_challenge/starter')

from cpr_data import data_file, video_file


class CPRDataset(Dataset):

    def __init__(self, dataframe, num_frames=32, image_size=224, split='train'):
        self.data = dataframe.reset_index(drop=True)
        self.num_frames = num_frames
        self.image_size = image_size
        self.split = split

        if split not in ('train', 'test'):
            raise ValueError("split must be train or test")

        # The 13 binary error labels
        sample = pd.read_csv(data_file('sample_submission.csv'))
        self.labels = list(sample.columns[1:])

        # ImageNet normalization parameters
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        # Locate the video
        path = video_file(row.video_id, self.split)

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise IOError(f'Cannot open video: {path}')

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            raise IOError(f'Invalid video: {path}')

        # Sample frames uniformly across the entire video
        indices = np.linspace(
            0, total_frames - 1,
            self.num_frames
        ).astype(int)

        frames = []
        current_frame = 0
        target_idx = 0

        while target_idx < len(indices):

            success, frame = cap.read()

            if not success:
                break

            if current_frame == indices[target_idx]:

                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                frame = cv2.resize(
                    frame,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_AREA
                )

                frames.append(frame)
                target_idx += 1

            current_frame += 1

        cap.release()

        if len(frames) == 0:
            raise IOError(f'No frames could be read from {path}')

        # Pad short videos by repeating the last available frame
        while len(frames) < self.num_frames:
            frames.append(frames[-1])

        # Trim excess frames if necessary
        frames = frames[:self.num_frames]

        # Convert frames to a PyTorch tensor
        video = np.stack(frames)

        video = torch.from_numpy(video).float() / 255.0

        # Shape: (T, H, W, C) -> (T, C, H, W)
        video = video.permute(0, 3, 1, 2)

        # Normalize using ImageNet statistics
        video = (video - self.mean) / self.std

        # Test videos have no known labels
        if self.split == 'test':
            return video, row.video_id

        # Get the 13 labels for training
        labels = torch.tensor(
            row[self.labels].to_numpy(dtype=np.float32),
            dtype=torch.float32
        )

        return video, labels
