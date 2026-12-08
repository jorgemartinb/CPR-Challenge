import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset
from src.dataset import CPRDataset


class CPRMultimodalTemporalDataset(Dataset):

    def __init__(
        self,
        dataframe,
        num_frames=32,
        image_size=224,
        split='train'
    ):
        # Both training and validation videos belong to videos/train/.
        self.rgb_dataset = CPRDataset(
            dataframe,
            num_frames=num_frames,
            image_size=image_size,
            split='train'
        )

        self.pose_features = np.load(
            'results/pose_all/pose_features.npy',
            mmap_mode='r'
        )

        metadata = pd.read_csv(
            'results/pose_all/pose_metadata.csv'
        )

        self.pose_index = {
            video_id: i
            for i, video_id in enumerate(metadata['video_id'])
        }

        self.video_ids = self.rgb_dataset.data['video_id'].tolist()

        missing = [
            video_id for video_id in self.video_ids
            if video_id not in self.pose_index
        ]

        if missing:
            raise ValueError(
                f'Faltan poses para {len(missing)} vídeos: {missing[:5]}'
            )

        if self.pose_features.shape[1:] != (32, 17, 3):
            raise ValueError(
                f'Forma inesperada: {self.pose_features.shape}'
            )

    def __len__(self):
        return len(self.rgb_dataset)

    @staticmethod
    def normalize_pose(pose):

        pose = pose.copy()

        xy = pose[:, :, :2]
        confidence = pose[:, :, 2]

        shoulder_center = (xy[:, 5] + xy[:, 6]) / 2.0
        hip_center = (xy[:, 11] + xy[:, 12]) / 2.0

        shoulder_conf = np.minimum(
            confidence[:, 5],
            confidence[:, 6]
        )

        hip_conf = np.minimum(
            confidence[:, 11],
            confidence[:, 12]
        )

        torso_length = np.linalg.norm(
            shoulder_center - hip_center,
            axis=1
        )

        valid = (
            (shoulder_conf > 0.25) &
            (hip_conf > 0.25) &
            (torso_length >= 0.03)
        )

        if valid.any():
            fallback_scale = np.median(torso_length[valid])
        else:
            fallback_scale = 0.15

        scale = np.where(
            valid,
            torso_length,
            fallback_scale
        )

        scale = np.maximum(scale, 0.03)

        normalized_xy = (
            xy - hip_center[:, None, :]
        ) / scale[:, None, None]

        normalized_pose = np.concatenate(
            [
                normalized_xy,
                confidence[:, :, None],
                np.broadcast_to(
                    valid[:, None, None],
                    (len(pose), 17, 1)
                ).astype(np.float32)
            ],
            axis=2
        )

        normalized_pose = np.nan_to_num(
            normalized_pose,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return normalized_pose.astype(np.float32)

    def __getitem__(self, idx):

        video, labels = self.rgb_dataset[idx]

        video_id = self.video_ids[idx]
        pose_idx = self.pose_index[video_id]

        pose = np.array(
            self.pose_features[pose_idx],
            dtype=np.float32,
            copy=True
        )

        pose = self.normalize_pose(pose)

        return (
            video,
            torch.from_numpy(pose),
            labels
        )
