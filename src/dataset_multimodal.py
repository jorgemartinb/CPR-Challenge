import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset
from src.dataset import CPRDataset


class CPRMultimodalDataset(Dataset):

    def __init__(
        self,
        dataframe,
        num_frames=32,
        image_size=224,
        split='train'
    ):
        self.rgb_dataset = CPRDataset(
            dataframe,
            num_frames=num_frames,
            image_size=image_size,
            split=split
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

        video_ids = self.rgb_dataset.data['video_id'].tolist()

        missing = [
            video_id for video_id in video_ids
            if video_id not in self.pose_index
        ]

        if missing:
            raise ValueError(
                f'Faltan poses para {len(missing)} vídeos: {missing[:5]}'
            )

        self.video_ids = video_ids

        if self.pose_features.shape[1:] != (32, 17, 3):
            raise ValueError(
                f'Forma inesperada de poses: {self.pose_features.shape}'
            )

    def __len__(self):
        return len(self.rgb_dataset)

    def __getitem__(self, idx):

        video, labels = self.rgb_dataset[idx]

        video_id = self.video_ids[idx]
        pose_idx = self.pose_index[video_id]

        pose = np.array(
            self.pose_features[pose_idx],
            dtype=np.float32,
            copy=True
        )

        pose = torch.from_numpy(pose)

        return video, pose, labels
