import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset
from src.dataset import CPRDataset


class CPRMultimodalFlowDataset(Dataset):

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

        self.video_ids = self.rgb_dataset.data['video_id'].tolist()

        self.flow_dir = Path('results/flow_features') / split

        missing_pose = [
            vid for vid in self.video_ids
            if vid not in self.pose_index
        ]

        missing_flow = [
            vid for vid in self.video_ids
            if not (self.flow_dir / f'{vid}.npy').exists()
        ]

        if missing_pose:
            raise ValueError(
                f'Faltan poses para {len(missing_pose)} vídeos'
            )

        if missing_flow:
            raise ValueError(
                f'Falta Optical Flow para {len(missing_flow)} vídeos: '
                f'{missing_flow[:5]}'
            )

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

        flow = np.load(
            self.flow_dir / f'{video_id}.npy'
        ).astype(np.float32)

        if flow.shape != (31, 2, 56, 56):
            raise ValueError(
                f'Forma inesperada de flow para {video_id}: '
                f'{flow.shape}'
            )

        pose = torch.from_numpy(pose)
        flow = torch.from_numpy(flow)

        return video, pose, flow, labels
