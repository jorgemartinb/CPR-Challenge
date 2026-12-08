import torch
import torch.nn as nn

from torchvision.models.video import (
    mvit_v2_s,
    MViT_V2_S_Weights
)


class CPRMViTModel(nn.Module):

    def __init__(self, num_classes=13, pretrained=True, dropout=0.5):
        super().__init__()

        weights = (
            MViT_V2_S_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = mvit_v2_s(weights=weights)

        # Replace the original 400-class classifier
        in_features = self.backbone.head[1].in_features

        self.backbone.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, video):
        # Input: (B, T, C, H, W)
        # MViTv2 expects: (B, C, T, H, W)
        video = video.permute(0, 2, 1, 3, 4).contiguous()

        return self.backbone(video)
