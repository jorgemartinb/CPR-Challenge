import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class CPRModel(nn.Module):

    def __init__(self, num_classes=13, pretrained=True):
        super().__init__()

        # Load ResNet18 pretrained on ImageNet
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        # Remove original classification layer
        self.backbone = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        # Input: (B, T, C, H, W)
        batch_size, num_frames, channels, height, width = x.shape

        # Process frames through ResNet18
        x = x.reshape(
            batch_size * num_frames,
            channels, height, width
        )

        features = self.backbone(x)
        features = features.flatten(1)

        # Restore temporal dimension
        features = features.reshape(
            batch_size, num_frames, 512
        )

        # Average temporal features
        features = features.mean(dim=1)

        # Predict 13 error scores
        logits = self.classifier(features)

        return logits
