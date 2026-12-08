import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class CPRMultimodalFlowModel(nn.Module):

    def __init__(self, num_classes=13, pretrained=True):
        super().__init__()

        # RGB branch: ResNet18
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        self.rgb_backbone = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        # Pose branch: 17 keypoints x 3 values
        self.pose_encoder = nn.Sequential(
            nn.Linear(17 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        # Optical Flow branch: 2 channels, 56x56
        self.flow_encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),

            nn.Linear(128, 128),
            nn.ReLU()
        )

        # Classification head: 512 RGB + 128 Pose + 128 Flow
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, video, pose, flow):

        # RGB input: (B, T, C, H, W)
        batch_size, num_frames, channels, height, width = video.shape

        video = video.reshape(
            batch_size * num_frames,
            channels, height, width
        )

        rgb_features = self.rgb_backbone(video)
        rgb_features = rgb_features.flatten(1)

        rgb_features = rgb_features.reshape(
            batch_size, num_frames, 512
        )

        rgb_features = rgb_features.mean(dim=1)

        # Pose input: (B, T, 17, 3)
        pose = pose.reshape(
            batch_size, num_frames, 17 * 3
        )

        pose_features = self.pose_encoder(pose)
        pose_features = pose_features.mean(dim=1)

        # Flow input: (B, T-1, 2, 56, 56)
        batch_size_flow, num_flow_frames, flow_channels, flow_h, flow_w = flow.shape

        flow = flow.reshape(
            batch_size_flow * num_flow_frames,
            flow_channels, flow_h, flow_w
        )

        flow_features = self.flow_encoder(flow)

        flow_features = flow_features.reshape(
            batch_size_flow, num_flow_frames, 128
        )

        flow_features = flow_features.mean(dim=1)

        # Feature fusion
        fused_features = torch.cat(
            [rgb_features, pose_features, flow_features],
            dim=1
        )

        logits = self.classifier(fused_features)

        return logits
