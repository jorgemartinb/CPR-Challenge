import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class AttentionPooling(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.Tanh(),
            nn.Linear(input_dim // 2, 1)
        )

    def forward(self, x):
        # x: (B, T, D)
        scores = self.attention(x)
        weights = torch.softmax(scores, dim=1)

        return torch.sum(x * weights, dim=1)


class CPRMultimodalTemporalModel(nn.Module):

    def __init__(self, num_classes=13, pretrained=True):
        super().__init__()

        # -------------------------------------------------
        # RGB BRANCH: ResNet18 + temporal attention
        # -------------------------------------------------

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        self.rgb_backbone = nn.Sequential(
            *list(resnet.children())[:-2]
        )

        self.rgb_pool = nn.AdaptiveAvgPool2d(1)

        # Freeze the pretrained backbone initially
        for param in self.rgb_backbone.parameters():
            param.requires_grad = False

        # Fine-tune only the last ResNet block
        for param in self.rgb_backbone[-1].parameters():
            param.requires_grad = True

        self.rgb_projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.rgb_attention = AttentionPooling(256)

        # -------------------------------------------------
        # POSE BRANCH: Temporal CNN + BiGRU + attention
        # -------------------------------------------------

        # 17 keypoints x 4 channels = 68 features per frame
        self.pose_cnn = nn.Sequential(
            nn.Conv1d(68, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.pose_gru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.pose_attention = AttentionPooling(256)

        # -------------------------------------------------
        # FUSION + CLASSIFIER
        # -------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(256 + 256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, video, pose):

        # video: (B, T, 3, H, W)
        batch_size, num_frames, channels, height, width = video.shape

        # RGB feature extraction
        frames = video.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        rgb = self.rgb_backbone(frames)
        rgb = self.rgb_pool(rgb).flatten(1)

        rgb = rgb.reshape(batch_size, num_frames, 512)
        rgb = self.rgb_projection(rgb)
        rgb_features = self.rgb_attention(rgb)

        # Pose: (B, T, 17, 4)
        pose = pose.reshape(batch_size, num_frames, 68)

        # Temporal CNN expects (B, channels, T)
        pose = pose.transpose(1, 2)

        pose = self.pose_cnn(pose)

        # BiGRU expects (B, T, features)
        pose = pose.transpose(1, 2)

        pose, _ = self.pose_gru(pose)

        pose_features = self.pose_attention(pose)

        # Feature fusion
        fused = torch.cat(
            [rgb_features, pose_features],
            dim=1
        )

        logits = self.classifier(fused)

        return logits
