import torch
import torch.nn as nn


def calculate_geometry(pose):
    """
    Input:  (B, T, 17, 3)
    Output: (B, T, 17)
    """

    eps = 1e-6

    # COCO keypoint indices (YOLO Pose)
    # 5: left shoulder, 6: right shoulder
    # 7: left elbow,    8: right elbow
    # 9: left wrist,   10: right wrist
    # 11: left hip,    12: right hip
    # 13: left knee,   14: right knee
    # 15: left ankle,  16: right ankle

    xy = pose[..., :2]
    conf = pose[..., 2]

    def distance(a, b):
        return torch.linalg.vector_norm(a - b, dim=-1)

    def angle(a, b, c):
        ba = a - b
        bc = c - b

        cosine = torch.sum(ba * bc, dim=-1) / (
            torch.linalg.vector_norm(ba, dim=-1)
            * torch.linalg.vector_norm(bc, dim=-1)
            + eps
        )

        cosine = torch.clamp(cosine, -1.0, 1.0)

        return torch.acos(cosine) / torch.pi

    ls, rs = xy[..., 5, :], xy[..., 6, :]
    le, re = xy[..., 7, :], xy[..., 8, :]
    lw, rw = xy[..., 9, :], xy[..., 10, :]
    lh, rh = xy[..., 11, :], xy[..., 12, :]
    lk, rk = xy[..., 13, :], xy[..., 14, :]
    la, ra = xy[..., 15, :], xy[..., 16, :]

    shoulder_width = distance(ls, rs).clamp(min=0.01)

    angles = [
        angle(ls, le, lw),
        angle(rs, re, rw),
        angle(le, ls, lh),
        angle(re, rs, rh),
        angle(lh, lk, la),
        angle(rh, rk, ra)
    ]

    distances = [
        distance(lw, rw) / shoulder_width,
        shoulder_width,
        distance(lh, rh) / shoulder_width,
        distance(lw, ls) / shoulder_width,
        distance(rw, rs) / shoulder_width,
        distance(la, ra) / shoulder_width,
        distance(lw, lh) / shoulder_width,
        distance(rw, rh) / shoulder_width
    ]

    # Confidence of the keypoints used in geometry
    confidence = [
        conf[..., i] for i in range(5, 17)
    ]

    geometry = torch.stack(
        angles + distances + confidence,
        dim=-1
    )

    return geometry


class CPRMultimodalGeometryModel(nn.Module):

    def __init__(self, num_classes=13, pretrained=True):
        super().__init__()

        from torchvision.models import resnet18, ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        self.rgb_backbone = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        self.pose_encoder = nn.Sequential(
            nn.Linear(17 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        # 26 geometric features per frame
        self.geometry_encoder = nn.Sequential(
            nn.Linear(26, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        # RGB 512 + Pose 128 + Geometry 128
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, video, pose):

        batch_size, num_frames, channels, height, width = video.shape

        video = video.reshape(
            batch_size * num_frames,
            channels, height, width
        )

        rgb_features = self.rgb_backbone(video)
        rgb_features = rgb_features.flatten(1)
        rgb_features = rgb_features.reshape(
            batch_size, num_frames, 512
        ).mean(dim=1)

        pose_flat = pose.reshape(
            batch_size, num_frames, 17 * 3
        )

        pose_features = self.pose_encoder(pose_flat)
        pose_features = pose_features.mean(dim=1)

        geometry = calculate_geometry(pose)
        geometry_features = self.geometry_encoder(geometry)
        geometry_features = geometry_features.mean(dim=1)

        fused = torch.cat(
            [rgb_features, pose_features, geometry_features],
            dim=1
        )

        return self.classifier(fused)
