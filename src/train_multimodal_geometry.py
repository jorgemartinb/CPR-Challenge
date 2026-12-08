import os
import random
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.dataset_multimodal import CPRMultimodalDataset
from src.model_multimodal_geometry import CPRMultimodalGeometryModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_targets, all_predictions = [], []

    with torch.no_grad():
        for videos, poses, labels in loader:
            videos = videos.to(device)
            poses = poses.to(device)
            labels = labels.to(device)

            logits = model(videos, poses)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            predictions = (torch.sigmoid(logits) >= 0.5).int()
            all_targets.append(labels.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)

    return (
        total_loss / len(loader),
        f1_score(y_true, y_pred, average='macro', zero_division=0)
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    set_seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)

    splits = pd.read_csv('data_split.csv')
    train_df = splits[splits['split'] == 'train'].copy()
    val_df = splits[splits['split'] == 'val'].copy()

    train_dataset = CPRMultimodalDataset(train_df)
    val_dataset = CPRMultimodalDataset(val_df)

    labels = train_dataset.rgb_dataset.labels

    positives = train_df[labels].sum().to_numpy()
    negatives = len(train_df) - positives

    pos_weight = torch.tensor(
        negatives / np.maximum(positives, 1),
        dtype=torch.float32
    ).to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # --------------------------------------------------
    # Initialize model on CPU
    # --------------------------------------------------
    print('Initializing model on CPU...', flush=True)

    model = CPRMultimodalGeometryModel(
        num_classes=len(labels),
        pretrained=False
    )

    # --------------------------------------------------
    # Load original RGB + Pose checkpoint on CPU
    # --------------------------------------------------
    print('Loading original RGB + Pose checkpoint...', flush=True)

    checkpoint = torch.load(
        'models/best_model_rgb_pose.pth',
        map_location='cpu',
        weights_only=False
    )

    old_state = checkpoint['model_state_dict']
    new_state = model.state_dict()

    # Transfer original RGB and Pose weights
    for key in new_state:
        if key.startswith(('rgb_backbone.', 'pose_encoder.')):
            new_state[key] = old_state[key].clone()

    # Preserve the RGB and Pose columns of the original classifier
    old_weight = old_state['classifier.0.weight']

    new_state['classifier.0.weight'][:, :640] = old_weight
    new_state['classifier.0.bias'] = (
        old_state['classifier.0.bias'].clone()
    )

    # Preserve the final classification layer
    new_state['classifier.3.weight'] = (
        old_state['classifier.3.weight'].clone()
    )
    new_state['classifier.3.bias'] = (
        old_state['classifier.3.bias'].clone()
    )

    # Load transferred weights on CPU
    model.load_state_dict(new_state)

    print('Transferred RGB, Pose and classifier weights.', flush=True)

    # Move the complete model to GPU only after loading
    print('Moving model to GPU...', flush=True)
    model = model.to(device)

    print('Model successfully moved to:', device, flush=True)

    # --------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=1,
        min_lr=1e-6
    )

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    best_f1 = -1
    best_loss = float('inf')
    patience = 0
    history = []

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------
    for epoch in range(10):
        model.train()
        running_loss = 0

        for batch_idx, (videos, poses, targets) in enumerate(train_loader):

            videos = videos.to(device, non_blocking=True)
            poses = poses.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(videos, poses)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch_idx + 1) % 25 == 0:
                print(
                    f'Epoch {epoch+1}/10 | '
                    f'Batch {batch_idx+1}/{len(train_loader)} | '
                    f'Loss: {loss.item():.4f}',
                    flush=True
                )

        train_loss = running_loss / len(train_loader)

        val_loss, val_f1 = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']

        print(
            f'Epoch {epoch+1}/10 | '
            f'Train Loss: {train_loss:.4f} | '
            f'Val Loss: {val_loss:.4f} | '
            f'Val Macro-F1: {val_f1:.4f} | '
            f'LR: {lr:.7f}',
            flush=True
        )

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_macro_f1': val_f1,
            'learning_rate': lr
        })

        pd.DataFrame(history).to_csv(
            'results/training_history_rgb_pose_geometry.csv',
            index=False
        )

        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'labels': labels
            }, 'models/best_model_rgb_pose_geometry.pth')

            print(
                'Best RGB + Pose + Geometry model saved!',
                flush=True
            )

        else:
            patience += 1

        best_loss = min(best_loss, val_loss)

        if patience >= 3:
            print('Early stopping.', flush=True)
            break

    print('\nTraining finished.', flush=True)
    print('Best validation Macro-F1:', best_f1, flush=True)
    print(
        'Checkpoint: models/best_model_rgb_pose_geometry.pth',
        flush=True
    )


if __name__ == '__main__':
    main()
