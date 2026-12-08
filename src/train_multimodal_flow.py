import os
import random
import argparse
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.dataset_multimodal_flow import CPRMultimodalFlowDataset
from src.model_multimodal_flow import CPRMultimodalFlowModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_rgb_pose_weights(model, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location='cpu',
        weights_only=False
    )

    old_weights = checkpoint['model_state_dict']
    new_weights = model.state_dict()

    # Transfer RGB and Pose branches
    for key in old_weights:
        if key.startswith('rgb_backbone.') or key.startswith('pose_encoder.'):
            new_weights[key] = old_weights[key].clone()

    # Transfer the compatible part of the classifier
    new_weights['classifier.0.weight'][:, :640] = (
        old_weights['classifier.0.weight']
    )

    new_weights['classifier.0.bias'] = (
        old_weights['classifier.0.bias'].clone()
    )

    new_weights['classifier.3.weight'] = (
        old_weights['classifier.3.weight'].clone()
    )

    new_weights['classifier.3.bias'] = (
        old_weights['classifier.3.bias'].clone()
    )

    model.load_state_dict(new_weights)

    print('RGB weights transferred.', flush=True)
    print('Pose weights transferred.', flush=True)
    print('Classifier weights partially transferred.', flush=True)
    print('Optical Flow branch initialized from scratch.', flush=True)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for videos, poses, flows, labels in loader:
            videos = videos.to(device, non_blocking=True)
            poses = poses.to(device, non_blocking=True)
            flows = flows.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(videos, poses, flows)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            predictions = (torch.sigmoid(logits) >= 0.5).int()

            all_targets.append(labels.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average='macro',
        zero_division=0
    )

    return total_loss / len(loader), macro_f1


def main():

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-frames', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--patience', type=int, default=3)

    args = parser.parse_args()

    set_seed(42)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device, flush=True)

    splits = pd.read_csv('data_split.csv')

    train_df = splits[splits['split'] == 'train'].copy()
    val_df = splits[splits['split'] == 'val'].copy()

    train_dataset = CPRMultimodalFlowDataset(
        train_df,
        num_frames=args.num_frames,
        image_size=224,
        split='train'
    )

    val_dataset = CPRMultimodalFlowDataset(
        val_df,
        num_frames=args.num_frames,
        image_size=224,
        split='train'
    )

    labels = train_dataset.rgb_dataset.labels

    positives = train_df[labels].sum().to_numpy()
    negatives = len(train_df) - positives

    pos_weight = torch.tensor(
        negatives / np.maximum(positives, 1),
        dtype=torch.float32
    ).to(device)

    print('Training videos:', len(train_dataset), flush=True)
    print('Validation videos:', len(val_dataset), flush=True)
    print('Labels:', len(labels), flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )

    # Initialize model without downloading ImageNet weights
    model = CPRMultimodalFlowModel(
        num_classes=13,
        pretrained=False
    )

    # Transfer weights from the existing RGB + Pose model
    load_rgb_pose_weights(
        model,
        'models/best_model_rgb_pose.pth'
    )

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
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

    checkpoint_path = 'models/best_model_rgb_pose_flow.pth'
    history_path = 'results/training_history_rgb_pose_flow.csv'

    best_f1 = -1
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.epochs):

        model.train()
        running_loss = 0

        for batch_idx, (videos, poses, flows, targets) in enumerate(train_loader):

            videos = videos.to(device, non_blocking=True)
            poses = poses.to(device, non_blocking=True)
            flows = flows.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(videos, poses, flows)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch_idx + 1) % 25 == 0:
                print(
                    f'Epoch {epoch+1}/{args.epochs} | '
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
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f'\nEpoch {epoch+1}/{args.epochs} '
            f'| Train Loss: {train_loss:.4f} '
            f'| Val Loss: {val_loss:.4f} '
            f'| Val Macro-F1: {val_f1:.4f} '
            f'| LR: {current_lr:.7f}',
            flush=True
        )

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_macro_f1': val_f1,
            'learning_rate': current_lr
        })

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            epochs_without_improvement = 0

            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_f1': val_f1,
                    'labels': labels
                },
                checkpoint_path
            )

            print('Best RGB + Pose + Flow model saved!', flush=True)

        else:
            epochs_without_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        if epochs_without_improvement >= args.patience:
            print(
                f'Early stopping after epoch {epoch+1}.',
                flush=True
            )
            break

    print('\nTraining finished.', flush=True)
    print('Best validation Macro-F1:', best_f1, flush=True)
    print('Checkpoint:', checkpoint_path, flush=True)


if __name__ == '__main__':
    main()
