import os
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from contextlib import nullcontext
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.dataset import CPRDataset
from src.model_mvit import CPRMViTModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast_context(device):
    if device.type == 'cuda':
        return torch.autocast(
            device_type='cuda',
            dtype=torch.float16
        )
    return nullcontext()


def calculate_macro_f1(targets, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return f1_score(
        targets,
        predictions,
        average='macro',
        zero_division=0
    )


def evaluate(model, loader, criterion, device, threshold):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for videos, targets in loader:
            videos = videos.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast_context(device):
                logits = model(videos)
                loss = criterion(logits, targets)

            probabilities = torch.sigmoid(logits)

            total_loss += loss.item() * videos.size(0)

            all_targets.append(targets.cpu().numpy())
            all_probabilities.append(probabilities.float().cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probabilities)

    avg_loss = total_loss / len(loader.dataset)
    macro_f1 = calculate_macro_f1(y_true, y_prob, threshold)

    return avg_loss, macro_f1


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-frames', type=int, default=16)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threshold', type=float, default=0.5)

    args = parser.parse_args()

    set_seed(args.seed)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    print('=' * 65, flush=True)
    print('MViTv2-Small Kinetics-400 Training', flush=True)
    print('=' * 65, flush=True)
    print('Device:', device, flush=True)
    print('Mixed precision:', use_amp, flush=True)
    print('Maximum epochs:', args.epochs, flush=True)
    print('Frames:', args.num_frames, flush=True)
    print('Batch size:', args.batch_size, flush=True)
    print('Image size:', args.image_size, flush=True)
    print('Learning rate:', args.lr, flush=True)
    print('Early stopping patience:', args.patience, flush=True)

    # Load predefined training and validation split.
    split_df = pd.read_csv('data_split.csv')

    train_df = split_df[
        split_df['split'] == 'train'
    ].copy().reset_index(drop=True)

    val_df = split_df[
        split_df['split'] == 'val'
    ].copy().reset_index(drop=True)

    print('Training videos:', len(train_df), flush=True)
    print('Validation videos:', len(val_df), flush=True)

    # Validation videos are stored in the training directory.
    train_dataset = CPRDataset(
        train_df,
        num_frames=args.num_frames,
        image_size=args.image_size,
        split='train'
    )

    val_dataset = CPRDataset(
        val_df,
        num_frames=args.num_frames,
        image_size=args.image_size,
        split='train'
    )

    labels = train_dataset.labels
    num_classes = len(labels)

    print('Number of classes:', num_classes, flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == 'cuda')
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == 'cuda')
    )

    # Calculate positive class weights.
    train_labels = train_df[labels].to_numpy(dtype=np.float32)

    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives

    pos_weight = negatives / np.maximum(positives, 1)

    pos_weight = torch.tensor(
        pos_weight,
        dtype=torch.float32,
        device=device
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    # Initialize MViTv2-Small with Kinetics-400 pretrained weights.
    print('\nLoading MViTv2-Small...', flush=True)

    model = CPRMViTModel(
        num_classes=num_classes,
        pretrained=True
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=2,
        min_lr=1e-7
    )

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    checkpoint_path = 'models/best_model_mvit.pth'
    history_path = 'results/training_history_mvit.csv'

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        print(
            f'\nEpoch {epoch + 1}/{args.epochs}',
            flush=True
        )

        for batch_idx, (videos, targets) in enumerate(train_loader):
            videos = videos.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast_context(device):
                logits = model(videos)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * videos.size(0)

            if (batch_idx + 1) % 25 == 0:
                print(
                    f'Batch {batch_idx + 1}/{len(train_loader)} '
                    f'| Loss: {loss.item():.4f}',
                    flush=True
                )

        train_loss = running_loss / len(train_dataset)

        val_loss, val_f1 = evaluate(
            model,
            val_loader,
            criterion,
            device,
            args.threshold
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']

        print(
            f'Epoch {epoch + 1}/{args.epochs} | '
            f'Train Loss: {train_loss:.4f} | '
            f'Val Loss: {val_loss:.4f} | '
            f'Val Macro-F1: {val_f1:.6f} | '
            f'LR: {current_lr:.8f}',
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

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'labels': labels,
                'num_frames': args.num_frames,
                'image_size': args.image_size,
                'threshold': args.threshold
            }, checkpoint_path)

            print(
                f'Best MViTv2 model saved! Macro-F1: {best_f1:.6f}',
                flush=True
            )

        else:
            epochs_without_improvement += 1

            print(
                f'No improvement: '
                f'{epochs_without_improvement}/{args.patience}',
                flush=True
            )

        if epochs_without_improvement >= args.patience:
            print('Early stopping triggered.', flush=True)
            break

    print('\nTraining finished!', flush=True)
    print(f'Best validation Macro-F1: {best_f1:.6f}', flush=True)
    print(f'Checkpoint: {checkpoint_path}', flush=True)


if __name__ == '__main__':
    main()
