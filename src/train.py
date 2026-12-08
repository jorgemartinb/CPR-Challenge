import os
import random
import argparse
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.dataset import CPRDataset
from src.model import CPRModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(device)
            labels = labels.to(device)

            logits = model(videos)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).int()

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

    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-frames', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--patience', type=int, default=3)

    args = parser.parse_args()

    set_seed(42)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device)

    # Load train/validation split
    splits = pd.read_csv('data_split.csv')

    train_df = splits[splits['split'] == 'train'].copy()
    val_df = splits[splits['split'] == 'val'].copy()

    # Create datasets
    train_dataset = CPRDataset(
        train_df,
        num_frames=args.num_frames,
        image_size=224
    )

    val_dataset = CPRDataset(
        val_df,
        num_frames=args.num_frames,
        image_size=224
    )

    labels = train_dataset.labels

    # Calculate positive weights
    positives = train_df[labels].sum().to_numpy()
    negatives = len(train_df) - positives

    pos_weight = torch.tensor(
        negatives / np.maximum(positives, 1),
        dtype=torch.float32
    ).to(device)

    print('Training videos:', len(train_dataset))
    print('Validation videos:', len(val_dataset))
    print('Labels:', len(labels))
    print('Positive weights:', pos_weight.cpu().numpy())

    # Data loaders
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

    # Create pretrained model
    model = CPRModel(
        num_classes=13,
        pretrained=True
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    # Reduce learning rate when validation loss stops improving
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
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    history = []

    for epoch in range(args.epochs):

        model.train()
        running_loss = 0

        for batch_idx, (videos, targets) in enumerate(train_loader):

            videos = videos.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(videos)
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
            'results/training_history_v2.csv',
            index=False
        )

        # Save best model according to validation Macro-F1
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
                'models/best_model_v2.pth'
            )

            print('Best model V2 saved!', flush=True)

        else:
            epochs_without_improvement += 1

        # Early stopping based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

        if epochs_without_improvement >= args.patience:
            print(
                f'Early stopping after epoch {epoch+1}.',
                flush=True
            )
            break

    print('\nTraining finished.')
    print('Best validation Macro-F1:', best_f1)
    print('Checkpoint: models/best_model_v2.pth')


if __name__ == '__main__':
    main()
