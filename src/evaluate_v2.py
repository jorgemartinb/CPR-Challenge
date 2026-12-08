import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_recall_fscore_support,
    f1_score
)

from src.dataset import CPRDataset
from src.model import CPRModel


def main():

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device, flush=True)

    # Load checkpoint
    checkpoint = torch.load(
        'models/best_model_v2.pth',
        map_location=device,
        weights_only=False
    )

    labels = list(checkpoint['labels'])

    # Load validation data
    splits = pd.read_csv('data_split.csv')
    val_df = splits[splits['split'] == 'val'].copy()
    val_df = val_df.reset_index(drop=True)

    dataset = CPRDataset(
        val_df,
        num_frames=32,
        image_size=224
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Load trained model
    model = CPRModel(
        num_classes=len(labels),
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_targets = []
    all_probabilities = []

    # Generate predictions
    with torch.no_grad():

        for batch_idx, (videos, targets) in enumerate(loader):

            videos = videos.to(device)

            logits = model(videos)
            probabilities = torch.sigmoid(logits)

            all_targets.append(targets.numpy())
            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            if (batch_idx + 1) % 25 == 0:
                print(
                    f'Processed {batch_idx + 1}/{len(loader)} batches',
                    flush=True
                )

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probabilities)

    threshold = 0.5
    y_pred = (y_prob >= threshold).astype(int)

    # Create results directory
    os.makedirs('results', exist_ok=True)

    # -------------------------------------------------
    # 1. SAVE VIDEO-LEVEL PREDICTIONS AND PROBABILITIES
    # -------------------------------------------------

    predictions_df = pd.DataFrame({
        'video_id': val_df['video_id'].astype(str).values
    })

    for i, label in enumerate(labels):
        predictions_df[f'{label}_true'] = y_true[:, i]
        predictions_df[f'{label}_prob'] = y_prob[:, i]
        predictions_df[f'{label}_pred'] = y_pred[:, i]

    predictions_df.to_csv(
        'results/validation_predictions_v2.csv',
        index=False
    )

    # -------------------------------------------------
    # 2. CALCULATE INDIVIDUAL METRICS
    # -------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0
        )
    )

    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=0)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=0)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=0)
    tn = ((y_true == 0) & (y_pred == 0)).sum(axis=0)

    results = pd.DataFrame({
        'label': labels,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'support': support,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'TN': tn
    })

    results = results.sort_values(
        'f1_score',
        ascending=True
    )

    results.to_csv(
        'results/per_label_metrics_v2.csv',
        index=False
    )

    # -------------------------------------------------
    # 3. GLOBAL METRICS
    # -------------------------------------------------

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average='macro',
        zero_division=0
    )

    print('\nINDIVIDUAL LABEL METRICS')
    print(results.to_string(index=False))

    print('\nGLOBAL RESULTS')
    print('Recalculated Macro-F1:', macro_f1)
    print('Checkpoint Macro-F1:', checkpoint['val_f1'])
    print('Threshold:', threshold)

    print('\nWORST 3 LABELS')
    print(results.head(3).to_string(index=False))

    print('\nBEST 3 LABELS')
    print(results.tail(3).to_string(index=False))

    print('\nSAVED FILES:')
    print('- results/validation_predictions_v2.csv')
    print('- results/per_label_metrics_v2.csv')

    print('\nEVALUATION COMPLETED!', flush=True)


if __name__ == '__main__':
    main()
