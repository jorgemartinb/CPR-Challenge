import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch

from torch.utils.data import DataLoader

from src.dataset import CPRDataset
from src.model import CPRModel

# Professor's data utilities
sys.path.insert(0, '/projectnb/cs541/materials/cpr_challenge/starter')
from cpr_data import data_file, check_submission


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--out', default='submissions/submission.csv')
    args = parser.parse_args()

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device, flush=True)

    # Load checkpoint
    checkpoint = torch.load(
        'models/best_model.pth',
        map_location=device,
        weights_only=False
    )

    # Load submission template
    sample = pd.read_csv(data_file('sample_submission.csv'))
    labels = list(sample.columns[1:])

    if list(checkpoint['labels']) != labels:
        raise ValueError('Checkpoint labels do not match submission labels')

    # Load test IDs
    test_df = pd.read_csv(data_file('test_ids.csv'))

    print('Test videos:', len(test_df), flush=True)
    print('Number of labels:', len(labels), flush=True)

    # Create test dataset
    test_dataset = CPRDataset(
        test_df,
        num_frames=32,
        image_size=224,
        split='test'
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )

    # Reconstruct model
    model = CPRModel(
        num_classes=len(labels),
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print('Checkpoint loaded. Best validation F1:',
          checkpoint['val_f1'], flush=True)

    # Generate predictions
    all_ids = []
    all_predictions = []

    with torch.no_grad():

        for batch_idx, (videos, video_ids) in enumerate(test_loader):

            videos = videos.to(device, non_blocking=True)

            logits = model(videos)
            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= args.threshold
            ).int().cpu().numpy()

            all_ids.extend(list(video_ids))
            all_predictions.append(predictions)

            if (batch_idx + 1) % 25 == 0:
                print(
                    f'Processed {len(all_ids)}/{len(test_dataset)} videos',
                    flush=True
                )

    predictions = np.concatenate(all_predictions, axis=0)

    # Build prediction dataframe
    pred_df = pd.DataFrame(
        predictions,
        columns=labels
    )

    pred_df.insert(0, 'video_id', all_ids)

    # Preserve official sample submission order
    pred_df = pred_df.set_index('video_id')
    submission = pred_df.loc[sample['video_id']].reset_index()

    # Validate
    check_submission(submission, sample)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    submission.to_csv(args.out, index=False)

    print('\nPREDICTION COMPLETED!', flush=True)
    print('Predictions:', len(submission), flush=True)
    print('Submission:', args.out, flush=True)
    print('Positive predictions:', submission[labels].sum().sum(), flush=True)
    print('Positive rate:', submission[labels].to_numpy().mean(), flush=True)
    print('SUBMISSION VALIDATED!', flush=True)


if __name__ == '__main__':
    main()
