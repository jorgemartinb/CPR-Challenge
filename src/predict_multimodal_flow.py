import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from src.dataset_multimodal_flow_test import CPRMultimodalFlowTestDataset
from src.model_multimodal_flow import CPRMultimodalFlowModel

sys.path.insert(
    0, '/projectnb/cs541/materials/cpr_challenge/starter'
)
from cpr_data import data_file, check_submission


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument(
        '--out',
        default='submissions/submission_rgb_pose_flow.csv'
    )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device, flush=True)

    # Load checkpoint on CPU
    checkpoint = torch.load(
        'models/best_model_rgb_pose_flow.pth',
        map_location='cpu',
        weights_only=False
    )

    # Official submission template
    sample = pd.read_csv(data_file('sample_submission.csv'))
    labels = list(sample.columns[1:])

    if list(checkpoint['labels']) != labels:
        raise ValueError(
            'Checkpoint labels do not match submission labels'
        )

    # Test video IDs
    test_df = pd.read_csv(data_file('test_ids.csv'))

    print('Test videos:', len(test_df), flush=True)
    print('Labels:', len(labels), flush=True)

    # Multimodal test dataset
    dataset = CPRMultimodalFlowTestDataset(test_df)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )

    # Reconstruct Flow model on CPU
    model = CPRMultimodalFlowModel(
        num_classes=len(labels),
        pretrained=False
    )

    model.load_state_dict(checkpoint['model_state_dict'])

    # Move model to GPU after loading
    model = model.to(device)
    model.eval()

    print(
        'Checkpoint loaded. Best validation F1:',
        checkpoint['val_f1'],
        flush=True
    )

    all_ids = []
    all_predictions = []

    with torch.no_grad():

        for batch_idx, (videos, poses, flows, video_ids) in enumerate(loader):

            videos = videos.to(device, non_blocking=True)
            poses = poses.to(device, non_blocking=True)
            flows = flows.to(device, non_blocking=True)

            logits = model(videos, poses, flows)
            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= args.threshold
            ).int().cpu().numpy()

            all_ids.extend(list(video_ids))
            all_predictions.append(predictions)

            if (batch_idx + 1) % 50 == 0:
                print(
                    f'Processed {len(all_ids)}/{len(dataset)} videos',
                    flush=True
                )

    predictions = np.concatenate(all_predictions, axis=0)

    pred_df = pd.DataFrame(
        predictions,
        columns=labels
    )

    pred_df.insert(0, 'video_id', all_ids)

    # Preserve official sample order
    pred_df = pred_df.set_index('video_id')
    submission = pred_df.loc[sample['video_id']].reset_index()

    # Validate submission
    check_submission(submission, sample)

    os.makedirs(
        os.path.dirname(args.out) or '.',
        exist_ok=True
    )

    submission.to_csv(args.out, index=False)

    print('\nPREDICTION COMPLETED!', flush=True)
    print('Predictions:', len(submission), flush=True)
    print('Submission:', args.out, flush=True)
    print(
        'Positive predictions:',
        submission[labels].sum().sum(),
        flush=True
    )
    print(
        'Positive rate:',
        submission[labels].to_numpy().mean(),
        flush=True
    )
    print('SUBMISSION VALIDATED!', flush=True)


if __name__ == '__main__':
    main()
