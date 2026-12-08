import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


def main():

    df = pd.read_csv(
        'results/validation_predictions.csv'
    )

    labels = [
        col[:-5]
        for col in df.columns
        if col.endswith('_true')
    ]

    thresholds = np.unique(np.concatenate([np.arange(0.05, 0.96, 0.05), [0.96, 0.97, 0.98, 0.99, 0.995, 0.999]]))

    per_label_results = []
    global_results = []

    all_true = np.column_stack([
        df[f'{label}_true'].to_numpy()
        for label in labels
    ])

    all_prob = np.column_stack([
        df[f'{label}_prob'].to_numpy()
        for label in labels
    ])

    # --------------------------------
    # GLOBAL THRESHOLD ANALYSIS
    # --------------------------------

    for threshold in thresholds:

        predictions = (
            all_prob >= threshold
        ).astype(int)

        macro_f1 = f1_score(
            all_true,
            predictions,
            average='macro',
            zero_division=0
        )

        global_results.append({
            'threshold': threshold,
            'macro_f1': macro_f1
        })

    global_df = pd.DataFrame(global_results)

    global_df.to_csv(
        'results/global_threshold_sweep.csv',
        index=False
    )

    # --------------------------------
    # INDIVIDUAL THRESHOLD ANALYSIS
    # --------------------------------

    for label in labels:

        y_true = df[f'{label}_true'].to_numpy()
        probabilities = df[f'{label}_prob'].to_numpy()

        baseline_f1 = f1_score(
            y_true,
            (probabilities >= 0.5).astype(int),
            zero_division=0
        )

        best_result = None

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y_true,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            result = {
                'label': label,
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }

            if (
                best_result is None
                or f1 > best_result['f1_score']
            ):
                best_result = result

        per_label_results.append({
            'label': label,
            'baseline_f1': baseline_f1,
            'best_threshold': best_result['threshold'],
            'best_precision': best_result['precision'],
            'best_recall': best_result['recall'],
            'best_f1': best_result['f1_score']
        })

    per_label_df = pd.DataFrame(per_label_results)

    per_label_df.to_csv(
        'results/per_label_thresholds.csv',
        index=False
    )

    # --------------------------------
    # DISPLAY RESULTS
    # --------------------------------

    best_global = global_df.loc[
        global_df['macro_f1'].idxmax()
    ]

    print('\nGLOBAL THRESHOLD RESULTS')
    print(global_df.to_string(index=False))

    print('\nBEST GLOBAL THRESHOLD')
    print(best_global.to_string())

    print('\nINDIVIDUAL THRESHOLD RESULTS')
    print(per_label_df.to_string(index=False))

    print('\nBASELINE MACRO-F1:', f1_score(
        all_true,
        (all_prob >= 0.5).astype(int),
        average='macro',
        zero_division=0
    ))

    print('\nBEST GLOBAL MACRO-F1:', best_global['macro_f1'])

    print('\nRESULTS SAVED:')
    print('results/global_threshold_sweep.csv')
    print('results/per_label_thresholds.csv')


if __name__ == '__main__':
    main()
