import pandas as pd
import numpy as np
import os

def calculate_eer(df: pd.DataFrame, score_col: str = "score_bonafide", label_col: str = "label") -> tuple[float, float]:
    """
    Calculates Equal Error Rate (EER) and the corresponding decision threshold from a CSV.

    Parameters:
        csv_path (str): Path to the CSV file.
        score_col (str): Column name used as the decision score.
                         Default: 'score_bonafide'. Assumes higher score = more likely bonafide.
        label_col (str): Column name for ground truth labels.
                         1 = bonafide, 0 = spoof.

    Returns:
        tuple: (eer, optimal_threshold)
    """
    scores = df[score_col].values
    labels = df[label_col].values

    # Separate scores by class
    pos_scores = scores[labels == 1]  # Bonafide
    neg_scores = scores[labels == 0]  # Spoof

    if len(pos_scores) == 0 or len(neg_scores) == 0:
        raise ValueError("Dataset must contain both bonafide (1) and spoof (0) samples.")

    # Sort classes for efficient threshold evaluation
    pos_sorted = np.sort(pos_scores)
    neg_sorted = np.sort(neg_scores)

    # Unique thresholds to evaluate
    thresholds = np.sort(np.unique(np.concatenate([pos_scores, neg_scores])))

    # Vectorized FRR & FAR calculation using binary search
    # FRR: fraction of bonafide samples with score < threshold (false rejects)
    frr_counts = np.searchsorted(pos_sorted, thresholds, side='left')
    frr = frr_counts / len(pos_scores)

    # FAR: fraction of spoof samples with score >= threshold (false accepts)
    far_counts = len(neg_scores) - np.searchsorted(neg_sorted, thresholds, side='left')
    far = far_counts / len(neg_scores)

    # Find threshold where FAR and FRR are closest
    idx = np.argmin(np.abs(far - frr))

    # EER is typically reported as the average of FAR and FRR at the crossing point
    eer = (far[idx] + frr[idx]) / 2.0
    optimal_threshold = thresholds[idx]

    return eer, optimal_threshold

if __name__ == "__main__":
    dfs = []
    for csv_path in os.listdir("/data/home/maslov/maslov/WEIGHTS/aasist3/baseline_v1_kan_1e_5/scores/"):
        dfs.append(pd.read_csv(os.path.join("/data/home/maslov/maslov/WEIGHTS/aasist3/baseline_v1_kan_1e_5/scores", csv_path)))
    df = pd.concat(dfs)
    eer, optimal_threshold = calculate_eer(df, score_col="score", label_col="label")
    print(f"EER: {eer}, Optimal Threshold: {optimal_threshold}")
