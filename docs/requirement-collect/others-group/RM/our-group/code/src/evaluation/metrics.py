"""
Evaluation Metrics Module.

Implements all metrics required by Asst. Prof. Dr. Prisan's assessment criteria:
  1. Recall@1 (Accuracy of top-ranked retrieved track)
  2. Mean Reciprocal Rank (MRR)
  3. Degradation Stability Standard Deviation (SD_severities): sigma_severities
  4. Multi-seed Reproducibility Standard Deviation (SD_seeds): sigma_seeds
  5. Paired Wilcoxon Signed-Rank Test for statistical significance
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from scipy import stats

def compute_recall_at_k(ground_truth_ids: List[int], retrieved_ids: List[List[int]], k: int = 1) -> float:
    """
    Computes Recall@K: Proportion of queries where the true track appears in the top-K results.
    """
    correct = 0
    total = len(ground_truth_ids)
    for true_id, preds in zip(ground_truth_ids, retrieved_ids):
        if true_id in preds[:k]:
            correct += 1
    return (correct / total) * 100.0 if total > 0 else 0.0

def compute_mrr(ground_truth_ids: List[int], retrieved_ids: List[List[int]]) -> float:
    """
    Computes Mean Reciprocal Rank (MRR).
    """
    reciprocal_ranks = []
    for true_id, preds in zip(ground_truth_ids, retrieved_ids):
        if true_id in preds:
            rank = preds.index(true_id) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
    return float(np.mean(reciprocal_ranks))

def compute_stability_sd(recalls_across_severities: List[float]) -> float:
    """
    Advisor Axiom: 'Robust topic MUST have low SD'.
    Measures standard deviation of Recall@1 across mild, moderate, and severe degradation levels:
      sigma_severities = sqrt( (1 / (M - 1)) * sum( (R_m - mean(R))^2 ) )
    """
    return float(np.std(recalls_across_severities, ddof=1)) if len(recalls_across_severities) > 1 else 0.0

def compute_wilcoxon_significance(
    baseline_recalls: List[float],
    proposed_recalls: List[float]
) -> Tuple[float, float]:
    """
    Paired Wilcoxon Signed-Rank Test (Non-parametric test for non-normal retrieval distributions).
    Returns (statistic, p-value). A p-value < 0.05 indicates statistical significance.
    """
    diffs = np.array(proposed_recalls) - np.array(baseline_recalls)
    if np.all(diffs == 0):
        return 0.0, 1.0
    res = stats.wilcoxon(proposed_recalls, baseline_recalls, alternative='greater')
    return float(res.statistic), float(res.pvalue)

