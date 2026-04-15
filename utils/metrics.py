"""
Ranking Evaluation Metrics
"""

import numpy as np
import torch
from sklearn.metrics import ndcg_score


def ndcg_at_k(y_true, y_pred, k=10):
    """
    Calculate NDCG@K
    """
    if len(y_true) == 0:
        return 0.0
    
    # Sort by predicted scores (descending)
    sorted_indices = np.argsort(y_pred)[::-1]
    
    # Get top-k
    top_k_indices = sorted_indices[:min(k, len(sorted_indices))]
    top_k_true = y_true[top_k_indices]
    
    # Calculate DCG@K
    dcg = np.sum([
        (2**rel - 1) / np.log2(i + 2) 
        for i, rel in enumerate(top_k_true)
    ])
    
    # Calculate IDCG@K
    ideal_indices = np.argsort(y_true)[::-1][:k]
    ideal_true = y_true[ideal_indices]
    idcg = np.sum([
        (2**rel - 1) / np.log2(i + 2) 
        for i, rel in enumerate(ideal_true)
    ])
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def mrr(y_true, y_pred, threshold=0.5):
    """
    Calculate Mean Reciprocal Rank
    """
    # Sort by predicted scores
    sorted_indices = np.argsort(y_pred)[::-1]
    sorted_true = y_true[sorted_indices]
    
    # Find first relevant item
    relevant_indices = np.where(sorted_true >= threshold)[0]
    
    if len(relevant_indices) == 0:
        return 0.0
    
    first_relevant_rank = relevant_indices[0] + 1
    return 1.0 / first_relevant_rank


def precision_at_k(y_true, y_pred, k=10, threshold=0.5):
    """
    Calculate Precision@K
    """
    if len(y_true) == 0:
        return 0.0
    
    sorted_indices = np.argsort(y_pred)[::-1][:k]
    top_k_true = y_true[sorted_indices]
    
    # Binary relevance
    relevant = (top_k_true >= threshold).astype(int)
    return np.sum(relevant) / k


def recall_at_k(y_true, y_pred, k=10, threshold=0.5):
    """
    Calculate Recall@K
    """
    total_relevant = np.sum(y_true >= threshold)
    
    if total_relevant == 0:
        return 0.0
    
    sorted_indices = np.argsort(y_pred)[::-1][:k]
    top_k_true = y_true[sorted_indices]
    
    relevant_in_top_k = np.sum(top_k_true >= threshold)
    return relevant_in_top_k / total_relevant


def evaluate_all_metrics(y_true, y_pred, k_values=[5, 10, 20]):
    """
    Calculate all ranking metrics
    """
    metrics = {}
    
    for k in k_values:
        metrics[f'ndcg@{k}'] = ndcg_at_k(y_true, y_pred, k=k)
        metrics[f'precision@{k}'] = precision_at_k(y_true, y_pred, k=k)
        metrics[f'recall@{k}'] = recall_at_k(y_true, y_pred, k=k)
    
    metrics['mrr'] = mrr(y_true, y_pred)
    
    return metrics