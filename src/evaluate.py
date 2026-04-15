"""
Evaluation Script
"""

import torch
import numpy as np
from tqdm import tqdm
from utils.metrics import evaluate_all_metrics


def evaluate_model(model, data_loader, device='cuda', k_values=[5, 10, 20]):
    """
    Evaluate model on ranking metrics
    
    Returns:
        dict: Overall metrics and per-interaction-type metrics
    """
    model.eval()
    model = model.to(device)
    
    all_predictions = []
    all_labels = []
    all_interaction_types = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].numpy()
            interaction_types = batch['interaction_type']
            
            # Forward - check if model uses interaction types
            if hasattr(model, 'uses_interaction') and model.uses_interaction:
                outputs = model(images, input_ids, attention_mask, interaction_types)
            else:
                outputs = model(images, input_ids, attention_mask)
            
            predictions = outputs.cpu().numpy().squeeze()
            
            # Handle single prediction case
            if predictions.ndim == 0:
                predictions = np.array([predictions])
            
            all_predictions.extend(predictions)
            all_labels.extend(labels)
            all_interaction_types.extend(interaction_types)
    
    # Convert to arrays
    y_pred = np.array(all_predictions)
    y_true = np.array(all_labels)
    int_types = np.array(all_interaction_types)
    
    # Overall metrics
    results = evaluate_all_metrics(y_true, y_pred, k_values=k_values)
    
    # Per-interaction-type metrics
    for int_type in ['R', 'U', 'S']:
        mask = (int_types == int_type)
        if mask.sum() > 0:
            type_metrics = evaluate_all_metrics(
                y_true[mask], 
                y_pred[mask], 
                k_values=k_values
            )
            
            for metric_name, value in type_metrics.items():
                results[f'{metric_name}_{int_type}'] = value
    
    return results


def print_results(results, model_name="Model"):
    """
    Pretty print results
    """
    print(f"\n{'='*60}")
    print(f"  {model_name} Results")
    print(f"{'='*60}")
    
    print("\n Overall Metrics:")
    for key in ['ndcg@10', 'mrr', 'precision@10', 'recall@10']:
        if key in results:
            print(f"  {key}: {results[key]:.4f}")
    
    print("\n Per-Type Metrics (NDCG@10):")
    for int_type in ['R', 'U', 'S']:
        key = f'ndcg@10_{int_type}'
        if key in results:
            print(f"  {int_type}: {results[key]:.4f}")
    
    print(f"{'='*60}\n")