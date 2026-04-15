"""
Main Pipeline - Research Grade
"""

import os
import pandas as pd
import torch
from tqdm import tqdm

# Our modules
from src.preprocess import build_dataset, split_dataset
from src.interaction import add_interaction_labels
from models.encoder import ImageEncoder, TextEncoder
from models.baseline import EarlyFusionModel, LateFusionModel, AttentionFusionModel
from models.interaction_aware import InteractionAwareRanking
from utils.dataset import create_data_loaders
from src.train import train_model
from src.evaluate import evaluate_model, print_results

import config


def main():
    print("="*60)
    print(" INTERACTION-AWARE MULTIMODAL RANKING")
    print(" Research Implementation")
    print("="*60)
    
    # =====================================================
    # STEP 1: DATA PREPROCESSING
    # =====================================================
    print("\n[1/6] DATA PREPROCESSING")
    print("-" * 60)
    
    # Check if preprocessed data exists
    if (os.path.exists("data/processed/train.csv") and 
        os.path.exists("data/processed/val.csv") and 
        os.path.exists("data/processed/test.csv")):
        print("✓ Preprocessed data found. Skipping preprocessing...")
    else:
        # Load raw data
        df = pd.read_csv(config.RAW_DATA_PATH)
        print(f"Loaded {len(df)} raw samples")
        
        # Build clean dataset
        dataset = build_dataset(
            df, 
            image_dir=config.IMAGE_DIR,
            target_size=config.TARGET_DATASET_SIZE
        )
        
        # Split into train/val/test
        train_data, val_data, test_data = split_dataset(
            dataset,
            train_ratio=config.TRAIN_SPLIT,
            val_ratio=config.VAL_SPLIT,
            test_ratio=config.TEST_SPLIT
        )
        
        # Add interaction labels
        print("\n[2/6] INTERACTION CATEGORIZATION")
        print("-" * 60)
        
        train_data = add_interaction_labels(
            train_data, 
            save_path="data/processed/train.csv"
        )
        
        val_data = add_interaction_labels(
            val_data,
            save_path="data/processed/val.csv"
        )
        
        test_data = add_interaction_labels(
            test_data,
            save_path="data/processed/test.csv"
        )
    
    # =====================================================
    # STEP 3: DATA LOADERS
    # =====================================================
    print("\n[3/6] CREATING DATA LOADERS")
    print("-" * 60)
    
    train_loader, val_loader, test_loader = create_data_loaders(
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/processed/test.csv",
        config.IMAGE_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    
    # =====================================================
    # STEP 4: TRAIN BASELINE MODELS
    # =====================================================
    print("\n[4/6] TRAINING BASELINE MODELS")
    print("-" * 60)
    
    # Baseline 1: Early Fusion
    early_path = "checkpoints/baseline_early_fusion.pth"
    if os.path.exists(early_path):
        print("✓ Early Fusion already trained. Loading...")
        img_encoder = ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True, freeze=False)
        text_encoder = TextEncoder(model_name=config.TEXT_ENCODER, freeze=False)
        early_fusion = EarlyFusionModel(img_encoder, text_encoder)
        checkpoint = torch.load(early_path, map_location=config.DEVICE)
        early_fusion.load_state_dict(checkpoint['model_state_dict'])
        early_fusion.to(config.DEVICE)
    else:
        print("\n Training Early Fusion Baseline...")
        img_encoder = ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True, freeze=False)
        text_encoder = TextEncoder(model_name=config.TEXT_ENCODER, freeze=False)
        early_fusion = EarlyFusionModel(img_encoder, text_encoder)
        early_fusion = train_model(
            early_fusion, 
            train_loader, 
            val_loader,
            num_epochs=config.NUM_EPOCHS,
            learning_rate=config.LEARNING_RATE,
            device=config.DEVICE,
            save_path=early_path
        )
    
    # Baseline 2: Late Fusion
    late_path = "checkpoints/baseline_late_fusion.pth"
    if os.path.exists(late_path):
        print("✓ Late Fusion already trained. Loading...")
        late_fusion = LateFusionModel(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER)
        )
        checkpoint = torch.load(late_path, map_location=config.DEVICE)
        late_fusion.load_state_dict(checkpoint['model_state_dict'])
        late_fusion.to(config.DEVICE)
    else:
        print("\n Training Late Fusion Baseline...")
        late_fusion = LateFusionModel(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER)
        )
        late_fusion = train_model(
            late_fusion,
            train_loader,
            val_loader,
            num_epochs=config.NUM_EPOCHS,
            learning_rate=config.LEARNING_RATE,
            device=config.DEVICE,
            save_path=late_path
        )
    
    # Baseline 3: Attention Fusion
    attn_path = "checkpoints/baseline_attention_fusion.pth"
    if os.path.exists(attn_path):
        print("✓ Attention Fusion already trained. Loading...")
        attention_fusion = AttentionFusionModel(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER)
        )
        checkpoint = torch.load(attn_path, map_location=config.DEVICE)
        attention_fusion.load_state_dict(checkpoint['model_state_dict'])
        attention_fusion.to(config.DEVICE)
    else:
        print("\n Training Attention Fusion Baseline...")
        attention_fusion = AttentionFusionModel(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER)
        )
        attention_fusion = train_model(
            attention_fusion,
            train_loader,
            val_loader,
            num_epochs=config.NUM_EPOCHS,
            learning_rate=config.LEARNING_RATE,
            device=config.DEVICE,
            save_path=attn_path
        )
    
    # =====================================================
    # STEP 5: TRAIN OUR MODEL
    # =====================================================
    print("\n[5/6] TRAINING INTERACTION-AWARE MODEL")
    print("-" * 60)
    
    ia_path = "checkpoints/interaction_aware.pth"
    if os.path.exists(ia_path):
        print("✓ Interaction-Aware model already trained. Loading...")
        interaction_aware = InteractionAwareRanking(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER),
            hidden_dim=config.HIDDEN_DIM
        )
        checkpoint = torch.load(ia_path, map_location=config.DEVICE)
        interaction_aware.load_state_dict(checkpoint['model_state_dict'])
        interaction_aware.to(config.DEVICE)
    else:
        print("\n Training Interaction-Aware Model...")
        interaction_aware = InteractionAwareRanking(
            ImageEncoder(model_name=config.IMG_ENCODER, pretrained=True),
            TextEncoder(model_name=config.TEXT_ENCODER),
            hidden_dim=config.HIDDEN_DIM
        )
        interaction_aware = train_model(
            interaction_aware,
            train_loader,
            val_loader,
            num_epochs=config.NUM_EPOCHS,
            learning_rate=config.LEARNING_RATE,
            device=config.DEVICE,
            save_path=ia_path
        )
    
    # =====================================================
    # STEP 6: EVALUATION
    # =====================================================
    print("\n[6/6] EVALUATION")
    print("-" * 60)
    
    # Evaluate all models
    models = {
        'Early Fusion': early_fusion,
        'Late Fusion': late_fusion,
        'Attention Fusion': attention_fusion,
        'Interaction-Aware (Ours)': interaction_aware
    }
    
    all_results = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        results = evaluate_model(model, test_loader, device=config.DEVICE)
        all_results[name] = results
        print_results(results, model_name=name)
    
    # =====================================================
    # SAVE RESULTS
    # =====================================================
    import json
    os.makedirs("results", exist_ok=True)
    
    with open("results/all_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Create comparison table
    comparison_df = pd.DataFrame(all_results).T
    comparison_df.to_csv("results/comparison_table.csv")
    
    print("\n" + "="*60)
    print(" FINAL COMPARISON")
    print("="*60)
    print(comparison_df[['ndcg@10', 'mrr', 'precision@10', 'recall@10']])
    
    # Calculate improvement
    baseline_best = max([
        all_results['Early Fusion']['ndcg@10'],
        all_results['Late Fusion']['ndcg@10'],
        all_results['Attention Fusion']['ndcg@10']
    ])
    
    our_result = all_results['Interaction-Aware (Ours)']['ndcg@10']
    improvement = ((our_result - baseline_best) / baseline_best) * 100
    
    print(f"\n✓ Our method improves NDCG@10 by {improvement:.2f}% over best baseline")
    print(f"✓ All results saved to results/")
    print("="*60)


if __name__ == "__main__":
    main()