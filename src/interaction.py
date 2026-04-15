"""
Interaction Type Categorization using CLIP
"""

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load CLIP model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def predict_quality_from_image(image_path):
    """
    Predict product quality from image using CLIP
    Returns: score (0-1)
    """

    try:
        image = Image.open(image_path).convert("RGB")
    except:
        return 0.5  # neutral fallback

    texts = ["high quality product", "low quality product"]

    inputs = processor(images=image, return_tensors="pt").to(device)
    text_inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        img_feat = model.get_image_features(pixel_values=inputs["pixel_values"])
        txt_feat = model.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"]
        )

    # 🔥 FIX: ensure tensor (VERY IMPORTANT)
    if hasattr(img_feat, "pooler_output"):
        img_feat = img_feat.pooler_output

    if hasattr(txt_feat, "pooler_output"):
        txt_feat = txt_feat.pooler_output

    # 🔥 Normalize safely
    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    # 🔥 Similarity
    similarity = (img_feat @ txt_feat.T).squeeze()

    # 🔥 Score (high vs low quality)
    score = torch.sigmoid(similarity[0] - similarity[1]).item()

    return score


def predict_quality_from_text(text):
    """
    Predict product quality from text using CLIP
    Returns: score (0-1)
    """

    quality_texts = [
        f"{text}. This is a high quality product.",
        f"{text}. This is a low quality product."
    ]

    inputs = processor(text=quality_texts, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        txt_feat = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

    # 🔥 FIX: ensure tensor
    if hasattr(txt_feat, "pooler_output"):
        txt_feat = txt_feat.pooler_output

    # 🔥 Normalize
    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    # 🔥 Compute difference (better than raw similarity)
    high_feat = txt_feat[0]
    low_feat = txt_feat[1]

    score = torch.sigmoid((high_feat - low_feat).sum()).item()

    return score

def categorize_interaction(sample, threshold=0.5):
    """
    Categorize interaction type: R, U, or S
    
    Args:
        sample: dict with 'image_path', 'text', 'label'
        threshold: threshold for binary classification
    
    Returns:
        'R', 'U', 'S', or None
    """
    ground_truth = sample['label']
    
    # Predict from vision and text
    vision_score = predict_quality_from_image(sample['image_path'])
    text_score = predict_quality_from_text(sample['text'])
    
    # Binary predictions
    vision_pred = 1 if vision_score > threshold else 0
    text_pred = 1 if text_score > threshold else 0
    gt_binary = 1 if ground_truth > threshold else 0
    
    # Categorize
    vision_correct = (vision_pred == gt_binary)
    text_correct = (text_pred == gt_binary)
    
    if vision_correct and text_correct:
        return 'R'  # Redundancy
    elif vision_correct or text_correct:
        return 'U'  # Uniqueness
    else:
        return 'S'  # Synergy


def add_interaction_labels(dataset, save_path=None):
    """
    Add interaction_type column to dataset
    """
    from tqdm import tqdm
    import pandas as pd
    
    print("Categorizing interaction types...")
    
    for sample in tqdm(dataset):
        interaction_type = categorize_interaction(sample)
        sample['interaction_type'] = interaction_type
    
    # Filter out None
    dataset = [s for s in dataset if s['interaction_type'] is not None]
    
    # Count distribution
    df = pd.DataFrame(dataset)
    print("\n Interaction Type Distribution:")
    print(df['interaction_type'].value_counts())
    print(df['interaction_type'].value_counts(normalize=True))
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"✓ Saved to {save_path}")
    
    return dataset