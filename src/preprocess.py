"""
Data Preprocessing Pipeline
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


def build_dataset(df, image_dir="data/raw/images", min_text_length=10, 
                  target_size=10000, show_sample=True):
    """
    Build clean dataset from raw CSV
    
    Args:
        df: Raw dataframe
        image_dir: Directory with images
        min_text_length: Minimum text length
        target_size: Target dataset size
        show_sample: Show sample image
    
    Returns:
        List of clean samples
    """
    dataset = []
    
    print(f"Processing {len(df)} raw samples...")
    
    for i, row in df.iterrows():
        
        if len(dataset) >= target_size:
            break
        
        image_path = os.path.join(image_dir, f"{i}.jpg")
        
        # Check image exists
        if not os.path.exists(image_path):
            continue
        
        # Verify image is valid
        try:
            img = Image.open(image_path)
            img.verify()
        except:
            continue
        
        # Get text
        text = row.get("title", "")
        if not isinstance(text, str):
            continue
        
        text = text.strip()
        if len(text) < min_text_length:
            continue
        
        # Get rating
        rating = row.get("stars", 0)
        try:
            rating = float(rating)
        except:
            continue
        
        if rating == 0 or np.isnan(rating):
            continue
        
        # Normalize rating to 0-1
        normalized_rating = rating / 5.0
        
        sample = {
            "product_id": i,
            "image_path": image_path,
            "text": text,
            "label": normalized_rating
        }
        
        dataset.append(sample)
    
    print(f"✓ Clean dataset size: {len(dataset)}")
    
    # Show sample
    if show_sample and len(dataset) > 0:
        sample = dataset[0]
        print("\n--- SAMPLE DATA ---")
        print("Text:", sample["text"])
        print("Label:", sample["label"])
        print("Image:", sample["image_path"])
    
    return dataset


def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                  save_dir="data/processed"):
    """
    Split dataset into train/val/test
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    os.makedirs(save_dir, exist_ok=True)
    
    # First split: train vs (val+test)
    train_data, temp_data = train_test_split(
        dataset, 
        test_size=(val_ratio + test_ratio),
        random_state=42
    )
    
    # Second split: val vs test
    val_data, test_data = train_test_split(
        temp_data,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=42
    )
    
    # Save
    pd.DataFrame(train_data).to_csv(
        os.path.join(save_dir, "train_raw.csv"), 
        index=False
    )
    pd.DataFrame(val_data).to_csv(
        os.path.join(save_dir, "val_raw.csv"), 
        index=False
    )
    pd.DataFrame(test_data).to_csv(
        os.path.join(save_dir, "test_raw.csv"), 
        index=False
    )
    
    print(f"✓ Train: {len(train_data)}")
    print(f"✓ Val: {len(val_data)}")
    print(f"✓ Test: {len(test_data)}")
    
    return train_data, val_data, test_data