"""
PyTorch Dataset for Product Ranking
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import AutoTokenizer
import pandas as pd


class ProductRankingDataset(Dataset):
    def __init__(self, csv_file, image_dir, tokenizer_name='distilbert-base-uncased', 
                 max_length=128, split='train'):
        """
        Dataset for product ranking with interaction types
        
        Args:
            csv_file: Path to CSV with columns [product_id, image_path, text, label, interaction_type]
            image_dir: Directory containing images
            tokenizer_name: HuggingFace tokenizer
            max_length: Max sequence length for text
            split: 'train', 'val', or 'test'
        """
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.split = split
        
        # Text tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
        # Image transforms
        if split == 'train':
            self.image_transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.image_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Load image
        image_path = row['image_path']
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.image_transform(image)
        except:
            # Fallback: black image
            image = torch.zeros(3, 224, 224)
        
        # Tokenize text
        text = row['text']
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # Label (normalized 0-1 for ranking)
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        # Interaction type
        interaction_type = row['interaction_type']
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': label,
            'interaction_type': interaction_type
        }


def create_data_loaders(train_csv, val_csv, test_csv, image_dir, 
                        batch_size=32, num_workers=4):
    """
    Create train, validation, test data loaders
    """
    train_dataset = ProductRankingDataset(train_csv, image_dir, split='train')
    val_dataset = ProductRankingDataset(val_csv, image_dir, split='val')
    test_dataset = ProductRankingDataset(test_csv, image_dir, split='test')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader