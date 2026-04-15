"""
Baseline Models for Comparison
"""

import torch
import torch.nn as nn
from models.encoder import ImageEncoder, TextEncoder


class EarlyFusionModel(nn.Module):
    """Baseline 1: Early Fusion"""
    def __init__(self, img_encoder, text_encoder):
        super().__init__()
        
        self.img_encoder = img_encoder
        self.text_encoder = text_encoder
        self.uses_interaction = False  # This model doesn't use interaction types
        
        combined_dim = img_encoder.feature_dim + text_encoder.feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, images, input_ids, attention_mask):
        img_features = self.img_encoder(images)
        text_features = self.text_encoder(input_ids, attention_mask)
        
        combined = torch.cat([img_features, text_features], dim=1)
        score = self.classifier(combined)
        
        return score


class LateFusionModel(nn.Module):
    """Baseline 2: Late Fusion"""
    def __init__(self, img_encoder, text_encoder):
        super().__init__()
        
        self.img_encoder = img_encoder
        self.text_encoder = text_encoder
        self.uses_interaction = False  # This model doesn't use interaction types
        
        self.img_classifier = nn.Sequential(
            nn.Linear(img_encoder.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        self.text_classifier = nn.Sequential(
            nn.Linear(text_encoder.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, images, input_ids, attention_mask):
        img_features = self.img_encoder(images)
        text_features = self.text_encoder(input_ids, attention_mask)
        
        img_score = self.img_classifier(img_features)
        text_score = self.text_classifier(text_features)
        
        final_score = (img_score + text_score) / 2.0
        
        return final_score


class AttentionFusionModel(nn.Module):
    """Baseline 3: Standard Attention Fusion"""
    def __init__(self, img_encoder, text_encoder):
        super().__init__()
        
        self.img_encoder = img_encoder
        self.text_encoder = text_encoder
        self.uses_interaction = False  # This model doesn't use interaction types
        
        from models.fusion_modules import CrossModalAttention
        self.cross_attention = CrossModalAttention(
            img_dim=img_encoder.feature_dim,
            text_dim=text_encoder.feature_dim,
            hidden_dim=512
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, images, input_ids, attention_mask):
        img_features = self.img_encoder(images)
        text_features = self.text_encoder(input_ids, attention_mask)
        
        fused_features = self.cross_attention(img_features, text_features)
        score = self.classifier(fused_features)
        
        return score