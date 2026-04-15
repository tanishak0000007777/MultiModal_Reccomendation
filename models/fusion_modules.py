"""
Different Fusion Strategies for R/U/S
"""

import torch
import torch.nn as nn


class SimpleFusion(nn.Module):
    """Simple concatenation + MLP for Redundancy"""
    def __init__(self, img_dim=2048, text_dim=768, hidden_dim=512):
        super().__init__()
        
        self.fusion = nn.Sequential(
            nn.Linear(img_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, img_features, text_features):
        combined = torch.cat([img_features, text_features], dim=1)
        fused = self.fusion(combined)
        return fused


class AttentionWeightedFusion(nn.Module):
    """Attention-based weighting for Uniqueness"""
    def __init__(self, img_dim=2048, text_dim=768, hidden_dim=512):
        super().__init__()
        
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
    
    def forward(self, img_features, text_features):
        img_proj = self.img_proj(img_features)
        text_proj = self.text_proj(text_features)
        
        img_attn = self.attention(img_proj)
        text_attn = self.attention(text_proj)
        
        attn_weights = torch.softmax(
            torch.cat([img_attn, text_attn], dim=1), 
            dim=1
        )
        
        fused = attn_weights[:, 0:1] * img_proj + attn_weights[:, 1:2] * text_proj
        return fused


class CrossModalAttention(nn.Module):
    """Cross-modal attention for Synergy"""
    def __init__(self, img_dim=2048, text_dim=768, hidden_dim=512, num_heads=8):
        super().__init__()
        
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        self.cross_attn_img_to_text = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.cross_attn_text_to_img = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
    
    def forward(self, img_features, text_features):
        img_proj = self.img_proj(img_features).unsqueeze(1)
        text_proj = self.text_proj(text_features).unsqueeze(1)
        
        img_attended, _ = self.cross_attn_img_to_text(
            query=img_proj, key=text_proj, value=text_proj
        )
        
        text_attended, _ = self.cross_attn_text_to_img(
            query=text_proj, key=img_proj, value=img_proj
        )
        
        img_attended = img_attended.squeeze(1)
        text_attended = text_attended.squeeze(1)
        
        combined = torch.cat([img_attended, text_attended], dim=1)
        fused = self.fusion(combined)
        
        return fused