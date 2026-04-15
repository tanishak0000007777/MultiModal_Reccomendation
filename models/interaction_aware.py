"""
Main Interaction-Aware Ranking Model
"""

import torch
import torch.nn as nn
from models.encoder import ImageEncoder, TextEncoder
from models.fusion_modules import SimpleFusion, AttentionWeightedFusion, CrossModalAttention


class InteractionAwareRanking(nn.Module):
    """Our proposed model with interaction-type-aware fusion"""
    def __init__(self, img_encoder, text_encoder, hidden_dim=512):
        super().__init__()
        
        self.img_encoder = img_encoder
        self.text_encoder = text_encoder
        self.uses_interaction = True
        
        # Three fusion strategies
        self.redundancy_fusion = SimpleFusion(
            img_dim=img_encoder.feature_dim,
            text_dim=text_encoder.feature_dim,
            hidden_dim=hidden_dim
        )
        
        self.uniqueness_fusion = AttentionWeightedFusion(
            img_dim=img_encoder.feature_dim,
            text_dim=text_encoder.feature_dim,
            hidden_dim=hidden_dim
        )
        
        self.synergy_fusion = CrossModalAttention(
            img_dim=img_encoder.feature_dim,
            text_dim=text_encoder.feature_dim,
            hidden_dim=hidden_dim
        )
        
        # Unified classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, images, input_ids, attention_mask, interaction_types):
        """
        Args:
            images: (batch_size, 3, 224, 224)
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            interaction_types: list of strings ['R', 'U', 'S', ...]
        
        Returns:
            (batch_size, 1) - ranking scores
        """
        batch_size = images.size(0)
        device = images.device
        
        # Encode all at once
        img_features = self.img_encoder(images)
        text_features = self.text_encoder(input_ids, attention_mask)
        
        # Separate by interaction type
        r_mask = torch.tensor([t == 'R' for t in interaction_types], device=device)
        u_mask = torch.tensor([t == 'U' for t in interaction_types], device=device)
        s_mask = torch.tensor([t == 'S' for t in interaction_types], device=device)
        
        # Initialize output
        fused_features = torch.zeros(batch_size, 512).to(device)
        
        # Process each type in batch
        if r_mask.any():
            fused_features[r_mask] = self.redundancy_fusion(
                img_features[r_mask], 
                text_features[r_mask]
            )
        
        if u_mask.any():
            fused_features[u_mask] = self.uniqueness_fusion(
                img_features[u_mask], 
                text_features[u_mask]
            )
        
        if s_mask.any():
            fused_features[s_mask] = self.synergy_fusion(
                img_features[s_mask], 
                text_features[s_mask]
            )
        
        # Classify
        scores = self.classifier(fused_features)
        
        return scores