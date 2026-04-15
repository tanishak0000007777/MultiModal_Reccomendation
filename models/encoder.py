"""
Image and Text Encoders
"""

import torch
import torch.nn as nn
from torchvision import models
from transformers import AutoModel


class ImageEncoder(nn.Module):
    def __init__(self, model_name='resnet50', pretrained=True, freeze=False):
        super().__init__()
        
        if model_name == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            self.encoder = nn.Sequential(*list(base_model.children())[:-1])
            self.feature_dim = 2048
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, 3, 224, 224)
        Returns:
            (batch_size, feature_dim)
        """
        features = self.encoder(x)
        features = features.squeeze(-1).squeeze(-1)
        return features


class TextEncoder(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased', freeze=False):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(model_name)
        self.feature_dim = 768
        
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
        Returns:
            (batch_size, 768)
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding