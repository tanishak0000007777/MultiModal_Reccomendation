"""
Configuration file for Interaction-Aware Ranking System
"""

# Dataset Configuration
RAW_DATA_PATH = "data/raw/amazon_products.csv"
IMAGE_DIR = "data/raw/images"
PROCESSED_DIR = "data/processed"
CATEGORIZED_DIR = "data/categorized"

# Model Configuration
IMG_ENCODER = "resnet50"  # or "vit"
TEXT_ENCODER = "distilbert-base-uncased"
HIDDEN_DIM = 512
IMG_DIM = 2048  # ResNet50 output
TEXT_DIM = 768  # BERT output

# Training Configuration
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 3
WEIGHT_DECAY = 1e-5

# Data Configuration
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
MAX_TEXT_LENGTH = 128
IMAGE_SIZE = 224
TARGET_DATASET_SIZE = 10000  # Target 10K samples

# Evaluation Configuration
K_VALUES = [5, 10, 20]  # For NDCG@K, Precision@K, etc.

# Device
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"