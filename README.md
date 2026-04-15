# PROJECT EXPLANATION - FILE BY FILE

## PROJECT GOAL

We built an Interaction-Aware Multimodal Ranking System for product recommendations.

**Core Innovation:**
Instead of using ONE fusion strategy for all products, we categorize products by how their image and text interact (Redundancy, Uniqueness, Synergy) and use DIFFERENT fusion strategies for each type.

---

## 📂 FILE-BY-FILE BREAKDOWN

### 1. config.py - Configuration Hub

**What it does:**
- Central configuration file for the entire project  
- Stores all hyperparameters and paths in one place  

**Key settings:**

TARGET_DATASET_SIZE = 10000
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
IMG_ENCODER = "resnet50"
TEXT_ENCODER = "distilbert"


**Why important:**
- Easy to modify hyperparameters without touching code  
- Ensures consistency across all files  
- Professional coding practice  

**What we'll say in evaluation:**

> "We centralized all configurations in config.py for easy experimentation. This allows us to quickly adjust batch sizes, learning rates, or model architectures without modifying the core code."

---

### 2. preprocess.py - Data Cleaning Pipeline

**What it does:**
- Takes raw Amazon product CSV and cleans it  
- Filters out invalid samples (missing images, broken links, bad text)  
- Normalizes ratings from 1–5 scale to 0–1 scale  
- Splits data into train (70%), validation (15%), test (15%)  

**Key functions:**

build_dataset()

Filters products by:
Image exists and is valid
Text length >= 10 characters
Rating is valid (not 0 or NaN)
Normalizes rating: rating/5.0

split_dataset()

Splits into train/val/test
Uses stratified split (random_state=42 for reproducibility)

**Output:**

data/processed/train_raw.csv
data/processed/val_raw.csv
data/processed/test_raw.csv


**What we'll say:**

> "We built a robust preprocessing pipeline that filters 10,000 valid products from the raw dataset. We verify image integrity, clean text, normalize ratings to 0-1 range, and create reproducible train/val/test splits with 70/15/15 ratio."

---

### 3. interaction.py - The Core Innovation

**What it does:**

This is our main contribution!  
Categorizes each product into:

- R (Redundancy)  
- U (Uniqueness)  
- S (Synergy)  

Uses CLIP to predict quality from image and text separately.

**How categorization works:**
1. Get vision prediction: CLIP predicts quality from image only  
2. Get text prediction: CLIP predicts quality from text only  
3. Get ground truth: Actual rating from users  

4. Categorize:
   - Both correct → R  
   - One correct → U  
   - Both wrong → S  

**Key functions:**


predict_quality_from_image()
Uses CLIP to compare image with:
"high quality"
"low quality"
Returns score (0–1)

predict_quality_from_text()
Uses CLIP for text comparison
Returns score (0–1)

categorize_interaction()
Combines predictions with ground truth
Returns 'R', 'U', or 'S'


**What we'll say:**

> "This is our key innovation. We use CLIP, a state-of-the-art vision-language model, to obtain unimodal predictions. By comparing how well each modality predicts the ground truth, we scientifically categorize products into three interaction types: Redundancy, Uniqueness, and Synergy."

**Expected distribution:**
- R: 40–50%  
- U: 30–40%  
- S: 20–30%  

---

### 4. image_downloader.py - Data Collection

**What it does:**
- Downloads product images from URLs  
- Handles broken links  
- Skips duplicates  
- Validates image files  

**Features:**
- tqdm progress bar  
- Timeout handling  
- Content-type verification  
- Resume support  

**What we'll say:**

> "We downloaded 10,000+ product images with robust error handling and validation to ensure a clean multimodal dataset."

---

### 5. models/encoder.py - Feature Extractors

**ImageEncoder:**
- ResNet50 (ImageNet pretrained)  
- Input: (batch, 3, 224, 224)  
- Output: (batch, 2048)  

**TextEncoder:**
- DistilBERT pretrained  
- Output: (batch, 768)  
- Uses CLS token  

**Why:**
- Transfer learning → better performance  
- No need to train from scratch  

**What we'll say:**

> "We use transfer learning with ResNet50 and DistilBERT to extract high-quality features."

---

### 6. models/fusion_modules.py - Fusion Strategies

- **SimpleFusion (R)** → Concatenate → MLP  
- **AttentionWeightedFusion (U)** → Learn weights → emphasize important modality  
- **CrossModalAttention (S)** → Multi-head attention between image & text  

**What we'll say:**

> "We design three fusion strategies tailored for different interaction types."

---

### 7. models/baseline.py - Baselines

**Models:**
- Early Fusion  
- Late Fusion  
- Attention Fusion  

**Limitation:**
- Same fusion for ALL products ❌  

**What we'll say:**

> "These baselines represent standard industry approaches."

---

### 8. models/interaction_aware.py - OUR MODEL

**Architecture:**

if type == 'R': SimpleFusion
if type == 'U': AttentionWeightedFusion
if type == 'S': CrossModalAttention


**Why better:**
- Adaptive  
- Efficient  
- Context-aware  

---

### 9. utils/dataset.py - Data Loader

**Handles:**
- Image loading + transforms  
- Text tokenization  
- Batching  

**Output:**

{
image,
input_ids,
attention_mask,
label,
interaction_type
}


---

### 10. utils/metrics.py - Evaluation

**Metrics:**
- NDCG@K  
- MRR  
- Precision@K  
- Recall@K  

**What we'll say:**

> "We use ranking metrics instead of accuracy to reflect real recommendation performance."

---

### 11. src/train.py - Training Loop

**Features:**
- MSE Loss  
- AdamW optimizer  
- LR Scheduler  
- Early stopping  
- Checkpoint saving  

**Smart handling:**

if model.uses_interaction:
forward(..., interaction)
else:
forward(...)


---

### 12. src/evaluate.py - Evaluation

**Computes:**
- Overall metrics  
- Per-type metrics (R/U/S)  

**Insight:**

Our model performs best on Synergy cases  

---

### 13. main.py - Full Pipeline

**Steps:**
1. Preprocessing  
   - Clean + split + label  

2. Data Loading  

3. Train Baselines  
   - Early / Late / Attention  

4. Train Our Model  

5. Evaluation  

6. Analysis  

**Smart feature:**
- Skips steps if already done  
- Uses checkpoints  

---




---

## 🏆 FINAL OUTPUT

- Comparison table  
- JSON metrics  
- Performance improvements  
