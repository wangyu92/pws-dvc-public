# PWS-DVC Implementation Plan

## Overview
Implementation of "PWS-DVC: Enhancing Weakly Supervised Dense Video Captioning With Pretraining Approach"

**Paper**: IEEE Access, 2023
**Authors**: Wangyu Choi, Jiasi Chen, Jongwon Yoon

## Implementation Phases

### Phase 1: Core Components ⬜
Basic building blocks used throughout the model.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| Positional Encoding | `src/models/components/positional_encoding.py` | ⬜ | ⬜ | Eq. 1 |
| Transformer Encoder | `src/models/components/transformer_encoder.py` | ⬜ | ⬜ | Eq. 2-6 |
| Attention Pooling | `src/models/components/attention_pooling.py` | ⬜ | ⬜ | Eq. 7-8 |

### Phase 2: Caption Localization Module ⬜
Section III.B - Localizes temporal regions for given captions.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| Video Encoder | `src/models/caption_localization.py` | ⬜ | ⬜ | Transformer + PE |
| Caption Encoder | `src/models/caption_localization.py` | ⬜ | ⬜ | Transformer + PE |
| Feature Fusion | `src/models/caption_localization.py` | ⬜ | ⬜ | Attention pooling |
| Anchor Classification | `src/models/caption_localization.py` | ⬜ | ⬜ | Eq. 9-10 |
| Delta Regression | `src/models/caption_localization.py` | ⬜ | ⬜ | Eq. 11 |

### Phase 3: Event Captioning Module ⬜
Section III.C - Generates captions for given events.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| Event Masking | `src/models/event_captioning.py` | ⬜ | ⬜ | Eq. 12 |
| Visual Encoder | `src/models/event_captioning.py` | ⬜ | ⬜ | Transformer encoder |
| Cross-Attention Decoder | `src/models/event_captioning.py` | ⬜ | ⬜ | Eq. 13-14 |
| Caption Generator | `src/models/event_captioning.py` | ⬜ | ⬜ | Linear + Softmax |

### Phase 4: Full Model Integration ⬜
Combine modules into complete PWS-DVC system.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| PWS-DVC Model | `src/models/pws_dvc.py` | ⬜ | ⬜ | Full pipeline |
| Inference Pipeline | `src/models/pws_dvc.py` | ⬜ | ⬜ | Section III.E |

### Phase 5: Data Loading ⬜
Dataset implementations for training and evaluation.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| MSR-VTT Dataset | `src/data/msrvtt_dataset.py` | ⬜ | ⬜ | 10K videos, 200K pairs |
| ActivityNet Dataset | `src/data/activitynet_dataset.py` | ⬜ | ⬜ | 20K videos |
| C3D Feature Loader | `src/data/video_features.py` | ⬜ | ⬜ | Pre-extracted features |
| Temporal Augmentation | `src/data/augmentation.py` | ⬜ | ⬜ | 200K → 1M samples |

### Phase 6: Training Pipeline ⬜
Algorithm 1 implementation.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| Pretrain Script | `src/train/pretrain.py` | ⬜ | ⬜ | Lines 1-6 |
| Finetune Script | `src/train/finetune.py` | ⬜ | ⬜ | Lines 7-19 |
| Loss Functions | `src/train/losses.py` | ⬜ | ⬜ | Eq. 15-16 |
| LR Scheduler | `src/train/scheduler.py` | ⬜ | ⬜ | Cosine warmup |

### Phase 7: Evaluation ⬜
Metrics and evaluation scripts.

| Component | File | Status | Tests | Notes |
|-----------|------|--------|-------|-------|
| METEOR | `src/utils/metrics.py` | ⬜ | ⬜ | pycocoevalcap |
| CIDEr | `src/utils/metrics.py` | ⬜ | ⬜ | pycocoevalcap |
| BLEU | `src/utils/metrics.py` | ⬜ | ⬜ | pycocoevalcap |
| SODA | `src/utils/metrics.py` | ⬜ | ⬜ | Custom impl |
| Temporal IoU | `src/utils/metrics.py` | ⬜ | ⬜ | Localization eval |

## Configuration Files

### configs/pretrain.yaml
```yaml
# Model
model:
  d_model: 512
  nhead: 8
  num_layers: 8
  dim_feedforward: 2048
  dropout: 0.1
  vocab_size: 10000  # To be determined from dataset

# Training
training:
  batch_size: 8
  learning_rate: 5e-4
  weight_decay: 0.01
  warmup_steps: 1000
  max_epochs: 50
  grad_clip: 1.0

# Data
data:
  dataset: msrvtt
  features_path: data/msrvtt/c3d_features
  captions_path: data/msrvtt/captions
  max_video_len: 100
  max_caption_len: 30

# Checkpointing
checkpoint:
  save_dir: checkpoints/pretrain
  save_every: 5
```

### configs/finetune.yaml
```yaml
# Model
model:
  d_model: 512
  nhead: 8
  num_layers: 8
  dim_feedforward: 2048
  dropout: 0.1
  num_anchors: 15

# Training
training:
  batch_size: 8
  learning_rate: 1e-4
  weight_decay: 0.01
  max_epochs: 30
  grad_clip: 1.0

# Data
data:
  dataset: activitynet_captions
  features_path: data/activitynet/c3d_features
  captions_path: data/activitynet/captions
  max_video_len: 500
  max_caption_len: 50

# Pretrained
pretrained:
  checkpoint: checkpoints/pretrain/best.pt

# Checkpointing
checkpoint:
  save_dir: checkpoints/finetune
  save_every: 5
```

## Target Metrics (Table 1)

| Metric | Target Value |
|--------|-------------|
| METEOR | 8.22 |
| CIDEr | 28.91 |
| ROUGE | 13.80 |
| BLEU@1 | 12.92 |
| BLEU@2 | 6.38 |
| BLEU@3 | 3.11 |
| BLEU@4 | 1.87 |
| SODA_c | 5.45 |

## Localization Metrics (Table 2)

| tIoU | Target Recall |
|------|---------------|
| 0.1 | 70.01 |
| 0.3 | 51.94 |
| 0.5 | 27.70 |

## Notes

### Key Implementation Details
1. **Anchor Selection**: Use METEOR score to select best anchor (Eq. 10)
2. **Alternating Training**: Train EC and CL modules alternately
3. **Temporal Augmentation**: Augment MSR-VTT from 200K to 1M samples
4. **Event Representation**: (center, width) normalized to [0, 1]

### Paper Clarifications Needed
- [ ] Exact vocabulary size used
- [ ] Specific temporal augmentation strategy
- [ ] Anchor definition details (predefined widths/centers)

### Dependencies
- C3D features should be pre-extracted
- NLTK data for METEOR evaluation
- pycocoevalcap for metrics

---

## Progress Log

### [Date]
- Started implementation
- Created project structure

---

**Legend**:
- ⬜ Not started
- 🟡 In progress  
- ✅ Completed
- ❌ Blocked
