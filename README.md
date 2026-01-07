# PWS-DVC: Weakly Supervised Dense Video Captioning with Pretraining

Official PyTorch implementation of the paper **"PWS-DVC: Enhancing Weakly Supervised Dense Video Captioning With Pretraining Approach"** (IEEE Access, 2023).

## Overview

PWS-DVC addresses the weakly supervised dense video captioning task by leveraging a pretraining approach. The model consists of two main modules:

- **Caption Localization Module (CLM)**: Localizes temporal regions in videos given text captions
- **Event Captioning Module (ECM)**: Generates captions for given temporal events

The key insight is to pretrain the Event Captioning Module on large-scale video-clip datasets (MSR-VTT) before fine-tuning on dense video captioning datasets (ActivityNet Captions).

## Architecture

```
Video Features (C3D) ──┬──► Caption Localization Module ──► Event Proposals
                       │           ▲
                       │           │ (captions)
                       │           │
                       └──► Event Captioning Module ──────► Generated Captions
```

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA >= 11.0 (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/wangyu92/pws-dvc-public.git
cd pws-dvc-public

# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (for evaluation)
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### Docker

```bash
# Build Docker image
docker build -t pws-dvc .

# Run with Docker Compose
docker-compose up
```

## Project Structure

```
pws-dvc-public/
├── configs/
│   ├── pretrain.yaml          # Pretraining configuration
│   └── finetune.yaml          # Fine-tuning configuration
├── src/
│   ├── data/
│   │   ├── activitynet_dataset.py  # ActivityNet Captions dataset
│   │   ├── msrvtt_dataset.py       # MSR-VTT dataset
│   │   ├── video_features.py       # C3D feature loader
│   │   └── augmentation.py         # Temporal augmentation
│   ├── models/
│   │   ├── pws_dvc.py              # Full PWS-DVC model
│   │   ├── caption_localization.py # Caption Localization Module
│   │   ├── event_captioning.py     # Event Captioning Module
│   │   └── components/
│   │       ├── positional_encoding.py
│   │       ├── transformer_encoder.py
│   │       └── attention_pooling.py
│   ├── train/
│   │   ├── pretrain.py             # Pretraining script
│   │   ├── finetune.py             # Fine-tuning script
│   │   └── losses.py               # Loss functions
│   └── utils/
│       ├── metrics.py              # Evaluation metrics
│       └── tokenizer.py            # Text tokenizer
├── tests/
│   ├── conftest.py
│   └── test_models.py
├── docs/
│   └── implementation_plan.md
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Data Preparation

### MSR-VTT (Pretraining)

1. Download MSR-VTT dataset from [official website](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/)
2. Extract C3D features (fc6 layer, 4096-dim)
3. Place features in `data/msrvtt/c3d_features/`
4. Place captions in `data/msrvtt/train_val_videodatainfo.json`

### ActivityNet Captions (Fine-tuning)

1. Download ActivityNet Captions from [official website](http://activity-net.org/challenges/2017/captioning.html)
2. Extract C3D features
3. Place features in `data/activitynet/c3d_features/`
4. Place captions in `data/activitynet/captions/`

### Directory Structure

```
data/
├── msrvtt/
│   ├── c3d_features/
│   │   ├── video0.npy
│   │   ├── video1.npy
│   │   └── ...
│   └── train_val_videodatainfo.json
└── activitynet/
    ├── c3d_features/
    │   ├── v_xxxxx.npy
    │   └── ...
    └── captions/
        ├── train.json
        └── val_1.json
```

## Usage

### Pretraining

Pretrain the Event Captioning Module on MSR-VTT:

```bash
python -m src.train.pretrain --config configs/pretrain.yaml
```

Key hyperparameters:
- Learning rate: 5e-4
- Batch size: 8
- Epochs: 50
- Warmup steps: 1000

### Fine-tuning

Fine-tune the full model on ActivityNet Captions:

```bash
python -m src.train.finetune --config configs/finetune.yaml
```

Key hyperparameters:
- Learning rate: 1e-4
- Batch size: 8
- Epochs: 30
- Alternating training between CLM and ECM

### Inference

```python
from src.models.pws_dvc import PWSDVC
import torch

# Load model
model = PWSDVC(
    d_model=512,
    nhead=8,
    num_encoder_layers=8,
    num_decoder_layers=8,
    vocab_size=10000
)
model.load_state_dict(torch.load('checkpoints/finetune/best.pt'))
model.eval()

# Run inference
video_features = torch.randn(1, 100, 4096)  # (batch, frames, feature_dim)
results = model.inference(
    video_features,
    num_anchors=15,
    tiou_threshold=0.5,
    max_events=10
)

# Results contain events and captions
for event, caption in zip(results[0]['events'], results[0]['captions']):
    print(f"Event: {event}, Caption: {caption}")
```

## Model Configuration

| Parameter | Pretrain | Fine-tune |
|-----------|----------|-----------|
| d_model | 512 | 512 |
| nhead | 8 | 8 |
| num_encoder_layers | 8 | 8 |
| num_decoder_layers | 8 | 8 |
| dim_feedforward | 2048 | 2048 |
| dropout | 0.1 | 0.1 |
| max_video_len | 100 | 500 |
| max_caption_len | 30 | 50 |

## Evaluation Metrics

### Captioning Metrics (Target)

| Metric | Value |
|--------|-------|
| METEOR | 8.22 |
| CIDEr | 28.91 |
| ROUGE | 13.80 |
| BLEU@1 | 12.92 |
| BLEU@2 | 6.38 |
| BLEU@3 | 3.11 |
| BLEU@4 | 1.87 |
| SODA_c | 5.45 |

### Localization Metrics (Target Recall)

| tIoU | Recall |
|------|--------|
| 0.1 | 70.01 |
| 0.3 | 51.94 |
| 0.5 | 27.70 |

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{choi2023pws,
  title={PWS-DVC: Enhancing Weakly Supervised Dense Video Captioning With Pretraining Approach},
  author={Choi, Wangyu and Chen, Jiasi and Yoon, Jongwon},
  journal={IEEE Access},
  year={2023},
  publisher={IEEE}
}
```

## License

This project is released under the MIT License.

## Acknowledgements

- [ActivityNet Captions](http://activity-net.org/challenges/2017/captioning.html)
- [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/)
- [pycocoevalcap](https://github.com/tylin/coco-caption)
