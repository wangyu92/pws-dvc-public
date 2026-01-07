"""MSR-VTT Dataset for PWS-DVC pretraining.

Reference: Paper Section IV.A.1
    "The MSR-VTT dataset is used to pretrain the event captioning module.
    This comprehensive video benchmark dataset contains 10,000 web video
    clips, each accompanied by 20 annotations written by humans.
    A total of 200,000 clip-sentence pairings were used as samples for
    pretraining. Additionally, we employ temporal augmentation techniques
    to increase the number of samples from 200K to 1M."
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .video_features import VideoFeatureLoader
from .augmentation import TemporalAugmentation, create_full_video_event
from ..utils.tokenizer import SimpleTokenizer


class MSRVTTDataset(Dataset):
    """MSR-VTT Dataset for video-clip captioning.

    Used for pretraining the event captioning module.

    Args:
        features_path: Path to pre-extracted video features.
        captions_file: Path to caption annotations JSON file.
        tokenizer: Tokenizer for caption encoding.
        split: Dataset split ('train', 'val', 'test').
        max_video_len: Maximum video sequence length.
        max_caption_len: Maximum caption length.
        feature_dim: Video feature dimension.
        augmentation: Whether to apply temporal augmentation.
        augmentation_factor: Number of augmented samples per original.
    """

    def __init__(
        self,
        features_path: str,
        captions_file: str,
        tokenizer: SimpleTokenizer,
        split: str = 'train',
        max_video_len: int = 100,
        max_caption_len: int = 30,
        feature_dim: int = 4096,
        augmentation: bool = False,
        augmentation_factor: int = 5,
    ):
        self.features_path = features_path
        self.captions_file = captions_file
        self.tokenizer = tokenizer
        self.split = split
        self.max_video_len = max_video_len
        self.max_caption_len = max_caption_len
        self.feature_dim = feature_dim
        self.augmentation = augmentation
        self.augmentation_factor = augmentation_factor

        # Load video features
        self.feature_loader = VideoFeatureLoader(
            features_path,
            feature_dim=feature_dim,
            max_len=max_video_len,
        )

        # Load annotations
        self.samples = self._load_annotations()

        # Temporal augmentation
        if augmentation:
            self.augmentor = TemporalAugmentation(
                augmentation_factor=augmentation_factor
            )
        else:
            self.augmentor = None

    def _load_annotations(self) -> List[Dict]:
        """Load annotations from JSON file.

        Expected format (MSR-VTT videodatainfo.json):
        {
            "videos": [{"video_id": "video0", "split": "train", ...}, ...],
            "sentences": [{"video_id": "video0", "caption": "...", "sen_id": 0}, ...]
        }

        Returns:
            List of sample dictionaries.
        """
        samples = []

        with open(self.captions_file, 'r') as f:
            data = json.load(f)

        # Get video IDs for this split
        if 'videos' in data:
            video_ids = {
                v['video_id'] for v in data['videos']
                if v.get('split', self.split) == self.split
            }
        else:
            video_ids = None

        # Collect samples
        if 'sentences' in data:
            for sent in data['sentences']:
                video_id = sent['video_id']
                if video_ids is None or video_id in video_ids:
                    samples.append({
                        'video_id': video_id,
                        'caption': sent['caption'],
                        'sen_id': sent.get('sen_id', 0),
                    })
        elif isinstance(data, dict):
            # Alternative format: {video_id: [captions]}
            for video_id, captions in data.items():
                if isinstance(captions, list):
                    for i, caption in enumerate(captions):
                        samples.append({
                            'video_id': video_id,
                            'caption': caption if isinstance(caption, str) else caption.get('caption', ''),
                            'sen_id': i,
                        })

        return samples

    def __len__(self) -> int:
        base_len = len(self.samples)
        if self.augmentation and self.split == 'train':
            return base_len * self.augmentation_factor
        return base_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary containing:
            - 'video_features': Video features tensor (max_video_len, feature_dim)
            - 'video_mask': Video padding mask (max_video_len,)
            - 'caption_tokens': Caption token IDs (max_caption_len,)
            - 'caption_mask': Caption padding mask (max_caption_len,)
            - 'event': Event specification (2,) - always (0.5, 1.0) for full video
        """
        # Handle augmentation indexing
        if self.augmentation and self.split == 'train':
            base_idx = idx // self.augmentation_factor
            aug_idx = idx % self.augmentation_factor
        else:
            base_idx = idx
            aug_idx = 0

        sample = self.samples[base_idx]
        video_id = sample['video_id']
        caption = sample['caption']

        # Load video features
        features, video_len = self.feature_loader.load(video_id)

        # Apply augmentation if enabled and not first index
        if self.augmentor is not None and aug_idx > 0:
            features, _ = self.augmentor.augment(features)
            video_len = len(features)
            # Ensure proper padding
            if len(features) < self.max_video_len:
                pad_len = self.max_video_len - len(features)
                padding = np.zeros((pad_len, self.feature_dim))
                features = np.concatenate([features, padding], axis=0)
            elif len(features) > self.max_video_len:
                features = features[:self.max_video_len]
                video_len = self.max_video_len

        # Create video mask
        video_mask = np.zeros(self.max_video_len, dtype=bool)
        video_mask[video_len:] = True

        # Encode caption
        caption_tokens = self.tokenizer.encode(
            caption,
            add_special_tokens=True,
            max_length=self.max_caption_len,
            padding=True,
            truncation=True,
        )

        # Create caption mask
        caption_mask = np.array(caption_tokens) == self.tokenizer.pad_token_id

        # Event covers entire video for pretraining
        event = create_full_video_event()

        return {
            'video_features': torch.tensor(features, dtype=torch.float32),
            'video_mask': torch.tensor(video_mask, dtype=torch.bool),
            'caption_tokens': torch.tensor(caption_tokens, dtype=torch.long),
            'caption_mask': torch.tensor(caption_mask, dtype=torch.bool),
            'event': torch.tensor(event, dtype=torch.float32),
            'video_id': video_id,
            'caption_text': caption,
        }

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer)

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate function for DataLoader.

        Args:
            batch: List of sample dictionaries.

        Returns:
            Batched dictionary.
        """
        return {
            'video_features': torch.stack([s['video_features'] for s in batch]),
            'video_mask': torch.stack([s['video_mask'] for s in batch]),
            'caption_tokens': torch.stack([s['caption_tokens'] for s in batch]),
            'caption_mask': torch.stack([s['caption_mask'] for s in batch]),
            'event': torch.stack([s['event'] for s in batch]),
            'video_ids': [s['video_id'] for s in batch],
            'caption_texts': [s['caption_text'] for s in batch],
        }


def create_msrvtt_dataloader(
    features_path: str,
    captions_file: str,
    tokenizer: SimpleTokenizer,
    split: str = 'train',
    batch_size: int = 8,
    max_video_len: int = 100,
    max_caption_len: int = 30,
    augmentation: bool = False,
    augmentation_factor: int = 5,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    """Create MSR-VTT DataLoader.

    Args:
        features_path: Path to video features.
        captions_file: Path to captions JSON.
        tokenizer: Tokenizer instance.
        split: Dataset split.
        batch_size: Batch size.
        max_video_len: Maximum video length.
        max_caption_len: Maximum caption length.
        augmentation: Whether to apply augmentation.
        augmentation_factor: Augmentation factor.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory.

    Returns:
        DataLoader instance.
    """
    from torch.utils.data import DataLoader

    dataset = MSRVTTDataset(
        features_path=features_path,
        captions_file=captions_file,
        tokenizer=tokenizer,
        split=split,
        max_video_len=max_video_len,
        max_caption_len=max_caption_len,
        augmentation=augmentation and split == 'train',
        augmentation_factor=augmentation_factor,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=MSRVTTDataset.collate_fn,
    )
