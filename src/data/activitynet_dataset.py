"""ActivityNet Captions Dataset for PWS-DVC fine-tuning.

Reference: Paper Section IV.A.1
    "For dense video captioning, we use the ActivityNet Captions dataset,
    which comprises 20K untrimmed videos capturing various human activities.
    On average, videos have a duration of 120 seconds and contain an
    average of 3.7 events."
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .video_features import VideoFeatureLoader
from ..utils.tokenizer import SimpleTokenizer


class ActivityNetCaptionsDataset(Dataset):
    """ActivityNet Captions Dataset for dense video captioning.

    Used for fine-tuning PWS-DVC.

    Args:
        features_path: Path to pre-extracted video features.
        captions_file: Path to caption annotations JSON file.
        tokenizer: Tokenizer for caption encoding.
        split: Dataset split ('train', 'val_1', 'val_2', 'test').
        max_video_len: Maximum video sequence length.
        max_caption_len: Maximum caption length.
        feature_dim: Video feature dimension.
        return_all_captions: If True, return all captions for a video.
    """

    def __init__(
        self,
        features_path: str,
        captions_file: str,
        tokenizer: SimpleTokenizer,
        split: str = 'train',
        max_video_len: int = 500,
        max_caption_len: int = 50,
        feature_dim: int = 4096,
        return_all_captions: bool = False,
    ):
        self.features_path = features_path
        self.captions_file = captions_file
        self.tokenizer = tokenizer
        self.split = split
        self.max_video_len = max_video_len
        self.max_caption_len = max_caption_len
        self.feature_dim = feature_dim
        self.return_all_captions = return_all_captions

        # Load video features
        self.feature_loader = VideoFeatureLoader(
            features_path,
            feature_dim=feature_dim,
            max_len=max_video_len,
        )

        # Load annotations
        self.samples, self.video_annotations = self._load_annotations()

    def _load_annotations(self) -> Tuple[List[Dict], Dict]:
        """Load annotations from JSON file.

        Expected format (ActivityNet Captions):
        {
            "video_id": {
                "duration": float,
                "timestamps": [[start, end], ...],
                "sentences": ["caption1", "caption2", ...]
            },
            ...
        }

        Returns:
            Tuple of:
            - List of sample dictionaries
            - Dictionary of video annotations
        """
        samples = []
        video_annotations = {}

        with open(self.captions_file, 'r') as f:
            data = json.load(f)

        for video_id, annotation in data.items():
            duration = annotation.get('duration', 1.0)
            timestamps = annotation.get('timestamps', [])
            sentences = annotation.get('sentences', [])

            # Store full annotation
            video_annotations[video_id] = {
                'duration': duration,
                'timestamps': timestamps,
                'sentences': sentences,
            }

            # Create samples (one per caption for training)
            for i, (timestamp, sentence) in enumerate(zip(timestamps, sentences)):
                start, end = timestamp

                # Normalize to [0, 1]
                if duration > 0:
                    start_norm = start / duration
                    end_norm = end / duration
                else:
                    start_norm = 0.0
                    end_norm = 1.0

                # Clamp to valid range
                start_norm = max(0.0, min(1.0, start_norm))
                end_norm = max(0.0, min(1.0, end_norm))

                # Convert to center/width format
                center = (start_norm + end_norm) / 2
                width = end_norm - start_norm

                samples.append({
                    'video_id': video_id,
                    'caption': sentence,
                    'event': (center, width),
                    'timestamp': timestamp,
                    'duration': duration,
                    'event_idx': i,
                })

        return samples, video_annotations

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary containing:
            - 'video_features': Video features tensor
            - 'video_mask': Video padding mask
            - 'caption_tokens': Caption token IDs
            - 'caption_mask': Caption padding mask
            - 'event': Event specification (center, width)
            - Additional metadata
        """
        sample = self.samples[idx]
        video_id = sample['video_id']
        caption = sample['caption']
        event = sample['event']

        # Load video features
        features, video_len = self.feature_loader.load(video_id)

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

        result = {
            'video_features': torch.tensor(features, dtype=torch.float32),
            'video_mask': torch.tensor(video_mask, dtype=torch.bool),
            'caption_tokens': torch.tensor(caption_tokens, dtype=torch.long),
            'caption_mask': torch.tensor(caption_mask, dtype=torch.bool),
            'event': torch.tensor(event, dtype=torch.float32),
            'video_id': video_id,
            'caption_text': caption,
            'duration': sample['duration'],
        }

        # Optionally return all captions for evaluation
        if self.return_all_captions:
            all_data = self.video_annotations[video_id]
            result['all_captions'] = all_data['sentences']
            result['all_timestamps'] = all_data['timestamps']

        return result

    def get_video_annotations(self, video_id: str) -> Dict:
        """Get all annotations for a video.

        Args:
            video_id: Video identifier.

        Returns:
            Dictionary with duration, timestamps, and sentences.
        """
        return self.video_annotations.get(video_id, {})

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate function for DataLoader.

        Args:
            batch: List of sample dictionaries.

        Returns:
            Batched dictionary.
        """
        result = {
            'video_features': torch.stack([s['video_features'] for s in batch]),
            'video_mask': torch.stack([s['video_mask'] for s in batch]),
            'caption_tokens': torch.stack([s['caption_tokens'] for s in batch]),
            'caption_mask': torch.stack([s['caption_mask'] for s in batch]),
            'event': torch.stack([s['event'] for s in batch]),
            'video_ids': [s['video_id'] for s in batch],
            'caption_texts': [s['caption_text'] for s in batch],
            'durations': [s['duration'] for s in batch],
        }

        # Include all captions if present
        if 'all_captions' in batch[0]:
            result['all_captions'] = [s['all_captions'] for s in batch]
            result['all_timestamps'] = [s['all_timestamps'] for s in batch]

        return result


class ActivityNetEvaluationDataset(Dataset):
    """ActivityNet Captions Dataset for evaluation.

    Returns complete video annotations for evaluation.

    Args:
        features_path: Path to pre-extracted video features.
        captions_file: Path to caption annotations JSON file.
        max_video_len: Maximum video sequence length.
        feature_dim: Video feature dimension.
    """

    def __init__(
        self,
        features_path: str,
        captions_file: str,
        max_video_len: int = 500,
        feature_dim: int = 4096,
    ):
        self.features_path = features_path
        self.max_video_len = max_video_len
        self.feature_dim = feature_dim

        # Load video features
        self.feature_loader = VideoFeatureLoader(
            features_path,
            feature_dim=feature_dim,
            max_len=max_video_len,
        )

        # Load annotations
        with open(captions_file, 'r') as f:
            self.annotations = json.load(f)

        self.video_ids = list(self.annotations.keys())

    def __len__(self) -> int:
        return len(self.video_ids)

    def __getitem__(self, idx: int) -> Dict:
        """Get a video sample with all annotations.

        Args:
            idx: Video index.

        Returns:
            Dictionary with video features and all ground truth annotations.
        """
        video_id = self.video_ids[idx]
        annotation = self.annotations[video_id]

        # Load features
        features, video_len = self.feature_loader.load(video_id)

        # Video mask
        video_mask = np.zeros(self.max_video_len, dtype=bool)
        video_mask[video_len:] = True

        return {
            'video_features': torch.tensor(features, dtype=torch.float32),
            'video_mask': torch.tensor(video_mask, dtype=torch.bool),
            'video_id': video_id,
            'duration': annotation.get('duration', 1.0),
            'gt_timestamps': annotation.get('timestamps', []),
            'gt_captions': annotation.get('sentences', []),
        }


def create_activitynet_dataloader(
    features_path: str,
    captions_file: str,
    tokenizer: SimpleTokenizer,
    split: str = 'train',
    batch_size: int = 8,
    max_video_len: int = 500,
    max_caption_len: int = 50,
    return_all_captions: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    """Create ActivityNet Captions DataLoader.

    Args:
        features_path: Path to video features.
        captions_file: Path to captions JSON.
        tokenizer: Tokenizer instance.
        split: Dataset split.
        batch_size: Batch size.
        max_video_len: Maximum video length.
        max_caption_len: Maximum caption length.
        return_all_captions: Whether to return all captions.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory.

    Returns:
        DataLoader instance.
    """
    from torch.utils.data import DataLoader

    dataset = ActivityNetCaptionsDataset(
        features_path=features_path,
        captions_file=captions_file,
        tokenizer=tokenizer,
        split=split,
        max_video_len=max_video_len,
        max_caption_len=max_caption_len,
        return_all_captions=return_all_captions,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ActivityNetCaptionsDataset.collate_fn,
    )
