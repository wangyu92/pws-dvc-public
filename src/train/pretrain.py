"""Pretraining script for PWS-DVC.

Reference: Paper Algorithm 1, lines 1-6 (Pretrain procedure)
    for (V, {C_i}) in D_MSR-VTT do
        C = ChooseOne({C_i})
        C' = C(V, E^(0.5,1))
        L_c = CrossEntropy(C, C')
        theta_C = theta_C - eta_C * dL_c/dtheta_C
    end for
"""

import argparse
import logging
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

from ..models import PWSDVC
from ..models.event_captioning import EventCaptioningModule
from ..data.msrvtt_dataset import create_msrvtt_dataloader
from ..utils.tokenizer import SimpleTokenizer, create_tokenizer_from_captions
from .losses import CaptioningLoss


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
):
    """Create cosine learning rate schedule with warmup.

    Args:
        optimizer: Optimizer.
        num_warmup_steps: Number of warmup steps.
        num_training_steps: Total training steps.
        min_lr_ratio: Minimum LR as ratio of initial LR.

    Returns:
        Learning rate scheduler.
    """
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


class PretrainTrainer:
    """Trainer for pretraining event captioning module.

    Args:
        model: Event captioning module.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        optimizer: Optimizer.
        scheduler: Learning rate scheduler.
        loss_fn: Loss function.
        device: Training device.
        config: Training configuration.
    """

    def __init__(
        self,
        model: EventCaptioningModule,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler,
        loss_fn: nn.Module,
        device: torch.device,
        config: Dict,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device
        self.config = config

        # Checkpointing
        self.save_dir = config.get('save_dir', 'checkpoints/pretrain')
        os.makedirs(self.save_dir, exist_ok=True)

        # Logging
        self.log_dir = config.get('log_dir', 'logs/pretrain')
        if HAS_TENSORBOARD and config.get('use_tensorboard', True):
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None

        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Dictionary of training metrics.
        """
        self.model.train()
        total_loss = 0.0
        total_perplexity = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # Move to device
            video_features = batch['video_features'].to(self.device)
            video_mask = batch['video_mask'].to(self.device)
            caption_tokens = batch['caption_tokens'].to(self.device)
            events = batch['event'].to(self.device)

            # Forward pass
            outputs = self.model(
                video_features,
                events,
                caption_tokens=caption_tokens,
                video_mask=video_mask,
            )

            # Compute loss
            loss_dict = self.loss_fn(outputs['logits'], caption_tokens)
            loss = loss_dict['loss']

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            grad_clip = self.config.get('grad_clip', 1.0)
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

            self.optimizer.step()
            self.scheduler.step()

            # Accumulate metrics
            total_loss += loss.item()
            total_perplexity += loss_dict['perplexity'].item()
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'ppl': loss_dict['perplexity'].item(),
                'lr': self.scheduler.get_last_lr()[0],
            })

            # Log to tensorboard
            if self.writer is not None and self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar(
                    'train/perplexity',
                    loss_dict['perplexity'].item(),
                    self.global_step
                )
                self.writer.add_scalar(
                    'train/lr',
                    self.scheduler.get_last_lr()[0],
                    self.global_step
                )

        return {
            'loss': total_loss / num_batches,
            'perplexity': total_perplexity / num_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation.

        Returns:
            Dictionary of validation metrics.
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_perplexity = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            video_features = batch['video_features'].to(self.device)
            video_mask = batch['video_mask'].to(self.device)
            caption_tokens = batch['caption_tokens'].to(self.device)
            events = batch['event'].to(self.device)

            outputs = self.model(
                video_features,
                events,
                caption_tokens=caption_tokens,
                video_mask=video_mask,
            )

            loss_dict = self.loss_fn(outputs['logits'], caption_tokens)

            total_loss += loss_dict['loss'].item()
            total_perplexity += loss_dict['perplexity'].item()
            num_batches += 1

        return {
            'loss': total_loss / num_batches,
            'perplexity': total_perplexity / num_batches,
        }

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint.

        Args:
            epoch: Current epoch.
            is_best: Whether this is the best model.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }

        # Save latest
        path = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        logger.info(f'Saved checkpoint to {path}')

        # Save best
        if is_best:
            best_path = os.path.join(self.save_dir, 'best.pt')
            torch.save(checkpoint, best_path)
            logger.info(f'Saved best model to {best_path}')

    def train(self, num_epochs: int):
        """Run full training.

        Args:
            num_epochs: Number of training epochs.
        """
        patience = self.config.get('patience', 10)
        epochs_without_improvement = 0

        for epoch in range(1, num_epochs + 1):
            logger.info(f'Starting epoch {epoch}/{num_epochs}')

            # Train
            train_metrics = self.train_epoch(epoch)
            logger.info(f'Train - Loss: {train_metrics["loss"]:.4f}, '
                       f'Perplexity: {train_metrics["perplexity"]:.2f}')

            # Validate
            val_metrics = self.validate()
            if val_metrics:
                logger.info(f'Val - Loss: {val_metrics["loss"]:.4f}, '
                           f'Perplexity: {val_metrics["perplexity"]:.2f}')

                # Check for improvement
                is_best = val_metrics['loss'] < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics['loss']
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                # Log to tensorboard
                if self.writer is not None:
                    self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
                    self.writer.add_scalar('val/perplexity', val_metrics['perplexity'], epoch)
            else:
                is_best = True  # No validation, save every epoch

            # Save checkpoint
            save_every = self.config.get('save_every_epochs', 5)
            if epoch % save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best)

            # Early stopping
            if epochs_without_improvement >= patience:
                logger.info(f'Early stopping after {patience} epochs without improvement')
                break

        if self.writer is not None:
            self.writer.close()


def pretrain_event_captioning(config: Dict):
    """Main pretraining function.

    Args:
        config: Configuration dictionary.
    """
    # Device
    device = torch.device('cuda' if config.get('cuda', True) and torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    # Create tokenizer
    tokenizer_config = config.get('tokenizer', {})
    tokenizer = SimpleTokenizer(
        vocab_size=tokenizer_config.get('vocab_size', 10000),
    )

    # Build vocabulary from captions if needed
    data_config = config.get('data', {})
    captions_file = data_config.get('captions_file')
    if captions_file and os.path.exists(captions_file):
        import json
        with open(captions_file) as f:
            data = json.load(f)
        captions = []
        if 'sentences' in data:
            captions = [s['caption'] for s in data['sentences']]
        tokenizer.build_vocab(captions)
        logger.info(f'Built vocabulary with {len(tokenizer)} tokens')

    # Save tokenizer
    save_dir = config.get('checkpoint', {}).get('save_dir', 'checkpoints/pretrain')
    os.makedirs(save_dir, exist_ok=True)
    tokenizer.save(os.path.join(save_dir, 'vocab.json'))

    # Create data loaders
    train_loader = create_msrvtt_dataloader(
        features_path=data_config.get('features_dir', 'data/msrvtt/c3d_features'),
        captions_file=captions_file,
        tokenizer=tokenizer,
        split='train',
        batch_size=config.get('training', {}).get('batch_size', 8),
        max_video_len=config.get('model', {}).get('max_video_len', 100),
        max_caption_len=config.get('model', {}).get('max_caption_len', 30),
        augmentation=data_config.get('temporal_augmentation', True),
        augmentation_factor=data_config.get('augmentation_factor', 5),
        num_workers=data_config.get('num_workers', 4),
    )

    val_loader = None
    if data_config.get('val_split'):
        val_loader = create_msrvtt_dataloader(
            features_path=data_config.get('features_dir'),
            captions_file=captions_file,
            tokenizer=tokenizer,
            split='val',
            batch_size=config.get('training', {}).get('batch_size', 8),
            max_video_len=config.get('model', {}).get('max_video_len', 100),
            max_caption_len=config.get('model', {}).get('max_caption_len', 30),
            augmentation=False,
            num_workers=data_config.get('num_workers', 4),
        )

    # Create model
    model_config = config.get('model', {})
    model = EventCaptioningModule(
        d_model=model_config.get('d_model', 512),
        nhead=model_config.get('nhead', 8),
        num_encoder_layers=model_config.get('num_encoder_layers', 8),
        num_decoder_layers=model_config.get('num_decoder_layers', 8),
        dim_feedforward=model_config.get('dim_feedforward', 2048),
        dropout=model_config.get('dropout', 0.1),
        vocab_size=len(tokenizer),
        feature_dim=config.get('video', {}).get('feature_dim', 4096),
        max_video_len=model_config.get('max_video_len', 100),
        max_caption_len=model_config.get('max_caption_len', 30),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    ).to(device)

    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Create optimizer
    train_config = config.get('training', {})
    optimizer = AdamW(
        model.parameters(),
        lr=train_config.get('learning_rate', 5e-4),
        weight_decay=train_config.get('weight_decay', 0.01),
        betas=tuple(train_config.get('betas', [0.9, 0.999])),
        eps=train_config.get('eps', 1e-8),
    )

    # Create scheduler
    num_training_steps = len(train_loader) * train_config.get('max_epochs', 50)
    warmup_steps = train_config.get('warmup_steps', 1000)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )

    # Create loss function
    loss_fn = CaptioningLoss(ignore_index=tokenizer.pad_token_id)

    # Create trainer
    trainer_config = {
        'save_dir': save_dir,
        'log_dir': config.get('logging', {}).get('log_dir', 'logs/pretrain'),
        'use_tensorboard': config.get('logging', {}).get('use_tensorboard', True),
        'grad_clip': train_config.get('grad_clip', 1.0),
        'patience': train_config.get('patience', 10),
        'save_every_epochs': config.get('checkpoint', {}).get('save_every_epochs', 5),
    }

    trainer = PretrainTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        config=trainer_config,
    )

    # Train
    trainer.train(train_config.get('max_epochs', 50))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Pretrain PWS-DVC event captioning module')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()

    # Load config
    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set seed
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Run pretraining
    pretrain_event_captioning(config)


if __name__ == '__main__':
    main()
