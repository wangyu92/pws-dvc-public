"""Fine-tuning script for PWS-DVC.

Reference: Paper Algorithm 1, lines 7-19 (Fine-tuning procedure)
    for (V, {C_i}) in D_ANetC do
        C = ChooseOne({C_i})
        E', confidence = G(V, C + delta)
        C' = C(V, E')
        E'' = G(V, C')
        {C_j} = {G(V, E_j)} for anchors
        {score_j} = {METEOR(C, C_j)}
        best = argmax_j {score_j}
        L_c = CE(C, C')
        theta_C = theta_C - eta_C * dL_c/dtheta_C
        L_l = MSE(E', E'') + CE(confidence, best)
        theta_G = theta_G - eta_G * dL_l/dtheta_G
    end for
"""

import argparse
import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

from ..models import PWSDVC
from ..data.activitynet_dataset import create_activitynet_dataloader
from ..utils.tokenizer import SimpleTokenizer
from .losses import CaptioningLoss, LocalizationLoss, find_best_anchor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FinetuneTrainer:
    """Trainer for fine-tuning PWS-DVC.

    Implements alternating training of caption localization and
    event captioning modules.

    Args:
        model: PWS-DVC model.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        optimizer_ec: Optimizer for event captioning.
        optimizer_cl: Optimizer for caption localization.
        caption_loss: Captioning loss function.
        localization_loss: Localization loss function.
        tokenizer: Tokenizer for caption decoding.
        device: Training device.
        config: Training configuration.
    """

    def __init__(
        self,
        model: PWSDVC,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer_ec: torch.optim.Optimizer,
        optimizer_cl: torch.optim.Optimizer,
        caption_loss: nn.Module,
        localization_loss: nn.Module,
        tokenizer: SimpleTokenizer,
        device: torch.device,
        config: Dict,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer_ec = optimizer_ec
        self.optimizer_cl = optimizer_cl
        self.caption_loss = caption_loss
        self.localization_loss = localization_loss
        self.tokenizer = tokenizer
        self.device = device
        self.config = config

        # Checkpointing
        self.save_dir = config.get('save_dir', 'checkpoints/finetune')
        os.makedirs(self.save_dir, exist_ok=True)

        # Logging
        self.log_dir = config.get('log_dir', 'logs/finetune')
        if HAS_TENSORBOARD and config.get('use_tensorboard', True):
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None

        # Training state
        self.global_step = 0
        self.best_metric = -float('inf')

        # Anchors
        self.anchors = model.caption_localization.get_all_anchors()

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch with alternating optimization.

        Args:
            epoch: Current epoch number.

        Returns:
            Dictionary of training metrics.
        """
        self.model.train()

        total_caption_loss = 0.0
        total_localization_loss = 0.0
        total_perplexity = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            # Move to device
            video_features = batch['video_features'].to(self.device)
            video_mask = batch['video_mask'].to(self.device)
            caption_tokens = batch['caption_tokens'].to(self.device)
            gt_events = batch['event'].to(self.device)
            caption_texts = batch['caption_texts']

            batch_size = video_features.size(0)

            # ========== Step 1: Train Caption Localization ==========
            # Algorithm 1, line 9: E', confidence = G(V, C + delta)
            # Add small noise to captions for robustness
            cl_outputs = self.model.forward_caption_localization(
                video_features,
                caption_tokens,
                video_mask=video_mask,
            )

            pred_events = cl_outputs['event']
            anchor_logits = cl_outputs['anchor_logits']

            # Algorithm 1, line 10-11: Generate captions and re-localize
            # C' = C(V, E')
            # E'' = G(V, C')
            ec_outputs = self.model.forward_event_captioning(
                video_features,
                pred_events,
                caption_tokens,
                video_mask=video_mask,
            )

            # Generate captions for re-localization
            with torch.no_grad():
                generated, _ = self.model.generate_captions(
                    video_features,
                    pred_events,
                    video_mask=video_mask,
                )

                # Re-localize with generated captions
                cl_outputs_refined = self.model.forward_caption_localization(
                    video_features,
                    generated,
                    video_mask=video_mask,
                )
                refined_events = cl_outputs_refined['event']

            # Algorithm 1, lines 12-14: Find best anchor via METEOR
            target_anchor_indices = []
            for b in range(batch_size):
                best_idx = find_best_anchor(
                    self.model,
                    video_features[b:b+1],
                    self.anchors,
                    caption_texts[b],
                    self.tokenizer,
                    video_mask=video_mask[b:b+1] if video_mask is not None else None,
                )
                target_anchor_indices.append(best_idx)

            target_anchor_indices = torch.tensor(
                target_anchor_indices, dtype=torch.long, device=self.device
            )

            # Algorithm 1, line 17: Localization loss
            # L_l = MSE(E', E'') + CE(confidence, best)
            loc_loss_dict = self.localization_loss(
                pred_events,
                refined_events,
                anchor_logits,
                target_anchor_indices,
            )

            # Update caption localization
            self.optimizer_cl.zero_grad()
            loc_loss_dict['loss'].backward(retain_graph=True)
            grad_clip = self.config.get('grad_clip', 1.0)
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.caption_localization.parameters(),
                    grad_clip
                )
            self.optimizer_cl.step()

            # ========== Step 2: Train Event Captioning ==========
            # Algorithm 1, lines 15-16: Caption loss
            # L_c = CE(C, C')
            cap_loss_dict = self.caption_loss(
                ec_outputs['logits'],
                caption_tokens,
            )

            # Update event captioning
            self.optimizer_ec.zero_grad()
            cap_loss_dict['loss'].backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.event_captioning.parameters(),
                    grad_clip
                )
            self.optimizer_ec.step()

            # Accumulate metrics
            total_caption_loss += cap_loss_dict['loss'].item()
            total_localization_loss += loc_loss_dict['loss'].item()
            total_perplexity += cap_loss_dict['perplexity'].item()
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            pbar.set_postfix({
                'cap_loss': cap_loss_dict['loss'].item(),
                'loc_loss': loc_loss_dict['loss'].item(),
                'ppl': cap_loss_dict['perplexity'].item(),
            })

            # Log to tensorboard
            if self.writer is not None and self.global_step % 50 == 0:
                self.writer.add_scalar(
                    'train/caption_loss',
                    cap_loss_dict['loss'].item(),
                    self.global_step
                )
                self.writer.add_scalar(
                    'train/localization_loss',
                    loc_loss_dict['loss'].item(),
                    self.global_step
                )
                self.writer.add_scalar(
                    'train/perplexity',
                    cap_loss_dict['perplexity'].item(),
                    self.global_step
                )

        return {
            'caption_loss': total_caption_loss / num_batches,
            'localization_loss': total_localization_loss / num_batches,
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

        total_caption_loss = 0.0
        total_localization_loss = 0.0
        total_perplexity = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            video_features = batch['video_features'].to(self.device)
            video_mask = batch['video_mask'].to(self.device)
            caption_tokens = batch['caption_tokens'].to(self.device)
            gt_events = batch['event'].to(self.device)

            # Full forward pass
            outputs = self.model(
                video_features,
                caption_tokens,
                events=gt_events,
                video_mask=video_mask,
                mode='full',
            )

            # Compute losses
            cap_loss = self.caption_loss(
                outputs['captioning']['logits'],
                caption_tokens,
            )

            total_caption_loss += cap_loss['loss'].item()
            total_perplexity += cap_loss['perplexity'].item()
            num_batches += 1

        return {
            'caption_loss': total_caption_loss / num_batches,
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
            'optimizer_ec_state_dict': self.optimizer_ec.state_dict(),
            'optimizer_cl_state_dict': self.optimizer_cl.state_dict(),
            'global_step': self.global_step,
            'best_metric': self.best_metric,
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
        for epoch in range(1, num_epochs + 1):
            logger.info(f'Starting epoch {epoch}/{num_epochs}')

            # Train
            train_metrics = self.train_epoch(epoch)
            logger.info(
                f'Train - Caption Loss: {train_metrics["caption_loss"]:.4f}, '
                f'Localization Loss: {train_metrics["localization_loss"]:.4f}, '
                f'Perplexity: {train_metrics["perplexity"]:.2f}'
            )

            # Validate
            val_metrics = self.validate()
            if val_metrics:
                logger.info(
                    f'Val - Caption Loss: {val_metrics["caption_loss"]:.4f}, '
                    f'Perplexity: {val_metrics["perplexity"]:.2f}'
                )

                # Use negative loss as metric (higher is better)
                metric = -val_metrics['caption_loss']
                is_best = metric > self.best_metric
                if is_best:
                    self.best_metric = metric

                if self.writer is not None:
                    self.writer.add_scalar('val/caption_loss', val_metrics['caption_loss'], epoch)
                    self.writer.add_scalar('val/perplexity', val_metrics['perplexity'], epoch)
            else:
                is_best = True

            # Save checkpoint
            save_every = self.config.get('save_every_epochs', 5)
            if epoch % save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best)

        if self.writer is not None:
            self.writer.close()


def finetune_pws_dvc(config: Dict):
    """Main fine-tuning function.

    Args:
        config: Configuration dictionary.
    """
    # Device
    device = torch.device('cuda' if config.get('cuda', True) and torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    # Load tokenizer
    pretrained_config = config.get('pretrained', {})
    vocab_file = config.get('tokenizer', {}).get('vocab_file')
    if vocab_file and os.path.exists(vocab_file):
        tokenizer = SimpleTokenizer.load(vocab_file)
    else:
        # Create new tokenizer
        tokenizer = SimpleTokenizer(
            vocab_size=config.get('tokenizer', {}).get('vocab_size', 10000),
        )
        # Build from ActivityNet captions
        data_config = config.get('data', {})
        captions_file = data_config.get('captions_file')
        if captions_file and os.path.exists(captions_file):
            import json
            with open(captions_file) as f:
                data = json.load(f)
            captions = []
            for v in data.values():
                captions.extend(v.get('sentences', []))
            tokenizer.build_vocab(captions)

    logger.info(f'Vocabulary size: {len(tokenizer)}')

    # Create data loaders
    data_config = config.get('data', {})
    train_loader = create_activitynet_dataloader(
        features_path=data_config.get('features_dir', 'data/activitynet/c3d_features'),
        captions_file=data_config.get('captions_file', 'data/activitynet/captions/train.json'),
        tokenizer=tokenizer,
        split='train',
        batch_size=config.get('training', {}).get('batch_size', 8),
        max_video_len=config.get('model', {}).get('max_video_len', 500),
        max_caption_len=config.get('model', {}).get('max_caption_len', 50),
        num_workers=data_config.get('num_workers', 4),
    )

    val_loader = None
    val_captions_file = data_config.get('val_captions_file')
    if val_captions_file and os.path.exists(val_captions_file):
        val_loader = create_activitynet_dataloader(
            features_path=data_config.get('features_dir'),
            captions_file=val_captions_file,
            tokenizer=tokenizer,
            split='val',
            batch_size=config.get('training', {}).get('batch_size', 8),
            max_video_len=config.get('model', {}).get('max_video_len', 500),
            max_caption_len=config.get('model', {}).get('max_caption_len', 50),
            num_workers=data_config.get('num_workers', 4),
        )

    # Create model
    model_config = config.get('model', {})
    model = PWSDVC(
        d_model=model_config.get('d_model', 512),
        nhead=model_config.get('nhead', 8),
        num_encoder_layers=model_config.get('num_encoder_layers', 8),
        num_decoder_layers=model_config.get('num_decoder_layers', 8),
        dim_feedforward=model_config.get('dim_feedforward', 2048),
        dropout=model_config.get('dropout', 0.1),
        vocab_size=len(tokenizer),
        feature_dim=config.get('video', {}).get('feature_dim', 4096),
        max_video_len=model_config.get('max_video_len', 500),
        max_caption_len=model_config.get('max_caption_len', 50),
        num_anchors=model_config.get('num_anchors', 15),
        anchor_widths=model_config.get('anchor_widths'),
        anchor_centers=model_config.get('anchor_centers'),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    ).to(device)

    # Load pretrained event captioning if available
    pretrained_checkpoint = pretrained_config.get('checkpoint')
    if pretrained_checkpoint and os.path.exists(pretrained_checkpoint):
        logger.info(f'Loading pretrained event captioning from {pretrained_checkpoint}')
        model.load_pretrained_event_captioning(pretrained_checkpoint)

    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Create optimizers (separate for each module)
    train_config = config.get('training', {})
    lr = train_config.get('learning_rate', 1e-4)

    optimizer_ec = AdamW(
        model.get_event_captioning_params(),
        lr=lr,
        weight_decay=train_config.get('weight_decay', 0.01),
    )

    optimizer_cl = AdamW(
        model.get_caption_localization_params(),
        lr=lr,
        weight_decay=train_config.get('weight_decay', 0.01),
    )

    # Create loss functions
    caption_loss = CaptioningLoss(ignore_index=tokenizer.pad_token_id)
    localization_loss = LocalizationLoss()

    # Create trainer
    save_dir = config.get('checkpoint', {}).get('save_dir', 'checkpoints/finetune')
    os.makedirs(save_dir, exist_ok=True)

    trainer_config = {
        'save_dir': save_dir,
        'log_dir': config.get('logging', {}).get('log_dir', 'logs/finetune'),
        'use_tensorboard': config.get('logging', {}).get('use_tensorboard', True),
        'grad_clip': train_config.get('grad_clip', 1.0),
        'save_every_epochs': config.get('checkpoint', {}).get('save_every_epochs', 5),
    }

    trainer = FinetuneTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer_ec=optimizer_ec,
        optimizer_cl=optimizer_cl,
        caption_loss=caption_loss,
        localization_loss=localization_loss,
        tokenizer=tokenizer,
        device=device,
        config=trainer_config,
    )

    # Train
    trainer.train(train_config.get('max_epochs', 30))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Fine-tune PWS-DVC')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--eval', action='store_true', help='Run evaluation only')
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

    if args.eval:
        # TODO: Implement evaluation
        logger.info('Evaluation mode not yet implemented')
    else:
        # Run fine-tuning
        finetune_pws_dvc(config)


if __name__ == '__main__':
    main()
