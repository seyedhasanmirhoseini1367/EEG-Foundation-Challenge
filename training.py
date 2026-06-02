# training.py

import torch
import torch.nn as nn
import numpy as np
import os
import time
from datetime import datetime
import json
import warnings
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.distributed as dist

warnings.filterwarnings('ignore')

from EEG_Competition.pretrain_dataloader import EEGPretrainDataset, pretrain_collate_fn
from EEG_Competition.Pretrain_Model import EEGFoundationModel, MultiTaskPretrainLoss, Projector, VICRegProjector
from EEG_Competition.eeg_augmentations import EEGAugmentor


class EEGFoundationTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer, criterion, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.config = config

        # Projector for contrastive (use lightweight Projector by default)
        proj_dim = config.get('proj_dim', 1024)
        # self.projector = Projector(in_dim=self.model.d_model, hidden_dim=max(256, proj_dim*2), out_dim=proj_dim).to(self.device)
        # If you prefer VICRegProjector (deeper + BN), swap above with VICRegProjector
        self.projector = VICRegProjector(in_dim=self.model.d_model, hidden_dim=2048, out_dim=proj_dim).to(self.device)

        # Augmentor (used to produce two global views per sample)
        self.augmentor = EEGAugmentor(sr=config.get('sr', 100),
                                      local_aug_prob=config.get('local_aug_prob', 0.8),
                                      global_duration_s=config.get('global_duration_s', 4.0),
                                      local_duration_s=config.get('local_duration_s', 0.8),
                                      n_global=2, n_local=4,
                                      max_time_jitter_s=config.get('max_time_jitter_s', 0.4),
                                      channel_dropout_prob=config.get('channel_dropout_prob', 0.08),
                                      noise_std=config.get('noise_std', 0.1))

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_recon_losses = []
        self.train_contrast_losses = []
        self.val_recon_losses = []
        self.val_contrast_losses = []
        self.vicreg_history = []  # Track VICReg components
        self.learning_rates = []

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0

        # Create experiment directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        method = 'vicreg' if config.get('use_vicreg', False) else 'ntxent'
        self.experiment_dir = f"D:/eegchallenge_results/pretraining_{method}_{timestamp}"
        os.makedirs(self.experiment_dir, exist_ok=True)

    def save_config(self):
        config_path = os.path.join(self.experiment_dir, "training_config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'projector_state_dict': self.projector.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        checkpoint_path = os.path.join(self.experiment_dir, f"checkpoint_epoch_{epoch:04d}.pt")
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = os.path.join(self.experiment_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f"  Best model saved with val_loss: {self.best_val_loss:.6f}")

    def _generate_random_mask(self, n_patches, mask_ratio=0.6):
        """Generate random mask for MAE (shared across batch for simplicity)."""
        n_mask = int(round(n_patches * mask_ratio))
        if n_mask == 0:
            return torch.zeros(n_patches, dtype=torch.bool, device=self.device)
        indices = torch.randperm(n_patches, device=self.device)
        mask = torch.zeros(n_patches, dtype=torch.bool, device=self.device)
        mask[indices[:n_mask]] = True
        return mask

    def _make_views_batch(self, batch):
        """
        Given a batch tensor (B, C, T), produce two augmented batches
        batch_view1 and batch_view2 of shape (B, C, T'). We use augmentor.multiview
        and pick the first two global views for each sample.
        """
        B = batch.shape[0]
        views1 = []
        views2 = []
        for i in range(B):
            sample = batch[i].cpu()
            vs = self.augmentor.multiview(sample)
            # ensure we have at least two global views; augmentor configured with n_global=2
            g1 = vs[0]
            g2 = vs[1]
            views1.append(g1.unsqueeze(0))
            views2.append(g2.unsqueeze(0))
        batch_view1 = torch.cat(views1, dim=0).to(self.device)
        batch_view2 = torch.cat(views2, dim=0).to(self.device)
        return batch_view1, batch_view2

    def train_epoch(self):
        """Train one epoch (uses augmentations + projector + reconstruction mask)."""
        self.model.train()
        self.projector.train()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_contrast_loss = 0.0
        num_batches = 0

        vicreg_stats = {'sim': [], 'var': [], 'cov': []}

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, data in enumerate(train_bar):
            # data: (B, C, T)
            data = data.to(self.device)
            B = data.shape[0]

            # create two augmented global views per-sample
            view1, view2 = self._make_views_batch(data)

            self.optimizer.zero_grad()

            # forward pass on both views (view1 used for reconstruction)
            output1 = self.model(view1, mode='pretrain')
            output2 = self.model(view2, mode='pretrain')

            # n_patches comes from model (consistent with patch_embed padding)
            n_patches = output1.get('n_patches')
            if n_patches is None:
                # fallback
                seq_len = view1.shape[-1]
                n_patches = seq_len // self.model.patch_size

            # generate mask (shared for the batch here; can be made per-sample)
            mask = self._generate_random_mask(n_patches, mask_ratio=self.config.get('mask_ratio', 0.6))

            # reconstruction loss computed from output1 (we do conservative MAE-style masking: encoder sees full input)
            recon_loss = self.criterion.reconstruction_loss(
                original=view1,  # original unmasked view used for loss
                reconstructed=output1['reconstructed'],
                mask=mask,
                n_patches=n_patches,
                patch_size=self.model.patch_size
            )

            # Project pooled embeddings before contrastive
            pooled1 = output1['pooled']  # (B, d_model)
            pooled2 = output2['pooled']
            z1 = self.projector(pooled1)  # (B, proj_dim)
            z2 = self.projector(pooled2)

            # contrastive loss
            if self.criterion.use_vicreg:
                contrast_loss, contrast_stats = self.criterion.contrastive_loss_vicreg(z1, z2)
            else:
                contrast_loss, _ = self.criterion.contrastive_loss_ntxent(z1, z2)

            total_batch_loss = self.criterion.recon_w * recon_loss + self.criterion.contrast_w * contrast_loss

            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # accumulate
            total_loss += total_batch_loss.item()
            total_recon_loss += recon_loss.item()
            total_contrast_loss += contrast_loss.item()
            num_batches += 1

            if self.criterion.use_vicreg and contrast_stats:
                vicreg_stats['sim'].append(contrast_stats.get('sim_loss', 0))
                vicreg_stats['var'].append(contrast_stats.get('var_loss', 0))
                vicreg_stats['cov'].append(contrast_stats.get('cov_loss', 0))
                train_bar.set_postfix({
                    'Loss': f"{total_batch_loss.item():.4f}",
                    'Recon': f"{recon_loss.item():.4f}",
                    'Sim': f"{contrast_stats.get('sim_loss', 0):.4f}",
                    'Var': f"{contrast_stats.get('var_loss', 0):.4f}",
                    'Cov': f"{contrast_stats.get('cov_loss', 0):.4f}"
                })
            else:
                train_bar.set_postfix({
                    'Loss': f"{total_batch_loss.item():.4f}",
                    'Recon': f"{recon_loss.item():.4f}",
                    'Contrast': f"{contrast_loss.item():.4f}"
                })

        epoch_loss = total_loss / max(1, num_batches)
        epoch_recon_loss = total_recon_loss / max(1, num_batches)
        epoch_contrast_loss = total_contrast_loss / max(1, num_batches)

        if vicreg_stats['sim']:
            vicreg_epoch_stats = {
                'sim': float(np.mean(vicreg_stats['sim'])),
                'var': float(np.mean(vicreg_stats['var'])),
                'cov': float(np.mean(vicreg_stats['cov']))
            }
            return epoch_loss, epoch_recon_loss, epoch_contrast_loss, vicreg_epoch_stats

        return epoch_loss, epoch_recon_loss, epoch_contrast_loss, {}

    def validate(self):
        """Validation phase uses same augmentation strategy to produce stable contrastive eval."""
        self.model.eval()
        self.projector.eval()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_contrast_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for data in val_bar:
                data = data.to(self.device)
                view1, view2 = self._make_views_batch(data)
                output1 = self.model(view1, mode='pretrain')
                output2 = self.model(view2, mode='pretrain')

                n_patches = output1.get('n_patches')
                if n_patches is None:
                    seq_len = view1.shape[-1]
                    n_patches = seq_len // self.model.patch_size

                mask = self._generate_random_mask(n_patches, mask_ratio=self.config.get('mask_ratio', 0.6))

                recon_loss = self.criterion.reconstruction_loss(
                    original=view1,
                    reconstructed=output1['reconstructed'],
                    mask=mask,
                    n_patches=n_patches,
                    patch_size=self.model.patch_size
                )

                pooled1 = output1['pooled']
                pooled2 = output2['pooled']
                z1 = self.projector(pooled1)
                z2 = self.projector(pooled2)

                if self.criterion.use_vicreg:
                    contrast_loss, contrast_stats = self.criterion.contrastive_loss_vicreg(z1, z2)
                else:
                    contrast_loss, _ = self.criterion.contrastive_loss_ntxent(z1, z2)

                total_batch_loss = self.criterion.recon_w * recon_loss + self.criterion.contrast_w * contrast_loss

                total_loss += total_batch_loss.item()
                total_recon_loss += recon_loss.item()
                total_contrast_loss += contrast_loss.item()
                num_batches += 1

                val_bar.set_postfix({
                    'Val_Loss': f"{total_batch_loss.item():.4f}",
                    'Recon': f"{recon_loss.item():.4f}"
                })

        val_loss = total_loss / max(1, num_batches)
        val_recon_loss = total_recon_loss / max(1, num_batches)
        val_contrast_loss = total_contrast_loss / max(1, num_batches)

        return val_loss, val_recon_loss, val_contrast_loss

    def train(self, epochs):
        """Main training loop"""
        method = 'VICReg' if self.config.get('use_vicreg', False) else 'NT-Xent'
        print(f"\nStarting EEG Foundation Model Pre-training with {method}")
        print(f"Experiment directory: {self.experiment_dir}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print("-" * 80)

        self.save_config()

        # optimizer might include projector parameters too (recommended)
        # if you want separate LR or weight decay you can create param groups
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )

        for epoch in range(epochs):
            start_time = time.time()

            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            result = self.train_epoch()
            if len(result) == 4:
                train_loss, train_recon, train_contrast, vicreg_stats = result
                self.vicreg_history.append(vicreg_stats)
            else:
                train_loss, train_recon, train_contrast = result
                vicreg_stats = {}

            self.train_losses.append(train_loss)
            self.train_recon_losses.append(train_recon)
            self.train_contrast_losses.append(train_contrast)

            val_loss, val_recon, val_contrast = self.validate()
            self.val_losses.append(val_loss)
            self.val_recon_losses.append(val_recon)
            self.val_contrast_losses.append(val_contrast)

            scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            epoch_time = time.time() - start_time

            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"   Train Loss: {train_loss:.6f} (Recon: {train_recon:.6f}, Contrast: {train_contrast:.6f})")
            if vicreg_stats:
                print(
                    f"   VICReg: Sim={vicreg_stats['sim']:.4f}, Var={vicreg_stats['var']:.4f}, Cov={vicreg_stats['cov']:.4f}")
            print(f"   Val Loss:   {val_loss:.6f} (Recon: {val_recon:.6f}, Contrast: {val_contrast:.6f})")
            print(f"   Learning Rate: {current_lr:.2e}")
            print(f"   Time: {epoch_time:.2f}s")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.save_checkpoint(epoch + 1, is_best=True)
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            if (epoch + 1) % self.config.get('checkpoint_interval', 10) == 0:
                self.save_checkpoint(epoch + 1)

            if self.patience_counter >= self.config.get('patience', 15):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        self.save_checkpoint(len(self.train_losses))
        self._plot_training_curves()

        return {
            'best_val_loss': self.best_val_loss,
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'experiment_dir': self.experiment_dir,
            'total_epochs': len(self.train_losses)
        }

    def _plot_training_curves(self):
        """Plot training curves"""
        if self.vicreg_history:
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))

            axes[0, 0].plot(self.train_losses, label='Train', marker='o')
            axes[0, 0].plot(self.val_losses, label='Val', marker='s')
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)

            axes[0, 1].plot(self.train_recon_losses, label='Train', marker='o')
            axes[0, 1].plot(self.val_recon_losses, label='Val', marker='s')
            axes[0, 1].set_title('Reconstruction Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)

            axes[0, 2].plot(self.train_contrast_losses, label='Train', marker='o')
            axes[0, 2].plot(self.val_contrast_losses, label='Val', marker='s')
            axes[0, 2].set_title('Contrastive Loss')
            axes[0, 2].legend()
            axes[0, 2].grid(True)

            sim = [v['sim'] for v in self.vicreg_history]
            var = [v['var'] for v in self.vicreg_history]
            cov = [v['cov'] for v in self.vicreg_history]

            axes[1, 0].plot(sim, marker='o')
            axes[1, 0].set_title('VICReg: Invariance (Similarity)')
            axes[1, 0].grid(True)

            axes[1, 1].plot(var, marker='o')
            axes[1, 1].set_title('VICReg: Variance')
            axes[1, 1].grid(True)

            axes[1, 2].plot(cov, marker='o')
            axes[1, 2].set_title('VICReg: Covariance')
            axes[1, 2].grid(True)

            plt.tight_layout()
        else:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].plot(self.train_losses, label='Train', marker='o')
            axes[0].plot(self.val_losses, label='Val', marker='s')
            axes[0].set_title('Total Loss')
            axes[0].legend()
            axes[0].grid(True)

            axes[1].plot(self.train_recon_losses, label='Train', marker='o')
            axes[1].plot(self.val_recon_losses, label='Val', marker='s')
            axes[1].set_title('Reconstruction Loss')
            axes[1].legend()
            axes[1].grid(True)

            axes[2].plot(self.train_contrast_losses, label='Train', marker='o')
            axes[2].plot(self.val_contrast_losses, label='Val', marker='s')
            axes[2].set_title('Contrastive Loss')
            axes[2].legend()
            axes[2].grid(True)

            plt.tight_layout()

        plot_path = os.path.join(self.experiment_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()


# ===================== Main Execution =====================
if __name__ == '__main__':
    config = {
        'batch_size': 16,
        'learning_rate': 0.001,
        'epochs': 10,
        'weight_decay': 1e-4,
        'patience': 15,
        'reconstruction_weight': 0.5,
        'contrastive_weight': 1.5,
        'mask_ratio': 0.6,
        'use_vicreg': True,
        'proj_dim': 512,
        'local_aug_prob': 0.8,
        'checkpoint_interval': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    print(f"Using device: {config['device']}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    base_path = 'D:/EEGChallenge'
    root_dirs = [os.path.join(base_path, d) for d in os.listdir(base_path)
                 if os.path.isdir(os.path.join(base_path, d)) and d.startswith('R')]

    val_dir = np.random.choice(root_dirs)
    train_dirs = [d for d in root_dirs if d != val_dir]

    train_dataset = EEGPretrainDataset(train_dirs, tasks=['surroundSupp'])
    val_dataset = EEGPretrainDataset([val_dir], tasks=['surroundSupp'])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=pretrain_collate_fn,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=pretrain_collate_fn,
        num_workers=0,
        pin_memory=False
    )

    model = EEGFoundationModel(
        n_channels=129,
        patch_size=50,
        d_model=128,
        n_heads=8,
        n_encoder_layers=2,
        n_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.3
    ).to(config['device'])

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"   Total: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")

    criterion = MultiTaskPretrainLoss(
        reconstruction_weight=config['reconstruction_weight'],
        contrastive_weight=config['contrastive_weight'],
        use_vicreg=config['use_vicreg']
    )

    # TEMP: Create temp trainer to access projector params (for optimizer)
    temp_trainer = EEGFoundationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=None,  # Placeholder - will override
        criterion=criterion,
        device=config['device'],
        config=config
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(temp_trainer.projector.parameters()),  # Full params
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    trainer = EEGFoundationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=config['device'],
        config=config
    )

    results = trainer.train(config['epochs'])

    print(f"\nTraining completed!")
    print(f"Best validation loss: {results['best_val_loss']:.6f}")
    print(f"Results saved in: {results['experiment_dir']}")
