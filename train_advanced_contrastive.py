# train_advanced_contrastive.py

import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
from datetime import datetime

from EEG_Competition.pretrain_dataloader import EEGPretrainDataset, pretrain_collate_fn
from EEG_Competition.eeg_augmentations import EEGAugmentor
from EEG_Competition.advanced_contrastive import EEGFoundationModelAdvanced


class AdvancedContrastiveTrainer:
    """
    Trainer for advanced contrastive learning methods (VICReg/BYOL)
    """

    def __init__(self, model, train_loader, val_loader, optimizer, device, config, augmentor):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.augmentor = augmentor
        self.use_vicreg = config.get('use_vicreg', True)

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_stats = []  # Additional stats (variance, covariance, etc.)
        self.learning_rates = []

        # Best model tracking
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # Experiment directory
        self.experiment_dir = self._create_experiment_dir()

    def _create_experiment_dir(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        method = 'vicreg' if self.use_vicreg else 'byol'
        exp_dir = f"EEG_experiments/advanced_{method}_{timestamp}"
        os.makedirs(exp_dir, exist_ok=True)
        return exp_dir

    def save_config(self):
        config_path = os.path.join(self.experiment_dir, "training_config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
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
            print(f"  ✓ Best model saved with val_loss: {self.best_val_loss:.6f}")

    def train_epoch(self):
        """Train one epoch with multi-view augmentation"""
        self.model.train()
        total_loss = 0.0
        epoch_stats = {'sim': [], 'var': [], 'cov': []} if self.use_vicreg else {}
        num_batches = 0

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, data in enumerate(train_bar):
            data = data.to(self.device)  # (batch, channels, time)

            # Generate two augmented views
            batch_size = data.shape[0]
            view1_list = []
            view2_list = []

            for i in range(batch_size):
                # Get two different augmented views for each sample
                views = self.augmentor.multiview(data[i])
                view1_list.append(views[0])  # First global crop
                view2_list.append(views[1])  # Second global crop

            view1 = torch.stack(view1_list).to(self.device)
            view2 = torch.stack(view2_list).to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(view1, view2, mode='pretrain')
            loss = output['loss']

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Update target network (BYOL only)
            if not self.use_vicreg:
                self.model.update_target_network()

            # Track statistics
            total_loss += loss.item()
            num_batches += 1

            if self.use_vicreg and 'stats' in output:
                stats = output['stats']
                epoch_stats['sim'].append(stats.get('sim_loss', 0))
                epoch_stats['var'].append(stats.get('var_loss', 0))
                epoch_stats['cov'].append(stats.get('cov_loss', 0))

                train_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Sim': f"{stats.get('sim_loss', 0):.4f}",
                    'Var': f"{stats.get('var_loss', 0):.4f}",
                    'Cov': f"{stats.get('cov_loss', 0):.4f}"
                })
            else:
                train_bar.set_postfix({'Loss': f"{loss.item():.4f}"})

        epoch_loss = total_loss / num_batches

        if self.use_vicreg:
            avg_stats = {
                'sim': np.mean(epoch_stats['sim']),
                'var': np.mean(epoch_stats['var']),
                'cov': np.mean(epoch_stats['cov'])
            }
            return epoch_loss, avg_stats

        return epoch_loss, {}

    def validate(self):
        """Validation phase"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for data in val_bar:
                data = data.to(self.device)

                # Generate two views
                batch_size = data.shape[0]
                view1_list = []
                view2_list = []

                for i in range(batch_size):
                    views = self.augmentor.multiview(data[i])
                    view1_list.append(views[0])
                    view2_list.append(views[1])

                view1 = torch.stack(view1_list).to(self.device)
                view2 = torch.stack(view2_list).to(self.device)

                output = self.model(view1, view2, mode='pretrain')
                loss = output['loss']

                total_loss += loss.item()
                num_batches += 1

                val_bar.set_postfix({'Val_Loss': f"{loss.item():.4f}"})

        return total_loss / num_batches

    def train(self, epochs):
        """Main training loop"""
        method = 'VICReg' if self.use_vicreg else 'BYOL'
        print(f"\n🚀 Starting Advanced Contrastive Learning ({method})")
        print(f"📁 Experiment directory: {self.experiment_dir}")
        print(f"📊 Training samples: {len(self.train_loader.dataset)}")
        print(f"📊 Validation samples: {len(self.val_loader.dataset)}")
        print(f"⚙️  Configuration: {json.dumps(self.config, indent=2)}")
        print("-" * 80)

        self.save_config()

        # Cosine scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
            eta_min=1e-6
        )

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Training
            train_loss, train_stats = self.train_epoch()
            self.train_losses.append(train_loss)
            if train_stats:
                self.train_stats.append(train_stats)

            # Validation
            val_loss = self.validate()
            self.val_losses.append(val_loss)

            # Update learning rate
            scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            # Summary
            print(f"\n📊 Epoch {epoch + 1} Summary:")
            print(f"   Train Loss: {train_loss:.6f}")
            if train_stats:
                print(f"   VICReg Components: - Sim: {train_stats['sim']:.4f}, Var: {train_stats['var']:.4f}, Cov: {train_stats['cov']:.4f}")
            print(f"   Val Loss:   {val_loss:.6f}")
            print(f"   Learning Rate: {current_lr:.2e}")

            # Model selection
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch + 1, is_best=True)
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch + 1)

            # Early stopping
            if self.patience_counter >= self.config.get('patience', 15):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        # Final save
        self.save_checkpoint(epochs)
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
        if self.use_vicreg and self.train_stats:
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))

            # Total loss
            axes[0].plot(self.train_losses, label='Train', marker='o')
            axes[0].plot(self.val_losses, label='Val', marker='s')
            axes[0].set_title('Total Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].legend()
            axes[0].grid(True)

            # VICReg components
            sim_losses = [s['sim'] for s in self.train_stats]
            var_losses = [s['var'] for s in self.train_stats]
            cov_losses = [s['cov'] for s in self.train_stats]

            axes[1].plot(sim_losses, label='Invariance', marker='o')
            axes[1].set_title('Invariance Loss')
            axes[1].set_xlabel('Epoch')
            axes[1].legend()
            axes[1].grid(True)

            axes[2].plot(var_losses, label='Variance', marker='o', color='orange')
            axes[2].set_title('Variance Loss')
            axes[2].set_xlabel('Epoch')
            axes[2].legend()
            axes[2].grid(True)

            axes[3].plot(cov_losses, label='Covariance', marker='o', color='green')
            axes[3].set_title('Covariance Loss')
            axes[3].set_xlabel('Epoch')
            axes[3].legend()
            axes[3].grid(True)
        else:
            plt.figure(figsize=(10, 5))
            plt.plot(self.train_losses, label='Train Loss', marker='o')
            plt.plot(self.val_losses, label='Val Loss', marker='s')
            plt.title('Training Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.experiment_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()


# ===================== Main Script =====================

if __name__ == '__main__':
    # Configuration
    config = {
        'batch_size': 4,
        'learning_rate': 0.001,
        'epochs': 5,
        'weight_decay': 1e-4,
        'patience': 15,
        'use_vicreg': True,  # True for VICReg, False for BYOL
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',

        # Augmentation settings
        'global_duration_s': 4.0,
        'local_duration_s': 0.8,
        'n_global': 2,
        'n_local': 4,
    }

    print(f"Using device: {config['device']}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    # Data Loading
    base_path = 'D:/EEGChallenge'
    root_dirs = [os.path.join(base_path, d) for d in os.listdir(base_path)
                 if os.path.isdir(os.path.join(base_path, d)) and d.startswith('R')]

    val_dir = np.random.choice(root_dirs)
    train_dirs = [d for d in root_dirs if d != val_dir]

    print(f"\nTraining directories: {len(train_dirs)}")
    print(f"Validation directory: {val_dir}")

    # Create datasets
    train_dataset = EEGPretrainDataset(train_dirs[:2], tasks=['surroundSupp'])
    val_dataset = EEGPretrainDataset([val_dir], tasks=['surroundSupp'])

    # Create augmentor
    augmentor = EEGAugmentor(
        sr=100,
        global_duration_s=config['global_duration_s'],
        local_duration_s=config['local_duration_s'],
        n_global=config['n_global'],
        n_local=config['n_local']
    )

    # Create data loaders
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

    # Create model
    model = EEGFoundationModelAdvanced(
        n_channels=129,
        patch_size=25,
        d_model=512,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        projection_hidden_dim=2048 if config['use_vicreg'] else 512,
        projection_out_dim=128,
        momentum=0.996,
        use_vicreg=config['use_vicreg']
    ).to(config['device'])

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"   Total: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    # Create trainer
    trainer = AdvancedContrastiveTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=config['device'],
        config=config,
        augmentor=augmentor
    )

    # Start training
    results = trainer.train(config['epochs'])

    print(f"\nTraining completed!")
    print(f"Best validation loss: {results['best_val_loss']:.6f}")
    print(f"Results saved in: {results['experiment_dir']}")