# challenge2_FinetuneTrainer.py
# Fine-tuning pipeline for psychopathology (p-factor) prediction

import torch
import torch.nn as nn
import numpy as np
import os
import time
from datetime import datetime
import json
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

from pretraining.Pretrain_Model import EEGFoundationModel
from finetuning.dataloader_finetune_challenge2 import PsychopathologyDataset, psychopathology_collate_fn


class PsychopathologyFinetuneTrainer:
    """
    Fine-tuning trainer for psychopathology dimension prediction task
    Loads pre-trained model and fine-tunes for psychopathology prediction
    """

    def __init__(self, model, train_loader, val_loader, optimizer, device, config, freeze_encoder=True):
        """
        Args:
            model: Pre-trained EEGFoundationModel
            train_loader: DataLoader with windowed EEG data
            val_loader: Validation DataLoader
            optimizer: Optimizer for fine-tuning
            device: 'cuda' or 'cpu'
            config: Fine-tuning configuration dict
            freeze_encoder: If True, only train task head; if False, train entire model
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.freeze_encoder = freeze_encoder

        # Add task head for psychopathology prediction
        target_name = config.get('target_variable', 'externalizing')
        if target_name not in self.model.task_heads:
            self.model.add_task_head(target_name, 'regression', output_dim=1)

        # Freeze encoder if specified
        if freeze_encoder:
            self._freeze_encoder()

        # Loss function for regression
        self.criterion = nn.MSELoss()

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_maes = []
        self.val_maes = []
        self.train_r2s = []
        self.val_r2s = []
        self.train_nrmses = []  # Normalized RMSE
        self.val_nrmses = []  # Normalized RMSE
        self.learning_rates = []

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_nrmse = float('inf')
        self.best_model_state = None
        self.patience_counter = 0

        # Create experiment directory
        self.experiment_dir = self._create_experiment_dir()

    def _freeze_encoder(self):
        """Freeze all parameters except task head"""
        print("Freezing encoder weights - only training task head")
        for name, param in self.model.named_parameters():
            if 'task_heads' not in name:
                param.requires_grad = False

        # Print trainable parameters
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def _create_experiment_dir(self):
        """Create unique experiment directory"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_var = self.config.get('target_variable', 'externalizing')
        exp_dir = f"D:/eegchallenge_results/finetuning_psychopathology_{target_var}_{timestamp}"
        os.makedirs(exp_dir, exist_ok=True)
        return exp_dir

    def save_config(self):
        """Save configuration to JSON"""
        config_path = os.path.join(self.experiment_dir, "finetune_config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_maes': self.train_maes,
            'val_maes': self.val_maes,
            'train_r2s': self.train_r2s,
            'val_r2s': self.val_r2s,
            'train_nrmses': self.train_nrmses,
            'val_nrmses': self.val_nrmses,
            'best_val_loss': self.best_val_loss,
            'best_val_nrmse': self.best_val_nrmse,
            'config': self.config
        }

        checkpoint_path = os.path.join(self.experiment_dir, f"checkpoint_epoch_{epoch:04d}.pt")
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = os.path.join(self.experiment_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f"  Best model saved - Val NRMSE: {self.best_val_nrmse:.4f}, Val Loss: {self.best_val_loss:.6f}")

    def train_epoch(self):
        """Train one epoch"""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        num_batches = 0

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch in train_bar:
            eeg = batch['eeg'].to(self.device)  # (batch, channels, time)
            target = batch['targets']['single'].to(self.device)  # (batch,)

            self.optimizer.zero_grad()

            # Forward pass through model
            target_name = self.config.get('target_variable', 'externalizing')
            output = self.model(eeg, mode='finetune', task_name=target_name)
            prediction = output['prediction'].squeeze(-1)  # (batch,)

            # Calculate loss
            loss = self.criterion(prediction, target)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Accumulate statistics
            total_loss += loss.item()
            all_predictions.extend(prediction.detach().cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            num_batches += 1

            train_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Pred': f"{prediction.mean().item():.3f}",
                'Target': f"{target.mean().item():.3f}"
            })

        # Calculate metrics
        epoch_loss = total_loss / num_batches
        epoch_mae = mean_absolute_error(all_targets, all_predictions)
        epoch_r2 = r2_score(all_targets, all_predictions)
        epoch_rmse = mean_squared_error(all_targets, all_predictions, squared=False)
        epoch_nrmse = epoch_rmse / (np.std(all_targets) + 1e-8)

        return epoch_loss, epoch_mae, epoch_r2, epoch_nrmse

    def validate(self):
        """Validation phase"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        num_batches = 0

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for batch in val_bar:
                eeg = batch['eeg'].to(self.device)
                target = batch['targets']['single'].to(self.device)

                # Forward pass
                target_name = self.config.get('target_variable', 'externalizing')
                output = self.model(eeg, mode='finetune', task_name=target_name)
                prediction = output['prediction'].squeeze(-1)

                # Calculate loss
                loss = self.criterion(prediction, target)

                total_loss += loss.item()
                all_predictions.extend(prediction.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                num_batches += 1

                val_bar.set_postfix({
                    'Val_Loss': f"{loss.item():.4f}",
                    'Pred': f"{prediction.mean().item():.3f}"
                })

        val_loss = total_loss / num_batches
        val_mae = mean_absolute_error(all_targets, all_predictions)
        val_r2 = r2_score(all_targets, all_predictions)
        val_rmse = mean_squared_error(all_targets, all_predictions, squared=False)
        val_nrmse = val_rmse / (np.std(all_targets) + 1e-8)

        return val_loss, val_mae, val_r2, val_nrmse, all_predictions, all_targets

    def train(self, epochs):
        """Main training loop"""
        target_var = self.config.get('target_variable', 'externalizing')
        print(f"\nStarting EEG Model Fine-tuning for {target_var} Prediction")
        print(f"Experiment directory: {self.experiment_dir}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Freeze encoder: {self.freeze_encoder}")
        print(f"Configuration: {json.dumps(self.config, indent=2)}")
        print("-" * 80)

        self.save_config()

        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )

        for epoch in range(epochs):
            start_time = time.time()

            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Training
            train_loss, train_mae, train_r2, train_nrmse = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_maes.append(train_mae)
            self.train_r2s.append(train_r2)
            self.train_nrmses.append(train_nrmse)

            # Validation
            val_loss, val_mae, val_r2, val_nrmse, val_preds, val_targets = self.validate()
            self.val_losses.append(val_loss)
            self.val_maes.append(val_mae)
            self.val_r2s.append(val_r2)
            self.val_nrmses.append(val_nrmse)

            # Update learning rate
            scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            epoch_time = time.time() - start_time

            # Epoch summary
            print(f"\nEpoch {epoch + 1} Summary:")
            print(
                f"   Train Loss: {train_loss:.6f} | MAE: {train_mae:.4f} | R²: {train_r2:.4f} | NRMSE: {train_nrmse:.4f}")
            print(f"   Val Loss:   {val_loss:.6f} | MAE: {val_mae:.4f} | R²: {val_r2:.4f} | NRMSE: {val_nrmse:.4f}")
            print(f"   Learning Rate: {current_lr:.2e}")
            print(f"   Time: {epoch_time:.2f}s")

            # Model selection based on NRMSE
            if val_nrmse < self.best_val_nrmse:
                self.best_val_nrmse = val_nrmse
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.save_checkpoint(epoch + 1, is_best=True)
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # Periodic checkpoint
            if (epoch + 1) % self.config.get('checkpoint_interval', 10) == 0:
                self.save_checkpoint(epoch + 1)
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch + 1)

            # Early stopping
            if self.patience_counter >= self.config.get('patience', 10):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        # Final save
        self.save_checkpoint(len(self.train_losses))
        self._plot_training_curves()
        self._plot_prediction_series(val_preds, val_targets)
        self._plot_prediction_scatter(val_preds, val_targets)

        return self._get_training_summary()

    def _plot_training_curves(self):
        """Plot training curves"""
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Loss
        axes[0].plot(self.train_losses, label='Train Loss', marker='o')
        axes[0].plot(self.val_losses, label='Val Loss', marker='s')
        axes[0].set_title('MSE Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # NRMSE
        axes[1].plot(self.train_nrmses, label='Train NRMSE', marker='o', color='red')
        axes[1].plot(self.val_nrmses, label='Val NRMSE', marker='s', color='darkred')
        axes[1].set_title('Normalized RMSE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('NRMSE')
        axes[1].legend()
        axes[1].grid(True)

        # MAE
        axes[2].plot(self.train_maes, label='Train MAE', marker='o')
        axes[2].plot(self.val_maes, label='Val MAE', marker='s')
        axes[2].set_title('Mean Absolute Error')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('MAE')
        axes[2].legend()
        axes[2].grid(True)

        # R²
        axes[3].plot(self.train_r2s, label='Train R²', marker='o')
        axes[3].plot(self.val_r2s, label='Val R²', marker='s')
        axes[3].set_title('R² Score')
        axes[3].set_xlabel('Epoch')
        axes[3].set_ylabel('R²')
        axes[3].legend()
        axes[3].grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.experiment_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_prediction_series(self, predictions, targets):
        """Plot actual vs predicted as connected lines"""
        target_var = self.config.get('target_variable', 'externalizing')

        plt.figure(figsize=(12, 6))

        # Sort by actual values for better visualization
        sorted_indices = np.argsort(targets)
        sorted_targets = np.array(targets)[sorted_indices]
        sorted_predictions = np.array(predictions)[sorted_indices]

        plt.plot(range(len(sorted_targets)), sorted_targets, 'b-', linewidth=2, label='Actual', alpha=0.8)
        plt.plot(range(len(sorted_predictions)), sorted_predictions, 'r-', linewidth=2, label='Predicted', alpha=0.8)
        plt.fill_between(range(len(sorted_targets)), sorted_targets, sorted_predictions, alpha=0.2, color='gray',
                         label='Error')

        plt.xlabel('Sample Index (sorted by actual value)')
        plt.ylabel(target_var)
        plt.title(f'Actual vs Predicted Values\nMAE: {mean_absolute_error(targets, predictions):.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = os.path.join(self.experiment_dir, "prediction_series.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_prediction_scatter(self, predictions, targets):
        """Plot prediction vs target scatter"""
        target_var = self.config.get('target_variable', 'externalizing')

        plt.figure(figsize=(8, 8))
        plt.scatter(targets, predictions, alpha=0.5)

        # Perfect prediction line
        min_val = min(min(targets), min(predictions))
        max_val = max(max(targets), max(predictions))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')

        plt.xlabel(f'Actual {target_var}')
        plt.ylabel(f'Predicted {target_var}')
        plt.title(f'{target_var} Prediction: Actual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = os.path.join(self.experiment_dir, "prediction_scatter.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _get_training_summary(self):
        """Get training summary"""
        return {
            'best_val_loss': self.best_val_loss,
            'best_val_nrmse': self.best_val_nrmse,
            'final_train_loss': self.train_losses[-1] if self.train_losses else None,
            'final_val_loss': self.val_losses[-1] if self.val_losses else None,
            'final_train_nrmse': self.train_nrmses[-1] if self.train_nrmses else None,
            'final_val_nrmse': self.val_nrmses[-1] if self.val_nrmses else None,
            'experiment_dir': self.experiment_dir,
            'total_epochs': len(self.train_losses)
        }


# ===================== Main Fine-tuning Script =====================

if __name__ == '__main__':
    from utils.splits import find_release_dirs, subject_level_split

    # Configuration
    finetune_config = {
        'batch_size': 64,
        'learning_rate': 0.01,
        'epochs': 100,
        'weight_decay': 1e-4,
        'patience': 30,
        'freeze_encoder': True,
        'window_length_s': 2.0,
        'target_variable': 'externalizing',
        'tasks': None,
        'min_windows_per_subject': 20,
        'max_windows_per_subject': 50,
        'checkpoint_interval': 20,
        'seed': 42,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    torch.manual_seed(finetune_config['seed'])
    np.random.seed(finetune_config['seed'])

    print(f"Using device: {finetune_config['device']}")

    # ============ Load Pre-trained Model ============
    pretrain_checkpoint = "D:/eegchallenge_results/pretraining_vicreg_20251016_113055/best_model.pt"  # Update this path!

    print(f"\nLoading pre-trained model from: {pretrain_checkpoint}")
    checkpoint = torch.load(pretrain_checkpoint, map_location=finetune_config['device'])

    # Create model with same architecture
    model = EEGFoundationModel(
        n_channels=129,
        patch_size=50,
        d_model=128,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.3
    ).to(finetune_config['device'])

    # Load pre-trained weights
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    print("Pre-trained weights loaded successfully!")

    # ============ Create Fine-tuning Datasets ============
    base_path = 'D:/EEGChallenge'
    root_dirs = find_release_dirs(base_path)

    # Split by subject rather than by release directory: a subject never lands on
    # both sides, and the seed makes the split reproducible across runs.
    train_subjects, val_subjects = subject_level_split(
        root_dirs, val_frac=0.2, seed=finetune_config['seed']
    )

    print()
    print(f"Releases: {len(root_dirs)}")
    print(f"Training subjects: {len(train_subjects)}")
    print(f"Validation subjects: {len(val_subjects)}")

    # Create datasets
    train_dataset = PsychopathologyDataset(
        root_dirs,
        window_length_s=finetune_config['window_length_s'],
        tasks=finetune_config['tasks'],
        target_variable=finetune_config['target_variable'],
        min_windows_per_subject=finetune_config['min_windows_per_subject'],
        max_windows_per_subject=finetune_config['max_windows_per_subject'],
        subjects=train_subjects,
        seed=finetune_config['seed']
    )

    val_dataset = PsychopathologyDataset(
        root_dirs,
        window_length_s=finetune_config['window_length_s'],
        tasks=finetune_config['tasks'],
        target_variable=finetune_config['target_variable'],
        min_windows_per_subject=finetune_config['min_windows_per_subject'],
        max_windows_per_subject=finetune_config['max_windows_per_subject'],
        subjects=val_subjects,
        seed=finetune_config['seed']
    )

    print(f"Training windows: {len(train_dataset)}")
    print(f"Validation windows: {len(val_dataset)}")

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=finetune_config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=psychopathology_collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=finetune_config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=psychopathology_collate_fn
    )

    # ============ Create Trainer and Start Fine-tuning ============
    # The trainer's __init__ adds the task head and freezes the encoder, so it
    # must run BEFORE the optimizer is built - otherwise the optimizer captures
    # the (about to be frozen) encoder params and misses the head entirely,
    # making every step() a no-op.
    trainer = PsychopathologyFinetuneTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=None,
        device=finetune_config['device'],
        config=finetune_config,
        freeze_encoder=finetune_config['freeze_encoder']
    )

    # ============ Setup Optimizer ============
    # Now requires_grad is accurate: task head only if frozen, everything if not.
    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    if not params_to_optimize:
        raise RuntimeError("No trainable parameters - optimizer would be a no-op")

    trainer.optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=finetune_config['learning_rate'],
        weight_decay=finetune_config['weight_decay']
    )

    # Start fine-tuning
    results = trainer.train(finetune_config['epochs'])

    print(f"\nFine-tuning completed!")
    print(f"Best validation NRMSE: {results['best_val_nrmse']:.4f}")
    print(f"Best validation loss: {results['best_val_loss']:.6f}")
    print(f"Results saved in: {results['experiment_dir']}")