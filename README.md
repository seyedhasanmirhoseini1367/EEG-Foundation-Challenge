# EEG Foundation Model Challenge

A self-supervised EEG foundation model pretrained on unlabeled multi-task EEG data using masked signal reconstruction (MAE) and VICReg contrastive learning, then fine-tuned on two downstream cognitive neuroscience prediction tasks.

---

## Architecture

### Phase 1 — Self-Supervised Pretraining

```
         EEG Recording (129 channels × time)
                       │
              ┌────────┴────────┐
         Augment view 1    Augment view 2        ← EEGAugmentor
              │                 │
    ┌─────────────────────────────────────┐
    │         Shared Encoder              │
    │                                     │
    │   Channel Attention (SE-style)      │
    │            │                        │
    │   Patch Embedding + Channel Embed   │
    │            │                        │
    │   PatchChannelFusion                │
    │   (patch↔channel cross-attention)   │
    │            │                        │
    │   Positional Encoding               │
    │            │                        │
    │   Transformer Encoder               │
    │            │                        │
    │   Mean Pool → z (representation)   │
    └─────────────────────────────────────┘
         │                    │
    Projector MLP        Projector MLP
         │                    │
        z1                   z2
         └────────┬───────────┘
              VICReg Loss                        ← contrastive objective
        (Invariance + Variance + Covariance)

    Also: Transformer Decoder → Reconstruction Head
          MSE on 60% masked patches              ← MAE objective

    Total Loss = λ_recon × MAE + λ_contrast × VICReg
```

### Phase 2 — Fine-tuning

```
    Pretrained Encoder (frozen or unfrozen)
              │
         Mean Pool
              │
         Task Head (MLP)
              │
    ┌─────────────────┐
    │  Challenge 1    │  Reaction Time prediction  →  NRMSE
    │  Challenge 2    │  P-factor prediction       →  NRMSE
    └─────────────────┘
```

---

## Why VICReg?

Standard contrastive methods (SimCLR, NT-Xent) require large batch sizes or memory banks to avoid representation collapse. **VICReg** replaces this with three explicit terms:

| Term | What it enforces |
|---|---|
| **Invariance** | Two views of the same signal → similar representations |
| **Variance** | Each feature dimension stays active (no collapse) |
| **Covariance** | Features are decorrelated (no redundancy) |

This makes training stable on smaller batches — important for EEG data where loading is expensive.

---

## Augmentation Strategy

Multi-crop views per sample (2 global × 4 s + 4 local × 0.8 s):

| Augmentation | Details |
|---|---|
| Random time shift | Circular shift ±0.4 s |
| Channel dropout | Zero channels with p = 0.08 |
| Gaussian noise | σ = 0.1 |
| Amplitude scaling | Scale ∈ [0.9, 1.1] |
| Time masking | Zero 10% of window |

---

## Fine-tuning Tasks

### Challenge 1 — Reaction Time Prediction
Predict single-trial reaction time from a 2 s EEG window locked to stimulus onset (`contrastChangeDetection` task). Metric: **Normalized RMSE**.

### Challenge 2 — Psychopathology (P-factor) Prediction
Predict a subject-level psychopathology dimension score from randomly sampled EEG windows across tasks. Metric: **Normalized RMSE**.

---

## Code Structure

```
Pretraining
├── Pretrain_Model.py              ← model architecture, VICReg/NT-Xent losses
├── pretrain_dataloader.py         ← loads raw BDF/EEGLAB files for SSL
├── training.py                    ← pretraining loop (MAE + VICReg)
├── advanced_contrastive.py        ← alternative: BYOL / SwAV / hybrid VICReg+BYOL
└── train_advanced_contrastive.py  ← trainer for the BYOL/VICReg advanced model

Fine-tuning
├── challenge1_FinetuneTrainer.py      ← trainer: reaction time prediction
├── dataloader_finetune_challenge1.py  ← windowed EEG dataset with RT labels
├── challenge2_FinetuneTrainer.py      ← trainer: p-factor prediction
└── dataloader_finetune_challenge2.py  ← windowed EEG dataset with p-factor labels

Utilities
├── eeg_augmentations.py         ← multi-crop augmentations
├── preprocessing.py             ← bandpass / notch / highpass filters
└── transfer_learning.py         ← load pretrained weights, freeze/unfreeze encoder
```

---

## Requirements

```
torch>=2.0
mne>=1.5
scikit-learn
numpy
scipy
matplotlib
tqdm
```

---

## Quick Start

Run all scripts from the **repo root** so the package imports resolve correctly.

**Pretraining:**
```bash
python -m pretraining.training
```

**Fine-tuning:**
```bash
python -m finetuning.challenge1_FinetuneTrainer   # Challenge 1: reaction time
python -m finetuning.challenge2_FinetuneTrainer   # Challenge 2: p-factor
```

Set `base_path` (data directory) and `pretrain_checkpoint` (path to saved `.pt` file) inside the `__main__` blocks of each script.
