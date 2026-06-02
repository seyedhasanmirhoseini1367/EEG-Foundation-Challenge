# EEG Foundation Model Challenge

A self-supervised EEG foundation model built with a patch-based Transformer encoder-decoder, pretrained via masked signal reconstruction and VICReg/NT-Xent contrastive learning, and fine-tuned on two downstream cognitive neuroscience tasks.

---

## Architecture

```
Raw EEG (channels × time)
        │
   Channel Attention (SE-style)
        │
   Patch Embedding  ←──── Channel Embedding
        │                       │
   Patch-Channel Cross-Attention (PatchChannelFusion)
        │
   Positional Encoding
        │
   Transformer Encoder  ──→  pooled representation
        │                           │
   Transformer Decoder         Task Head
        │                     (fine-tuning)
   Reconstruction Head
   (MAE-style pretraining)
```

- **Patch embedding** — splits each EEG channel into fixed-size patches and projects to `d_model`
- **PatchChannelFusion** — cross-attention between patch tokens (queries) and channel tokens (keys/values), capturing spatial EEG topology
- **Transformer encoder-decoder** — standard MAE setup; decoder reconstructs masked patches during pretraining
- **Contrastive head** — VICReg or NT-Xent applied on projected pooled embeddings from two augmented views

---

## Pretraining

Self-supervised pretraining on the [HBN EEG dataset](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/) (BIDS format, 129-channel EEG at 100 Hz, multiple cognitive tasks per subject).

Two objectives are combined:
1. **Masked signal reconstruction (MAE)** — 60% of patches masked; decoder reconstructs from encoded context
2. **Contrastive learning (VICReg / NT-Xent)** — two augmented global views per sample; projector MLP maps pooled embeddings into contrastive space

### Augmentations (`eeg_augmentations.py`)

| Augmentation | Description |
|---|---|
| Random time shift | Circular shift up to ±0.4 s |
| Channel dropout | Zero-out channels with 8% probability |
| Gaussian noise | σ = 0.1 |
| Amplitude scaling | Uniform scale ∈ [0.9, 1.1] |
| Time masking | Zero-out 10% of time window |
| Multi-crop | 2 global (4 s) + 4 local (0.8 s) views |

---

## Fine-tuning

### Challenge 1 — Reaction Time Prediction

Predict single-trial reaction time (RT) from a 2-second EEG window centered on the stimulus onset (contrastChangeDetection task). Evaluated with **Normalized RMSE (NRMSE)**.

### Challenge 2 — (Cognitive Load / Working Memory)

Fine-tuning on a second cognitive task using windowed EEG epochs and subject-level metadata.

---

## Repository Structure

```
├── Pretrain_Model.py            # Foundation model + VICReg/NT-Xent losses
├── pretrain_dataloader.py       # Dataset for self-supervised pretraining
├── training.py                  # Pretraining loop (VICReg / NT-Xent)
├── eeg_augmentations.py         # EEG-specific augmentations & multi-crop
├── preprocessing.py             # Signal filtering utilities
├── transfer_learning.py         # Helpers for loading pretrained weights
├── advanced_contrastive.py      # BYOL, SwAV, VICReg modules
├── challenge1_FinetuneTrainer.py      # Fine-tuning trainer — RT prediction
├── challenge2_FinetuneTrainer.py      # Fine-tuning trainer — p-factor prediction
├── dataloader_finetune_challenge1.py  # Dataset for Challenge 1 (windowed EEG + RT labels)
├── dataloader_finetune_challenge2.py  # Dataset for Challenge 2 v1 (min/max windows per subject)
└── dataloader_challenge2.py          # Dataset for Challenge 2 v2 (random task sampling per subject)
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

**Pretraining:**
```python
python training.py
```

**Fine-tuning (Challenge 1):**
```python
python challenge1_FinetuneTrainer.py
```

Set `base_path` and `pretrain_checkpoint` in the `__main__` blocks to point to your local data and checkpoint directories.

---

## Key Design Choices

- **VICReg over NT-Xent** — avoids the need for large batch sizes or memory banks; variance and covariance terms prevent representation collapse
- **PatchChannelFusion** — cross-attention explicitly models the relationship between time patches and electrode channels, which is important for EEG where spatial topology matters
- **Frozen encoder fine-tuning** — only the task head is trained by default; full fine-tuning available via `freeze_encoder=False`
