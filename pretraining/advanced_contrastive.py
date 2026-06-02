# advanced_contrastive.py
# State-of-the-art contrastive learning combining:
# 1. BYOL (Bootstrap Your Own Latent) - no negative pairs needed
# 2. SwAV (Swapped Assignment between Views) - clustering approach
# 3. VICReg (Variance-Invariance-Covariance Regularization)
# 4. Multi-crop strategy from SwAV

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


# ==================== Advanced Projectors ====================

class BYOLProjector(nn.Module):
    """
    BYOL-style projector: online network and target network
    Target network is EMA (Exponential Moving Average) of online network
    """

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

        self.predictor = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x, return_projection_only=False):
        projection = self.projector(x)
        if return_projection_only:
            return projection
        prediction = self.predictor(projection)
        return prediction, projection


class VICRegProjector(nn.Module):
    """
    VICReg-style projector with expander architecture
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.projector(x)


# ==================== Advanced Loss Functions ====================

class BYOLLoss(nn.Module):
    """
    BYOL: Bootstrap Your Own Latent (NeurIPS 2020)
    Advantages:
    - No negative pairs needed (more memory efficient)
    - Asymmetric architecture prevents collapse
    - Often more stable than SimCLR
    """

    def __init__(self):
        super().__init__()

    def forward(self, p1, z2, p2, z1):
        """
        p1, p2: predictions from online network
        z1, z2: projections from target network (stop gradient)
        """
        # Normalize
        p1 = F.normalize(p1, dim=-1, p=2)
        p2 = F.normalize(p2, dim=-1, p=2)
        z1 = F.normalize(z1, dim=-1, p=2)
        z2 = F.normalize(z2, dim=-1, p=2)

        # Symmetric loss
        loss = 2 - 2 * (p1 * z2.detach()).sum(dim=-1).mean() \
               - 2 * (p2 * z1.detach()).sum(dim=-1).mean()

        return loss / 2


class VICRegLoss(nn.Module):
    """
    VICReg: Variance-Invariance-Covariance Regularization (ICLR 2022)
    Advantages:
    - Explicit control over three key properties
    - No negative pairs, no momentum encoder
    - Very stable training
    - State-of-the-art performance
    """

    def __init__(self, sim_weight=25.0, var_weight=25.0, cov_weight=1.0, eps=1e-4):
        super().__init__()
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.eps = eps

    def forward(self, z1, z2):
        """
        z1, z2: embeddings from two views (batch, dim)
        """
        batch_size = z1.shape[0]
        dim = z1.shape[1]

        # 1. INVARIANCE: representations should be similar for different views
        sim_loss = F.mse_loss(z1, z2)

        # 2. VARIANCE: prevent collapse by maintaining variance
        std_z1 = torch.sqrt(z1.var(dim=0) + self.eps)
        std_z2 = torch.sqrt(z2.var(dim=0) + self.eps)
        var_loss = torch.mean(F.relu(1 - std_z1)) + torch.mean(F.relu(1 - std_z2))

        # 3. COVARIANCE: decorrelate features (prevent redundancy)
        z1 = z1 - z1.mean(dim=0)
        z2 = z2 - z2.mean(dim=0)

        cov_z1 = (z1.T @ z1) / (batch_size - 1)
        cov_z2 = (z2.T @ z2) / (batch_size - 1)

        # Off-diagonal elements should be zero
        cov_loss = self._off_diagonal(cov_z1).pow(2).sum() / dim + \
                   self._off_diagonal(cov_z2).pow(2).sum() / dim

        # Combine losses
        loss = self.sim_weight * sim_loss + \
               self.var_weight * var_loss + \
               self.cov_weight * cov_loss

        return loss, {
            'sim_loss': sim_loss.item(),
            'var_loss': var_loss.item(),
            'cov_loss': cov_loss.item()
        }

    def _off_diagonal(self, x):
        """Return off-diagonal elements of a square matrix"""
        n = x.shape[0]
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class SwAVLoss(nn.Module):
    """
    SwAV: Swapped Assignment between Views (NeurIPS 2020)
    Advantages:
    - Clustering-based approach
    - Works well with multi-crop strategy
    - No explicit negatives
    """

    def __init__(self, n_prototypes=3000, temperature=0.1, sinkhorn_iterations=3, epsilon=0.05):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.temperature = temperature
        self.sinkhorn_iterations = sinkhorn_iterations
        self.epsilon = epsilon

    def forward(self, z1, z2, prototypes):
        """
        z1, z2: embeddings (batch, dim)
        prototypes: learnable prototypes (n_prototypes, dim)
        """
        # Compute codes (soft assignments)
        with torch.no_grad():
            q1 = self._sinkhorn(z1, prototypes)
            q2 = self._sinkhorn(z2, prototypes)

        # Compute predictions
        p1 = F.softmax(z1 @ prototypes.T / self.temperature, dim=1)
        p2 = F.softmax(z2 @ prototypes.T / self.temperature, dim=1)

        # SwAV loss: predict q2 from z1, and q1 from z2
        loss = -0.5 * (torch.mean(torch.sum(q2 * torch.log(p1), dim=1)) +
                       torch.mean(torch.sum(q1 * torch.log(p2), dim=1)))

        return loss

    def _sinkhorn(self, z, prototypes):
        """Sinkhorn-Knopp algorithm for optimal transport"""
        z = F.normalize(z, dim=1, p=2)
        prototypes = F.normalize(prototypes, dim=1, p=2)

        Q = torch.exp(z @ prototypes.T / self.epsilon).T
        Q /= Q.sum()

        K, B = Q.shape

        u = torch.zeros(K, device=Q.device)
        r = torch.ones(K, device=Q.device) / K
        c = torch.ones(B, device=Q.device) / B

        for _ in range(self.sinkhorn_iterations):
            u = Q.sum(dim=1)
            Q *= (r / u).unsqueeze(1)
            Q *= (c / Q.sum(dim=0)).unsqueeze(0)

        return (Q / Q.sum(dim=0, keepdim=True)).T


# ==================== Hybrid Loss (Best of All) ====================

class HybridContrastiveLoss(nn.Module):
    """
    Combines VICReg + BYOL for optimal performance
    VICReg handles invariance/variance/covariance explicitly
    BYOL adds momentum-based learning for stability
    """

    def __init__(
            self,
            vicreg_weight=1.0,
            byol_weight=0.5,
            sim_weight=25.0,
            var_weight=25.0,
            cov_weight=1.0
    ):
        super().__init__()
        self.vicreg_weight = vicreg_weight
        self.byol_weight = byol_weight
        self.vicreg_loss = VICRegLoss(sim_weight, var_weight, cov_weight)
        self.byol_loss = BYOLLoss()

    def forward(self, online_pred1, online_pred2, target_proj1, target_proj2,
                online_proj1, online_proj2):
        """
        online_pred: predictions from online network
        target_proj: projections from target network
        online_proj: projections from online network (for VICReg)
        """
        # VICReg on projections
        vicreg_loss, vicreg_stats = self.vicreg_loss(online_proj1, online_proj2)

        # BYOL on predictions
        byol_loss = self.byol_loss(online_pred1, target_proj2,
                                   online_pred2, target_proj1)

        total_loss = self.vicreg_weight * vicreg_loss + self.byol_weight * byol_loss

        return total_loss, {
            'vicreg_loss': vicreg_loss.item(),
            'byol_loss': byol_loss.item(),
            **vicreg_stats
        }


# ==================== Enhanced EEG Model with BYOL Architecture ====================

class EEGFoundationModelAdvanced(nn.Module):
    """
    Enhanced model with BYOL-style dual networks
    """

    def __init__(
            self,
            n_channels: int = 129,
            patch_size: int = 25,
            d_model: int = 512,
            n_heads: int = 8,
            n_encoder_layers: int = 6,
            n_decoder_layers: int = 6,
            dim_feedforward: int = 2048,
            dropout: float = 0.1,
            max_seq_len: int = 10000,
            projection_hidden_dim: int = 512,
            projection_out_dim: int = 128,
            momentum: float = 0.996,  # EMA momentum for target network
            use_vicreg: bool = True,  # Use VICReg (True) or BYOL (False)
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.momentum = momentum
        self.use_vicreg = use_vicreg

        # Import your existing components
        from pretraining.Pretrain_Model import EEGPatchEmbedding, PositionalEncoding

        # Online network (trainable)
        self.online_patch_embed = EEGPatchEmbedding(n_channels, patch_size, d_model)
        self.online_pos_encoding = PositionalEncoding(d_model, max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.online_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_encoder_layers)

        # Projector and predictor
        if use_vicreg:
            self.online_projector = VICRegProjector(d_model, projection_hidden_dim, projection_out_dim)
            self.loss_fn = VICRegLoss()
        else:
            self.online_projector = BYOLProjector(d_model, projection_hidden_dim, projection_out_dim)
            # Target network (EMA of online, no gradients)
            self.target_patch_embed = copy.deepcopy(self.online_patch_embed)
            self.target_pos_encoding = copy.deepcopy(self.online_pos_encoding)
            self.target_encoder = copy.deepcopy(self.online_encoder)
            self.target_projector = copy.deepcopy(self.online_projector)

            # Freeze target network
            for param in self.target_patch_embed.parameters():
                param.requires_grad = False
            for param in self.target_encoder.parameters():
                param.requires_grad = False
            for param in self.target_projector.parameters():
                param.requires_grad = False

            self.loss_fn = BYOLLoss()

        self.dropout = nn.Dropout(dropout)
        self.task_heads = nn.ModuleDict()

    @torch.no_grad()
    def update_target_network(self):
        """Update target network using EMA"""
        if self.use_vicreg:
            return  # VICReg doesn't use target network

        for online_params, target_params in zip(
                self.online_patch_embed.parameters(), self.target_patch_embed.parameters()
        ):
            target_params.data = self.momentum * target_params.data + (1 - self.momentum) * online_params.data

        for online_params, target_params in zip(
                self.online_encoder.parameters(), self.target_encoder.parameters()
        ):
            target_params.data = self.momentum * target_params.data + (1 - self.momentum) * online_params.data

        for online_params, target_params in zip(
                self.online_projector.parameters(), self.target_projector.parameters()
        ):
            target_params.data = self.momentum * target_params.data + (1 - self.momentum) * online_params.data

    def forward_online(self, x):
        """Forward pass through online network"""
        x, n_patches = self.online_patch_embed(x)
        x = self.online_pos_encoding(x)
        x = self.dropout(x)
        encoded = self.online_encoder(x)
        pooled = encoded.mean(dim=1)

        if self.use_vicreg:
            projection = self.online_projector(pooled)
            return pooled, projection, n_patches
        else:
            prediction, projection = self.online_projector(pooled)
            return pooled, prediction, projection, n_patches

    @torch.no_grad()
    def forward_target(self, x):
        """Forward pass through target network (no gradients)"""
        if self.use_vicreg:
            raise NotImplementedError("VICReg doesn't use target network")

        x, n_patches = self.target_patch_embed(x)
        x = self.target_pos_encoding(x)
        encoded = self.target_encoder(x)
        pooled = encoded.mean(dim=1)
        projection = self.target_projector(pooled, return_projection_only=True)
        return projection, n_patches

    def forward(self, x1, x2=None, mode='pretrain'):
        """
        x1, x2: two augmented views
        mode: 'pretrain' or 'encode'
        """
        if mode == 'pretrain':
            if x2 is None:
                raise ValueError("Two views required for pretraining")

            if self.use_vicreg:
                # VICReg: symmetric
                pooled1, proj1, n_patches = self.forward_online(x1)
                pooled2, proj2, _ = self.forward_online(x2)

                loss, stats = self.loss_fn(proj1, proj2)

                return {
                    'loss': loss,
                    'stats': stats,
                    'pooled': (pooled1 + pooled2) / 2,
                    'n_patches': n_patches
                }
            else:
                # BYOL: asymmetric
                pooled1, pred1, proj1, n_patches = self.forward_online(x1)
                pooled2, pred2, proj2, _ = self.forward_online(x2)

                target_proj1, _ = self.forward_target(x1)
                target_proj2, _ = self.forward_target(x2)

                loss = self.loss_fn(pred1, target_proj2, pred2, target_proj1)

                return {
                    'loss': loss,
                    'pooled': (pooled1 + pooled2) / 2,
                    'n_patches': n_patches
                }

        elif mode == 'encode':
            if self.use_vicreg:
                pooled, _, n_patches = self.forward_online(x1)
            else:
                pooled, _, _, n_patches = self.forward_online(x1)
            return {'pooled': pooled, 'n_patches': n_patches}

    def add_task_head(self, task_name: str, head_type: str, output_dim: int):
        """Add task-specific head"""
        if head_type == 'regression':
            self.task_heads[task_name] = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.d_model // 2, output_dim)
            )


# ==================== Usage Example ====================

def create_advanced_contrastive_model(model_type='vicreg'):
    """
    Create model with advanced contrastive learning

    model_type: 'vicreg', 'byol', or 'hybrid'
    """
    if model_type == 'vicreg':
        model = EEGFoundationModelAdvanced(
            n_channels=129,
            patch_size=25,
            d_model=512,
            n_heads=8,
            n_encoder_layers=6,
            n_decoder_layers=6,
            dim_feedforward=2048,
            dropout=0.1,
            projection_hidden_dim=2048,  # VICReg uses larger projector
            projection_out_dim=128,
            use_vicreg=True
        )
        print("Created VICReg-based model")

    elif model_type == 'byol':
        model = EEGFoundationModelAdvanced(
            n_channels=129,
            patch_size=25,
            d_model=512,
            n_heads=8,
            n_encoder_layers=6,
            n_decoder_layers=6,
            dim_feedforward=2048,
            dropout=0.1,
            projection_hidden_dim=512,
            projection_out_dim=128,
            momentum=0.996,  # EMA momentum
            use_vicreg=False
        )
        print("Created BYOL-based model")

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


# ==================== Training Loop Modifications ====================

def advanced_pretrain_step(model, x1, x2, optimizer, use_vicreg=True):
    """
    Single training step with advanced contrastive learning
    """
    optimizer.zero_grad()

    output = model(x1, x2, mode='pretrain')
    loss = output['loss']

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # Update target network (BYOL only)
    if not use_vicreg:
        model.update_target_network()

    return loss.item(), output.get('stats', {})