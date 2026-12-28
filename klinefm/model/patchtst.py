"""PatchTST 风格时序主干与三任务头（P1 单股范围）。"""

from __future__ import annotations

import torch
from torch import nn

from klinefm.data.schema import N_FEATURES


class PatchTSTTriplet(nn.Module):
    """窗口 → patch token → Transformer → 方向分档 / 超额收益 / 风险三头。"""

    def __init__(
        self,
        *,
        window_len: int = 120,
        patch_len: int = 10,
        horizons: tuple[int, ...] = (1, 5, 20),
        n_buckets: int = 3,
        d_model: int = 192,
        nhead: int = 6,
        layers: int = 6,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if window_len % patch_len != 0 or d_model % nhead != 0 or pooling not in ("mean", "last_mean"):
            raise ValueError("非法 PatchTST 配置")
        self.patch_len, self.pooling = patch_len, pooling
        self.num_patches = window_len // patch_len
        self.horizons, self.n_buckets = horizons, n_buckets
        self.proj = nn.Linear(N_FEATURES * patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * ffn_ratio,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dir_heads = nn.ModuleList([nn.Linear(d_model, n_buckets) for _ in horizons])
        self.excess_head = nn.Linear(d_model, len(horizons))
        self.risk_head = nn.Linear(d_model, 2 * len(horizons))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, L, F) -> 非重叠 patch (B, P, patch_len*F)
        b = x.shape[0]
        tokens = x.reshape(b, self.num_patches, self.patch_len, N_FEATURES).flatten(2)
        h = self.proj(tokens) + self.pos
        h = self.norm(self.encoder(h))
        pooled = h.mean(dim=1) if self.pooling == "mean" else h[:, -4:, :].mean(dim=1)
        direction = torch.stack([head(pooled) for head in self.dir_heads], dim=1)
        excess = self.excess_head(pooled)
        risk = self.risk_head(pooled).view(b, len(self.horizons), 2)
        return {
            "direction": direction,
            "excess": excess,
            "max_dd": risk[:, :, 0],
            "future_vol": risk[:, :, 1],
        }

    def freeze_backbone(self) -> None:
        for mod in (self.proj, self.encoder, self.norm):
            mod.requires_grad_(False)
        if isinstance(self.pos, nn.Parameter):
            self.pos.requires_grad_(False)

    def unfreeze_backbone(self) -> None:
        for mod in (self.proj, self.encoder, self.norm):
            mod.requires_grad_(True)
        self.pos.requires_grad_(True)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
