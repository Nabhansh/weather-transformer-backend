from __future__ import annotations

import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        heads: int = 4,
        layers: int = 2,
        ff: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
        )

        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.transformer(x)
        x = self.norm(x)
        return x


class GatedFusion(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
    ):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Conv2d(
                hidden * 2,
                hidden,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(
                hidden * 3,
                hidden,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                8,
                hidden,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
        )

    def forward(
        self,
        satellite: torch.Tensor,
        arome: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        combined = torch.cat(
            [
                satellite,
                arome,
            ],
            dim=1,
        )

        gate = self.gate(combined)

        weighted = gate * satellite + (1.0 - gate) * arome

        fused_input = torch.cat(
            [
                weighted,
                combined,
            ],
            dim=1,
        )

        fused = self.fuse(fused_input)

        return fused, gate


class SpatiotemporalFusionTransformer(nn.Module):
    def __init__(
        self,
        satellite_channels: int = 4,
        arome_channels: int = 4,
        hidden: int = 64,
        temporal_heads: int = 4,
        temporal_layers: int = 2,
        temporal_ff: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()

        self.hidden_dim = hidden

        self.satellite_encoder = ModalityEncoder(
            satellite_channels,
            hidden,
        )

        self.arome_encoder = ModalityEncoder(
            arome_channels,
            hidden,
        )

        self.satellite_temporal = TemporalTransformer(
            hidden=hidden,
            heads=temporal_heads,
            layers=temporal_layers,
            ff=temporal_ff,
            dropout=dropout,
        )

        self.arome_temporal = TemporalTransformer(
            hidden=hidden,
            heads=temporal_heads,
            layers=temporal_layers,
            ff=temporal_ff,
            dropout=dropout,
        )

        self.temporal_embedding = nn.Parameter(
            torch.zeros(
                1,
                3,
                hidden,
            )
        )

        self.fusion = GatedFusion(hidden)

        self.fusion_norm = nn.GroupNorm(
            8,
            hidden,
        )

        self.spatial_refinement = nn.Sequential(
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
            ),
            nn.GroupNorm(
                8,
                hidden,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
            ),
            nn.GroupNorm(
                8,
                hidden,
            ),
            nn.GELU(),
        )

        self.residual_head = nn.Sequential(
            nn.Conv2d(
                hidden,
                32,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                32,
                1,
                kernel_size=1,
            ),
        )

    def _apply_temporal(
        self,
        encoded: torch.Tensor,
        temporal: TemporalTransformer,
    ) -> torch.Tensor:

        batch, time, channels, height, width = encoded.shape

        tokens = (
            encoded.permute(
                0,
                3,
                4,
                1,
                2,
            )
            .contiguous()
            .view(
                batch * height * width,
                time,
                channels,
            )
        )

        tokens = tokens + self.temporal_embedding

        tokens = temporal(tokens)

        last = tokens[:, -1]

        last = (
            last.view(
                batch,
                height,
                width,
                channels,
            )
            .permute(
                0,
                3,
                1,
                2,
            )
            .contiguous()
        )

        return last

    def forward(
        self,
        satellite: torch.Tensor,
        arome: torch.Tensor,
        return_gate: bool = False,
    ):

        if satellite.ndim != 5:
            raise ValueError("Satellite input must have shape (B, T, C, H, W).")

        if arome.ndim != 5:
            raise ValueError("AROME input must have shape (B, T, C, H, W).")

        if satellite.shape[:2] != arome.shape[:2]:
            raise ValueError("Satellite and AROME batch/time dimensions must match.")

        batch, time, _, height, width = satellite.shape

        if time != 3:
            raise ValueError(f"Expected 3 historical frames, got {time}.")

        sat_flat = satellite.reshape(
            batch * time,
            satellite.shape[2],
            height,
            width,
        )

        ar_flat = arome.reshape(
            batch * time,
            arome.shape[2],
            height,
            width,
        )

        sat_encoded = self.satellite_encoder(sat_flat).view(
            batch,
            time,
            self.hidden_dim,
            height,
            width,
        )

        ar_encoded = self.arome_encoder(ar_flat).view(
            batch,
            time,
            self.hidden_dim,
            height,
            width,
        )

        sat_temporal = self._apply_temporal(
            sat_encoded,
            self.satellite_temporal,
        )

        ar_temporal = self._apply_temporal(
            ar_encoded,
            self.arome_temporal,
        )

        fused, gate = self.fusion(
            sat_temporal,
            ar_temporal,
        )

        fused = self.fusion_norm(fused)

        refined = self.spatial_refinement(fused)

        residual = self.residual_head(refined)

        if return_gate:
            return residual, gate

        return residual
