import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    Convert a weather grid into a sequence of spatial tokens.

    Input:
        (B, C, H, W)

    Output:
        (B, N, D)
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int = 16,
    ):
        super().__init__()

        self.patch_size = patch_size

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad so that arbitrary grid sizes work.
        _, _, height, width = x.shape

        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size

        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.projection(x)

        # (B, D, H', W')
        batch, dim, height, width = x.shape

        # (B, D, N)
        x = x.flatten(2)

        # (B, N, D)
        x = x.transpose(1, 2)

        return x


class TransformerBlock(nn.Module):
    """
    Standard pre-norm Transformer block.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm2 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        x_norm = self.norm1(x)

        attention_output, _ = self.attention(
            x_norm,
            x_norm,
            x_norm,
            need_weights=False,
        )

        x = residual + attention_output

        x = x + self.mlp(self.norm2(x))

        return x


class SpatialTransformer(nn.Module):
    """
    Encodes each weather frame while preserving spatial tokens.

    Unlike the previous version, this does NOT globally average
    all spatial locations into one vector.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        grid_size: int,
        patch_size: int,
        depth: int,
        heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.grid_size = grid_size
        self.patch_size = patch_size

        self.patch_embedding = PatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            patch_size=patch_size,
        )

        padded_size = ((grid_size + patch_size - 1) // patch_size) * patch_size

        patches_per_side = padded_size // patch_size
        num_patches = patches_per_side * patches_per_side

        self.num_patches = num_patches

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                num_patches,
                embed_dim,
            )
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(x)

        if x.shape[1] != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} spatial tokens, got {x.shape[1]}"
            )

        x = x + self.position_embedding

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # IMPORTANT:
        # Keep every spatial token.
        return x


class TemporalTransformer(nn.Module):
    """
    Processes the temporal evolution independently for each
    spatial location.
    """

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        heads: int,
        max_timesteps: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                max_timesteps,
                embed_dim,
            )
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            (B, N, T, D)

        Output:
            (B, N, D)
        """

        batch, num_locations, timesteps, dim = x.shape

        if timesteps > self.position_embedding.shape[1]:
            raise ValueError(
                f"Input has {timesteps} timesteps, "
                f"but model supports only "
                f"{self.position_embedding.shape[1]}."
            )

        # Process each spatial location independently through time.
        x = x.reshape(
            batch * num_locations,
            timesteps,
            dim,
        )

        x = x + self.position_embedding[:, :timesteps, :]

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Use latest temporal representation.
        x = x[:, -1]

        x = x.reshape(
            batch,
            num_locations,
            dim,
        )

        return x


class WeatherTransformer(nn.Module):
    """
    Spatiotemporal weather forecasting model.

    Input:
        (B, T, C, H, W)

    Output:
        (B, C, H, W)
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        grid_size: int = 41,
        patch_size: int = 16,
        spatial_dim: int = 128,
        temporal_dim: int = 128,
        spatial_depth: int = 6,
        temporal_depth: int = 4,
        spatial_heads: int = 4,
        temporal_heads: int = 4,
        max_timesteps: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grid_size = grid_size
        self.patch_size = patch_size

        self.spatial_encoder = SpatialTransformer(
            in_channels=in_channels,
            embed_dim=spatial_dim,
            grid_size=grid_size,
            patch_size=patch_size,
            depth=spatial_depth,
            heads=spatial_heads,
            dropout=dropout,
        )

        if spatial_dim != temporal_dim:
            self.spatial_to_temporal = nn.Linear(
                spatial_dim,
                temporal_dim,
            )
        else:
            self.spatial_to_temporal = nn.Identity()

        self.temporal_encoder = TemporalTransformer(
            embed_dim=temporal_dim,
            depth=temporal_depth,
            heads=temporal_heads,
            max_timesteps=max_timesteps,
            dropout=dropout,
        )

        # Transposed-convolution decoder.
        # The 41x41 input is padded to 48x48, so a 16x16 patch
        # embedding produces a 3x3 spatial token grid. The decoder
        # progressively upsamples that patch grid before the final
        # interpolation restores the exact 41x41 output size.
        decoder_dim = temporal_dim // 2
        decoder_dim_2 = max(temporal_dim // 4, 16)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                temporal_dim,
                decoder_dim,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.ConvTranspose2d(
                decoder_dim,
                decoder_dim_2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),
            nn.ConvTranspose2d(
                decoder_dim_2,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.trunc_normal_(
            self.spatial_encoder.position_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.temporal_encoder.position_embedding,
            std=0.02,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected input shape (B,T,C,H,W), got {tuple(x.shape)}")

        batch, timesteps, channels, height, width = x.shape

        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}")

        if height != self.grid_size or width != self.grid_size:
            raise ValueError(
                f"Expected {self.grid_size}x{self.grid_size} grid, got {height}x{width}"
            )

        spatial_features = []

        for timestep in range(timesteps):
            frame = x[:, timestep]

            features = self.spatial_encoder(frame)

            features = self.spatial_to_temporal(features)

            spatial_features.append(features)

        # (B, T, N, D)
        spatial_features = torch.stack(
            spatial_features,
            dim=1,
        )

        # (B, N, T, D)
        temporal_input = spatial_features.permute(
            0,
            2,
            1,
            3,
        )

        # (B, N, D)
        context = self.temporal_encoder(temporal_input)

        # Determine padded spatial dimensions.
        padded_size = (
            (self.grid_size + self.patch_size - 1) // self.patch_size
        ) * self.patch_size

        patches_per_side = padded_size // self.patch_size

        # (B, N, D) -> (B, D, H', W')
        context = context.transpose(1, 2)

        context = context.reshape(
            batch,
            -1,
            patches_per_side,
            patches_per_side,
        )

        # Decode on the patch grid.
        output = self.decoder(context)

        # Restore original 41x41 grid.
        output = F.interpolate(
            output,
            size=(self.grid_size, self.grid_size),
            mode="bilinear",
            align_corners=False,
        )

        return output


def build_model():
    """
    Create the project's standard model.
    """

    from configs.config import (
        NUM_CHANNELS,
        GRID_SIZE,
        INPUT_TIMESTEPS,
        SPATIAL_DIM,
        TEMPORAL_DIM,
        SPATIAL_DEPTH,
        TEMPORAL_DEPTH,
        SPATIAL_HEADS,
        TEMPORAL_HEADS,
        PATCH_SIZE,
    )

    return WeatherTransformer(
        in_channels=NUM_CHANNELS,
        out_channels=NUM_CHANNELS,
        grid_size=GRID_SIZE,
        patch_size=PATCH_SIZE,
        spatial_dim=SPATIAL_DIM,
        temporal_dim=TEMPORAL_DIM,
        spatial_depth=SPATIAL_DEPTH,
        temporal_depth=TEMPORAL_DEPTH,
        spatial_heads=SPATIAL_HEADS,
        temporal_heads=TEMPORAL_HEADS,
        max_timesteps=max(
            INPUT_TIMESTEPS,
            16,
        ),
    )


if __name__ == "__main__":
    print("=" * 70)
    print("WEATHER TRANSFORMER TEST")
    print("=" * 70)

    model = build_model()

    parameters = sum(parameter.numel() for parameter in model.parameters())

    print(
        "Parameters:",
        f"{parameters:,}",
    )

    x = torch.randn(
        2,
        3,
        6,
        41,
        41,
    )

    print(
        "Input:",
        tuple(x.shape),
    )

    with torch.no_grad():
        y = model(x)

    print(
        "Output:",
        tuple(y.shape),
    )

    assert y.shape == (
        2,
        6,
        41,
        41,
    )

    print()
    print("MODEL TEST: SUCCESS")
