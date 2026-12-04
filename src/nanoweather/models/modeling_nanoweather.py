"""A small Vision Transformer that forecasts the global atmospheric state one time step ahead.

    previous states (B, K - 1, C, H, W, optional) + states (B, C, H, W) + static (S, H, W) + time features (B, F, H, W, optional)
      -> patch embeddings + position embeddings      (B, N, D)   N = (H / p) * (W / p)
      -> transformer layers                          (B, N, D)
      -> linear head + unpatchify                    (B, C, H, W)
      -> + states (if `predict_residual`)            next state, normalized

No padding is needed for the periodic longitude: patches do not overlap and attention is global, so patches on
either side of the 0/360 meridian attend to each other like any other pair.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .configuration_nanoweather import NanoWeatherConfig
from .mesh_utils import grid_latitudes_longitudes, latitude_longitude_to_xyz
from .modeling_utils import (  # noqa: F401  (latitude_weighted_mse and get_latitude_weights are re-exported)
    NanoWeatherForecastingModel,
    NanoWeatherForecastOutput,
    NanoWeatherPreTrainedModel,
    get_latitude_weights,
    latitude_weighted_mse,
)


@dataclass
class NanoWeatherModelOutput:
    """
    Output of `NanoWeatherModel`.

    Args:
        last_hidden_state (`torch.FloatTensor` of shape `(batch_size, num_patches, hidden_size)`):
            Hidden states after the last transformer layer and the final layer norm.
    """

    last_hidden_state: torch.FloatTensor | None = None


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, None]:
    attn_output = nn.functional.scaled_dot_product_attention(
        query, key, value, dropout_p=dropout if module.training else 0.0, scale=scaling
    )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


ALL_ATTENTION_FUNCTIONS: dict[str, Callable] = {
    "eager": eager_attention_forward,
    "sdpa": sdpa_attention_forward,
}


def patch_centers(config: NanoWeatherConfig) -> torch.Tensor:
    """
    Unit vectors (x, y, z) of the patch centers, in the order of the patch tokens (latitude-major, south to north).

    Each center is the mean of the unit vectors of the patch's grid points, projected back on the sphere.

    Returns:
        `torch.FloatTensor` of shape `(num_patches, 3)`.
    """
    latitude, longitude = grid_latitudes_longitudes(config.grid_size)
    points = latitude_longitude_to_xyz(latitude[:, None], longitude[None, :])  # (latitude, longitude, 3)
    patch_size = config.patch_size
    num_rows, num_columns = config.grid_size[0] // patch_size, config.grid_size[1] // patch_size
    centers = points.reshape(num_rows, patch_size, num_columns, patch_size, 3).mean(axis=(1, 3)).reshape(-1, 3)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    return torch.from_numpy(centers).float()


def position_frequencies(min_period: float, max_period: float, num_frequencies: int) -> torch.Tensor:
    """Angular frequencies 2 pi / period, periods spaced geometrically from the longest to the shortest."""
    periods = torch.logspace(
        np.log10(max_period),
        np.log10(min_period),
        num_frequencies,
        dtype=torch.float64,
    )
    return (2 * np.pi / periods).float()


def fourier_features(positions: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """
    `positions` of shape `(num_points, 3)` -> `(num_points, 3 + 6 * num_frequencies)`: x, y, z, then sin and cos of
    each frequency times each coordinate.
    """
    angles = (positions[:, :, None] * frequencies).flatten(1)
    return torch.cat([positions, torch.sin(angles), torch.cos(angles)], dim=-1)


class NanoWeatherRotaryEmbedding(nn.Module):
    """
    Cosines and sines of RoPE on the patch centers' x, y and z: `num_rope_frequencies` angles per axis and patch.

    Computed from the config, in float32, and not saved in checkpoints.
    """

    def __init__(self, config: NanoWeatherConfig):
        super().__init__()
        rope_parameters = config.rope_parameters
        frequencies = position_frequencies(
            min_period=rope_parameters["min_period"],
            max_period=rope_parameters["max_period"],
            num_frequencies=config.num_rope_frequencies,
        )
        angles = (patch_centers(config)[:, :, None] * frequencies).flatten(1)  # (num_patches, 3 * num_frequencies)
        emb = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", torch.cos(emb), persistent=False)
        self.register_buffer("sin", torch.sin(emb), persistent=False)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos, self.sin


def rotate_half(states: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    first = states[..., : states.shape[-1] // 2]
    second = states[..., states.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rotates the first `cos.shape[-1]` dimensions of each head in `query` and `key`; the others are left as they are.

    Dimension `i` is paired with `i + cos.shape[-1] // 2` and rotated by angle `i`, so the score between two tokens
    depends on the difference of their angles only, i.e. on the 3D offset between them.

    Args:
        query, key (`torch.Tensor` of shape `(batch_size, num_heads, num_patches, head_dim)`):
            Queries and keys.
        cos, sin (`torch.Tensor` of shape `(num_patches, rotary_dim)`):
            From `NanoWeatherRotaryEmbedding`.
    """
    rotary_dim = cos.shape[-1]
    query_rot, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    key_rot, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    query_rot = query_rot.float()
    key_rot = key_rot.float()
    query_embed = (query_rot * cos + rotate_half(query_rot) * sin).to(query.dtype)
    key_embed = (key_rot * cos + rotate_half(key_rot) * sin).to(key.dtype)
    if rotary_dim < query.shape[-1]:
        query_embed = torch.cat((query_embed, query_pass), dim=-1)
        key_embed = torch.cat((key_embed, key_pass), dim=-1)
    return query_embed, key_embed


class NanoWeatherEmbeddings(nn.Module):
    """
    Embeds the input grid as non-overlapping patches, plus position embeddings.

    With `config.position_embedding_type == "learned"`, a free vector per patch; with `"fourier"`, a linear projection
    of Fourier features of the patch centers on the unit sphere (computed from the config, not saved in checkpoints).
    """

    def __init__(self, config: NanoWeatherConfig):
        super().__init__()
        num_channels = config.num_input_channels
        self.patch_embeddings = nn.Conv2d(
            num_channels, config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.position_embedding_type = config.position_embedding_type
        if self.position_embedding_type == "learned":
            self.position_embeddings = nn.Parameter(torch.zeros(1, config.num_patches, config.hidden_size))
        else:
            frequencies = position_frequencies(
                min_period=config.min_period,
                max_period=config.max_period,
                num_frequencies=config.num_fourier_frequencies,
            )
            features = fourier_features(patch_centers(config), frequencies)
            self.register_buffer("fourier_features", features, persistent=False)
            self.position_projection = nn.Linear(features.shape[-1], config.hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.patch_embeddings(pixel_values).flatten(2).transpose(1, 2)
        if self.position_embedding_type == "learned":
            return embeddings + self.position_embeddings
        return embeddings + self.position_projection(self.fourier_features.to(embeddings.dtype))


class NanoWeatherAttention(nn.Module):
    def __init__(self, config: NanoWeatherConfig):
        super().__init__()
        self.config = config
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5
        self.dropout = config.attention_probs_dropout_prob
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.v_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.layer_norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.layer_norm_eps) if config.qk_norm else nn.Identity()

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""
        Args:
            hidden_states (`torch.FloatTensor` of shape `(batch_size, num_patches, hidden_size)`):
                Input of the layer, normalized.
            position_embeddings (`tuple[torch.Tensor, torch.Tensor]`, *optional*):
                Cosines and sines of RoPE, from `NanoWeatherRotaryEmbedding`. No RoPE if not given.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config.attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            scaling=self.scaling,
            dropout=self.dropout if self.training else 0.0,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class NanoWeatherMLP(nn.Module):
    def __init__(self, config: NanoWeatherConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation_fn = nn.GELU()
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        return self.dropout(self.fc2(hidden_states))


class NanoWeatherLayer(nn.Module):
    """Pre-norm transformer layer: attention and MLP, each with a residual connection."""

    def __init__(self, config: NanoWeatherConfig):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = NanoWeatherAttention(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = NanoWeatherMLP(config)

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        attn_output, _ = self.attention(self.layernorm_before(hidden_states), position_embeddings)
        hidden_states = hidden_states + self.dropout(attn_output)
        hidden_states = hidden_states + self.mlp(self.layernorm_after(hidden_states))
        return hidden_states


class NanoWeatherModel(NanoWeatherPreTrainedModel):
    """Backbone: patch embeddings and transformer layers, without the forecasting head."""

    def __init__(self, config: NanoWeatherConfig):
        super().__init__(config)
        self.embeddings = NanoWeatherEmbeddings(config)
        self.rotary_emb = NanoWeatherRotaryEmbedding(config) if config.rope_parameters is not None else None
        self.layers = nn.ModuleList([NanoWeatherLayer(config) for _ in range(config.num_hidden_layers)])
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def forward(self, pixel_values: torch.Tensor) -> NanoWeatherModelOutput:
        r"""
        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, latitude, longitude)`):
                Normalized prognostic variables concatenated with static fields and time features.
        """
        hidden_states = self.embeddings(pixel_values)
        position_embeddings = self.rotary_emb() if self.rotary_emb is not None else None
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings)
        return NanoWeatherModelOutput(last_hidden_state=self.layernorm(hidden_states))


class NanoWeatherForWeatherForecasting(NanoWeatherForecastingModel):
    """
    Vision Transformer with a linear head that predicts the normalized state one time step ahead.

    With `config.predict_residual`, the head is initialized at zero, so the untrained model predicts no change.
    """

    config_class = NanoWeatherConfig

    def __init__(self, config: NanoWeatherConfig):
        super().__init__(config)
        self.model = NanoWeatherModel(config)
        self.head = nn.Linear(config.hidden_size, config.num_variables * config.patch_size**2)
        self.post_init()
        self.init_output_head(self.head)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """(batch_size, num_patches, num_variables * patch_size**2) -> (batch_size, num_variables, latitude, longitude)"""
        batch_size = patches.shape[0]
        patch_size = self.config.patch_size
        num_rows = self.config.grid_size[0] // patch_size
        num_columns = self.config.grid_size[1] // patch_size
        patches = patches.reshape(batch_size, num_rows, num_columns, self.config.num_variables, patch_size, patch_size)
        patches = patches.permute(0, 3, 1, 4, 2, 5)
        return patches.reshape(batch_size, self.config.num_variables, *self.config.grid_size)

    def predict_change(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        last_hidden_state = self.model(pixel_values).last_hidden_state
        return self.unpatchify(self.head(last_hidden_state)), last_hidden_state
