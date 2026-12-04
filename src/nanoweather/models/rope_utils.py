"""Position and rotary embedding utilities for patch-based spherical models."""

import math

import torch

from .configuration_nanoweather import NanoWeatherConfig
from .mesh_utils import grid_latitudes_longitudes, latitude_longitude_to_xyz


def patch_centers(config: NanoWeatherConfig) -> torch.Tensor:
    """
    Unit vectors (x, y, z) of the patch centers, in the order of the patch tokens (latitude-major, south to north).

    Each center is the mean of the unit vectors of the patch's grid points, projected back on the sphere.

    Returns:
        `torch.FloatTensor` of shape `(num_patches, 3)`.
    """
    latitude, longitude = grid_latitudes_longitudes(config.grid_size)
    points = torch.from_numpy(latitude_longitude_to_xyz(latitude[:, None], longitude[None, :]))  # (latitude, longitude, 3)
    patch_size = config.patch_size
    num_rows, num_columns = config.grid_size[0] // patch_size, config.grid_size[1] // patch_size
    centers = points.reshape(num_rows, patch_size, num_columns, patch_size, 3).mean(dim=(1, 3)).reshape(-1, 3)
    centers = centers / centers.norm(dim=-1, keepdim=True)
    return centers.float()


def position_frequencies(min_period: float, max_period: float, num_frequencies: int) -> torch.Tensor:
    """Angular frequencies 2 pi / period, periods spaced geometrically from the longest to the shortest."""
    periods = torch.logspace(
        math.log10(max_period),
        end=math.log10(min_period),
        steps=num_frequencies,
        dtype=torch.float64,
    )
    return (2 * math.pi / periods).float()


def fourier_features(positions: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """
    `positions` of shape `(num_points, 3)` -> `(num_points, 3 + 6 * num_frequencies)`: x, y, z, then sin and cos of
    each frequency times each coordinate.
    """
    angles = (positions[:, :, None] * frequencies).flatten(1)
    return torch.cat([positions, torch.sin(angles), torch.cos(angles)], dim=-1)
