"""Configuration of the nanoWeather Vision Transformer."""

from .configuration_utils import COMMON_ARGS_DOC, NanoWeatherBaseConfig


class NanoWeatherConfig(NanoWeatherBaseConfig):
    __doc__ = (
        r"""
    Configuration of a `NanoWeatherForWeatherForecasting` model: a small Vision Transformer on a global
    latitude/longitude grid that predicts the state of the atmosphere one time step ahead.

    Args:"""
        + COMMON_ARGS_DOC
        + r"""
        patch_size (`int`, *optional*, defaults to 2):
            Size of the square patches. Must divide both dimensions of `grid_size`.
        position_embedding_type (`str`, *optional*, defaults to `"learned"`):
            `"learned"`: one free vector per patch. `"fourier"`: a linear projection of Fourier features of the patch
            center on the unit sphere (x, y, z), continuous across the 0/360 meridian and at the poles.
        num_fourier_frequencies (`int`, *optional*, defaults to 6):
            Frequencies per axis of the Fourier features, which also include x, y and z themselves.
        min_period (`float`, *optional*, defaults to 0.4):
            Shortest period (wavelength) of the Fourier features, in units of the unit sphere's coordinates. Two 2x2
            patches at 5.625 deg are about 0.4 apart at the equator.
        max_period (`float`, *optional*, defaults to 4.0):
            Longest period (wavelength), longer than the sphere's diameter (2). Periods are spaced geometrically.
        rope_parameters (`dict`, *optional*):
            Rotary position embeddings on the patch centers' x, y and z in queries and keys, so attention scores depend
            on the 3D offset between patches. `None` disables RoPE; a dict enables it with optional keys `rope_type`
            (defaults to `"default"`), `min_period` (defaults to `min_period`), and `max_period` (defaults to
            `max_period`). Each axis gets `head_dim // 6` frequencies; the remaining `head_dim % 6` dimensions of each
            head are not rotated.
        qk_norm (`bool`, *optional*, defaults to `False`):
            RMS normalization of queries and keys per head, with a learned gain, before RoPE.
        head_dim (`int`, *optional*):
            Dimension of each attention head. Defaults to `hidden_size // num_attention_heads`; another value changes
            the width of the attention projections.
        attn_implementation (`str`, *optional*, defaults to `"sdpa"`):
            Attention backend, `"sdpa"` (`torch.nn.functional.scaled_dot_product_attention`) or `"eager"`.

    Example:

    ```python
    >>> from nanoweather.models.configuration_nanoweather import NanoWeatherConfig
    >>> from nanoweather.models.modeling_nanoweather import NanoWeatherForWeatherForecasting

    >>> configuration = NanoWeatherConfig(num_hidden_layers=4)
    >>> model = NanoWeatherForWeatherForecasting(configuration)
    ```
    """
    )

    model_type = "nanoweather"
    attn_implementations = ("sdpa", "eager")


    def __init__(
        self,
        patch_size: int = 2,
        position_embedding_type: str = "learned",
        num_fourier_frequencies: int = 6,
        min_period: float = 0.4,
        max_period: float = 4.0,
        rope_parameters: dict | None = None,
        qk_norm: bool = False,
        head_dim: int | None = None,
        **kwargs,
    ):
        self.patch_size = patch_size
        self.position_embedding_type = position_embedding_type
        self.num_fourier_frequencies = num_fourier_frequencies
        self.min_period = min_period
        self.max_period = max_period
        if rope_parameters is not None:
            rope_parameters = {
                "rope_type": "default",
                "min_period": min_period,
                "max_period": max_period,
                **rope_parameters,
            }
        self.rope_parameters = rope_parameters
        self.qk_norm = qk_norm
        super().__init__(**kwargs)
        self.head_dim = head_dim if head_dim is not None else self.hidden_size // self.num_attention_heads
        if any(size % patch_size != 0 for size in self.grid_size):
            raise ValueError(
                f"`patch_size` ({patch_size}) must divide both dimensions of `grid_size` {self.grid_size}."
            )

    @property
    def num_rope_frequencies(self) -> int:
        """RoPE frequencies per axis: 3 axes, each frequency rotating a pair of dimensions."""
        return self.head_dim // 6

    @property
    def num_patches(self) -> int:
        return (self.grid_size[0] // self.patch_size) * (self.grid_size[1] // self.patch_size)
