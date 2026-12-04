"""Tests for the ViT's Fourier position embeddings, xyz RoPE, QK-norm and head_dim."""

import pytest
import torch

from nanoweather.models.configuration_nanoweather import NanoWeatherConfig
from nanoweather.models.modeling_nanoweather import (
    NanoWeatherForWeatherForecasting,
    apply_rotary_pos_emb,
    patch_centers,
    position_frequencies,
)


VARIANTS = {
    "fourier": {"position_embedding_type": "fourier"},
    "fourier_rope": {"position_embedding_type": "fourier", "rope_parameters": {}},
    "qk_norm": {"qk_norm": True},
    "all": {"position_embedding_type": "fourier", "rope_parameters": {}, "qk_norm": True},
    "rope_head_dim_36": {"position_embedding_type": "fourier", "rope_parameters": {}, "head_dim": 36},
}


def make_config(**kwargs):
    return NanoWeatherConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, **kwargs
    )


def make_inputs(config):
    torch.manual_seed(0)
    shape = (2, config.num_variables, *config.grid_size)
    return {
        "states": torch.randn(shape),
        "static": torch.randn(config.num_static_channels, *config.grid_size),
        "labels": torch.randn(shape),
    }


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variants_train_save_and_load(variant, tmp_path):
    config = make_config(**VARIANTS[variant])
    model = NanoWeatherForWeatherForecasting(config)
    inputs = make_inputs(config)
    assert torch.equal(model(inputs["states"], static=inputs["static"]).prediction, inputs["states"])

    torch.nn.init.normal_(model.head.weight, std=0.02)
    model(**inputs).loss.backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert not missing, missing

    model.eval()
    expected = model(inputs["states"], static=inputs["static"]).prediction
    model.config.attn_implementation = "eager"
    eager = model(inputs["states"], static=inputs["static"]).prediction
    torch.testing.assert_close(eager, expected, atol=1e-5, rtol=1e-5)
    model.config.attn_implementation = "sdpa"

    model.save_pretrained(tmp_path)
    loaded = NanoWeatherForWeatherForecasting.from_pretrained(tmp_path).eval()
    assert loaded.config == model.config
    torch.testing.assert_close(loaded(inputs["states"], static=inputs["static"]).prediction, expected)


def test_defaults_are_unchanged():
    config = make_config()
    assert config.position_embedding_type == "learned" and config.rope_parameters is None and not config.qk_norm
    assert config.head_dim == 16
    model = NanoWeatherForWeatherForecasting(config)
    assert model.model.embeddings.position_embeddings.shape == (1, config.num_patches, 64)
    assert model.model.rotary_emb is None
    assert isinstance(model.model.layers[0].attention.q_norm, torch.nn.Identity)
    assert isinstance(model.model.layers[0].attention.k_norm, torch.nn.Identity)


def test_old_config_without_new_fields_loads():
    config_dict = make_config().to_dict()
    for key in (
        "position_embedding_type",
        "rope_parameters",
        "qk_norm",
        "head_dim",
        "num_fourier_frequencies",
        "min_period",
        "max_period",
    ):
        config_dict.pop(key)
    assert NanoWeatherConfig.from_dict(config_dict) == make_config()


def test_head_dim_changes_attention_width():
    model = NanoWeatherForWeatherForecasting(make_config(head_dim=36))
    attention = model.model.layers[0].attention
    assert attention.q_proj.out_features == 4 * 36
    assert attention.o_proj.in_features == 4 * 36


def test_patch_centers():
    config = make_config()
    centers = patch_centers(config)
    assert centers.shape == (config.num_patches, 3)
    torch.testing.assert_close(centers.norm(dim=-1), torch.ones(config.num_patches))
    num_columns = config.grid_size[1] // config.patch_size
    # Latitude-major from south to north: z rises from the first row to the last, and is constant along a row.
    assert centers[0, 2] < 0 < centers[-1, 2]
    torch.testing.assert_close(centers[:num_columns, 2], centers[:1, 2].expand(num_columns))
    # The first and last patches of a row are neighbors across the 0/360 meridian.
    first, second, last = centers[0], centers[1], centers[num_columns - 1]
    torch.testing.assert_close((first - last).norm(), (first - second).norm())


def test_rope_scores_depend_only_on_offset():
    config = make_config(rope_parameters={})
    frequencies = position_frequencies(
        min_period=config.rope_parameters["min_period"],
        max_period=config.rope_parameters["max_period"],
        num_frequencies=config.num_rope_frequencies,
    )
    torch.manual_seed(0)
    query, key = torch.randn(config.head_dim), torch.randn(config.head_dim)
    positions = torch.randn(2, 3)
    shift = torch.randn(1, 3)

    def score(positions):
        angles = (positions[:, :, None] * frequencies).flatten(1)
        emb = torch.cat((angles, angles), dim=-1)
        cos, sin = torch.cos(emb), torch.sin(emb)
        rotated_query, _ = apply_rotary_pos_emb(query.view(1, 1, 1, -1), key.view(1, 1, 1, -1), cos[:1], sin[:1])
        _, rotated_key = apply_rotary_pos_emb(query.view(1, 1, 1, -1), key.view(1, 1, 1, -1), cos[1:], sin[1:])
        return (rotated_query * rotated_key).sum()

    torch.testing.assert_close(score(positions), score(positions + shift), atol=1e-4, rtol=1e-4)
    assert not torch.isclose(score(positions), score(positions * 1.5))


def test_rope_leaves_extra_dimensions_and_norms_unchanged():
    config = make_config(rope_parameters={}, head_dim=20)  # 3 frequencies per axis: 18 rotated, 2 unchanged
    assert config.num_rope_frequencies == 3
    model = NanoWeatherForWeatherForecasting(config)
    cos, sin = model.model.rotary_emb()
    states = torch.randn(2, 4, config.num_patches, 20)
    rotated, _ = apply_rotary_pos_emb(states, states, cos, sin)
    torch.testing.assert_close(rotated[..., 18:], states[..., 18:])
    torch.testing.assert_close(rotated.norm(dim=-1), states.norm(dim=-1))
