# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shape and size checks for DeFormer on a short segment (CPU)."""
import pytest
import torch

from deformer.config import load_group
from deformer.model import DeFormer, DeFormerConfig, count_parameters

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


def test_forward_shapes():
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    mix = torch.randn(2, 2, 44100) * 0.1
    stems, probe = model(mix, additivity_mask=torch.ones(2, 12))
    assert stems.shape == (2, 12, 2, 44100)
    assert probe.shape == (2, 2, 44100)


def test_latent_shape_matches_encoder():
    cfg = DeFormerConfig(**SMALL)
    model = DeFormer(cfg)
    spec = model._stft(torch.nn.functional.pad(torch.zeros(1, 2, 44100), (0, cfg.stft_padding())))
    latent, _ = model._encode(spec)
    assert tuple(latent.shape[-2:]) == cfg.latent_shape()


def test_wrong_length_is_rejected():
    model = DeFormer(DeFormerConfig(**SMALL))
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 2, 1000))


@pytest.mark.parametrize("name,expected", [("deformer_s", 46.0e6), ("deformer_m", 152.5e6),
                                           ("deformer_paper", 155.8e6)])
def test_released_sizes(name, expected):
    model = DeFormer(DeFormerConfig(**dict(load_group("model", name))))
    assert abs(count_parameters(model) - expected) < 0.05e6



def test_row_chunked_attention_matches(monkeypatch):
    # Apple GPUs (MPS) attend over a few rows per call; force that split on CPU and compare.
    from deformer.model.layers import JointAttention
    torch.manual_seed(0)
    attn = JointAttention(64).eval()
    x = torch.randn(7, 10, 64)                                            # 7 rows of 10 tokens
    ids = torch.cartesian_prod(torch.arange(2), torch.arange(5))          # [10, 2] token positions
    with torch.no_grad():
        full = attn(x, ids)
        monkeypatch.setattr(JointAttention, "_rows_per_call", lambda self, x: 3)
        chunked = attn(x, ids)
    torch.testing.assert_close(chunked, full)
