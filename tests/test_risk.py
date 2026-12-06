import torch

from medcache import risk_map, spatial_cues
from medcache.risk import masked_laplacian_energy, minmax_normalize, topk_mask


def test_risk_map_shape_and_range():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 16, 3, 24, 40, generator=g)
    prev = x + 0.1 * torch.randn(x.shape, generator=g)
    for downsample in (1, 2):
        r = risk_map(x, prev, downsample=downsample)
        assert r.shape == (2, 1, 24, 40)
        assert float(r.min()) >= 0.0 and float(r.max()) <= 1.0 + 1e-6
        assert torch.allclose(r.amax(dim=(-2, -1)), torch.ones(2, 1), atol=1e-4)  # min-max normalized


def test_motion_cue_needs_a_previous_latent():
    x = torch.randn(1, 4, 2, 16, 16)
    cues = spatial_cues(x, None, downsample=1)
    assert set(cues) == {"structure", "frequency", "motion"}
    assert all(cue.shape == (1, 1, 16, 16) for cue in cues.values())
    assert float(cues["motion"].abs().max()) == 0.0
    assert float(spatial_cues(x, x + 1.0, downsample=1)["motion"].abs().max()) > 0.0


def test_risk_is_high_on_structure():
    x = torch.zeros(1, 4, 1, 32, 32)
    x[..., 10:20, 10:20] = 1.0  # a bright square: edges carry the structural and high-frequency cues
    r = risk_map(x, None, motion_weight=0.0, downsample=1)
    assert float(r[..., 9:11, 9:21].mean()) > float(r[..., 25:, 25:].mean())


def test_topk_mask_and_masked_energy():
    r = torch.arange(100.0).view(1, 1, 10, 10)
    mask = topk_mask(r, 0.12)
    assert int(mask.sum()) == 12 and bool(mask[0, 0, -1, -1])
    image = torch.zeros(1, 1, 10, 10)
    assert float(masked_laplacian_energy(image, mask)) == 0.0
    assert torch.equal(minmax_normalize(torch.full((1, 1, 4, 4), 3.0)), torch.zeros(1, 1, 4, 4))
