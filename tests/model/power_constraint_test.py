import torch

from rhs_beamforming.physics.beamforming import normalize_beamformer, power_constraint


def test_beamformer_power_constraint():

    w = torch.randn(
        2,
        4,
        256,
        dtype=torch.cfloat,
    )

    w_normalized = normalize_beamformer(
        w,
        power=1.0,
    )

    assert power_constraint(w_normalized, power=1.0, atol=1e-4)

    per_vector_power = (w_normalized.abs() ** 2).sum(dim=-1)
    assert torch.allclose(
        per_vector_power,
        torch.ones_like(per_vector_power),
        atol=1e-4,
    )