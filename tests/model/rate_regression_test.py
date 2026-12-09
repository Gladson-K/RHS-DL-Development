import torch

from rhs_beamforming.physics.rate import calculate_sum_rate


def test_rate_is_finite():

    batch, users, antennas = 2, 4, 8

    H = torch.randn(batch, users, antennas, dtype=torch.cfloat)
    W = torch.randn(batch, antennas, users, dtype=torch.cfloat)

    rate = calculate_sum_rate(
        H=H,
        W=W,
        noise_var=0.01,
    )

    assert torch.isfinite(rate)

    assert rate >= 0