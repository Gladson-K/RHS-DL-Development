import torch

from rhs_beamforming.config.loader import load_config
from rhs_beamforming.data.synthetic import generate_debug_dataset
from rhs_beamforming.physics.rate import calculate_sum_rate


def test_single_sample_pipeline():

    config = load_config(
        "configs/dataset/debug_20.yaml"
    )

    sample = generate_debug_dataset(
        samples=1,
        Nr=2,
        Nt=64,
        L=4,
        RFno=2,
        seed=42,
    )

    H = sample["H"][:, 0]
    W = sample["targets"]["w"]
    rate = calculate_sum_rate(H=H, W=W, noise_var=0.01)

    assert config is not None
    assert sample["H"] is not None
    assert sample["targets"]["M"] is not None
    assert sample["targets"]["w"] is not None
    assert torch.isfinite(sample["H"]).all()
    assert torch.isfinite(rate).all()
    assert rate >= 0