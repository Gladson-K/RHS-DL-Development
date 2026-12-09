import torch

from rhs_beamform_nas.nas.search_space.model_space import (
    RHSAdaptiveBeamformingModelSpace,
)


def test_nas_candidate_forward():
    model = RHSAdaptiveBeamformingModelSpace(
        input_dim=4,
        config_dim=4,
        Nr=2,
        Nt=16,
        hidden_dim=16,
        depth=1,
        predict_rate=False,
    )

    batch = torch.randn(2, 4)
    config = torch.randn(2, 4)

    output = model(batch, config)

    assert "M" in output
    assert "w" in output

    assert torch.isfinite(
        output["M"]
    ).all()

    assert torch.isfinite(
        output["w"]
    ).all()