import torch

from rhs_beamform_nas.nas.search_space.model_space import (
    RHSAdaptiveBeamformingModelSpace,
)


def test_rhs_search_space():

    model = RHSAdaptiveBeamformingModelSpace(
        input_dim=4,
        config_dim=4,
        Nr=2,
        Nt=16,
        hidden_dim=16,
        depth=1,
        predict_rate=False,
    )

    output = model(torch.randn(2, 4), torch.randn(2, 4))

    assert model is not None
    assert {"M", "w"}.issubset(output.keys())