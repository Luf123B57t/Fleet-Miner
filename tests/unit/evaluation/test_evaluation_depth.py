from __future__ import annotations

import pytest

from fleet_miner.evaluation.depth import DepthEvaluationAdapter, DepthEvaluationInputError


def test_depth_adapter_aligns_valid_prediction_ground_truth_and_uncertainty() -> None:
    adapter = DepthEvaluationAdapter(
        prediction=(1.0, 2.0, 3.0),
        ground_truth=(1.1, 2.1, 3.1),
        uncertainty=(0.1, 0.2, 0.3),
        valid_mask=(True, False, True),
    )

    assert adapter.aligned() == ((1.0, 3.0), (1.1, 3.1), (0.1, 0.3))


@pytest.mark.parametrize(
    ("prediction", "ground_truth", "uncertainty", "valid_mask"),
    [
        ((1.0,), (), (0.1,), (True,)),
        ((float("nan"),), (1.0,), (0.1,), (True,)),
        ((1.0,), (1.0,), (float("inf"),), (True,)),
        ((1.0,), (1.0,), (0.1,), (1,)),
        ((1.0,), (1.0,), (0.1,), (False,)),
    ],
)
def test_depth_adapter_rejects_invalid_inputs(prediction, ground_truth, uncertainty, valid_mask) -> None:
    with pytest.raises(DepthEvaluationInputError):
        DepthEvaluationAdapter(prediction, ground_truth, uncertainty, valid_mask)
