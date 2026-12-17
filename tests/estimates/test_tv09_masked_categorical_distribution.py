"""Independent checks for the masked categorical distribution."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.causal_attention import masked_softmax
from utm_lab.estimates.masked_categorical_distribution import (
    estimate_masked_categorical,
)

_RELATIVE = 1e-12
_ABSOLUTE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def test_tv09_masked_softmax_matches_the_public_log_fixture() -> None:
    logits = [0.0, math.log(2.0), math.log(3.0)]
    mask = [True, False, True]
    result = estimate_masked_categorical({"logits": logits, "mask": mask})
    assert result.probabilities[1] == 0.0
    _close(result.probabilities[0], 0.25)
    _close(result.probabilities[2], 0.75)
    assert result.admitted_count == 2
    _close(result.probability_sum, 1.0)
    assert result.probabilities == masked_softmax((tuple(logits),), (tuple(mask),))[0]


def test_tv09_forbidden_maximum_does_not_change_normalization() -> None:
    logits = [-1000.0, 1000.0, -999.0]
    mask = [True, False, True]
    result = estimate_masked_categorical({"logits": logits, "mask": mask})
    assert result.probabilities[1] == 0.0
    _close(result.probabilities[0], 1.0 / (1.0 + math.e))
    _close(result.probabilities[2], math.e / (1.0 + math.e))
    assert result.admitted_count == 2
    _close(result.probability_sum, 1.0)


def test_tv09_singleton_admission_is_one_and_all_admitted_matches_the_log_row() -> None:
    singleton = estimate_masked_categorical(
        {"logits": [1.0, 2.0, 3.0], "mask": [False, True, False]}
    )
    assert singleton.probabilities == (0.0, 1.0, 0.0)
    assert singleton.admitted_count == 1
    _close(singleton.probability_sum, 1.0)
    logits = [0.0, math.log(2.0), math.log(3.0)]
    admitted = estimate_masked_categorical({"logits": logits, "mask": [True, True, True]})
    _close(admitted.probabilities[0], 1.0 / 6.0)
    _close(admitted.probabilities[1], 1.0 / 3.0)
    _close(admitted.probabilities[2], 0.5)
    assert admitted.admitted_count == 3
    _close(admitted.probability_sum, 1.0)


def test_tv09_common_shift_preserves_probabilities() -> None:
    logits = [0.0, math.log(2.0), math.log(3.0)]
    mask = [True, False, True]
    base = estimate_masked_categorical({"logits": logits, "mask": mask})
    shifted = estimate_masked_categorical(
        {"logits": [value + 5.0 for value in logits], "mask": mask}
    )
    assert shifted.probabilities[1] == 0.0
    _close(shifted.probabilities[0], base.probabilities[0])
    _close(shifted.probabilities[2], base.probabilities[2])
    assert shifted.admitted_count == base.admitted_count


def test_tv09_malformed_masks_and_forbidden_nonfinite_logits_are_rejected() -> None:
    with pytest.raises(ContractViolation, match="mask admits no position"):
        estimate_masked_categorical({"logits": [0.0, 1.0], "mask": [False, False]})
    with pytest.raises(ContractViolation, match="mask entries must be bools"):
        estimate_masked_categorical({"logits": [0.0, 1.0], "mask": [1, 0]})
    with pytest.raises(ContractViolation, match="mask length does not match the logits"):
        estimate_masked_categorical({"logits": [0.0, 1.0], "mask": [True]})
    with pytest.raises(ContractViolation, match="logits reject nonfinite values"):
        estimate_masked_categorical(
            {"logits": [0.0, float("nan"), 1.0], "mask": [True, False, True]}
        )
    with pytest.raises(ContractViolation, match="logits reject nonfinite values"):
        estimate_masked_categorical(
            {"logits": [0.0, float("inf"), 1.0], "mask": [True, False, True]}
        )


def test_tv09_inclusive_bounds_are_admitted_and_the_next_value_is_rejected() -> None:
    edge = estimate_masked_categorical(
        {"logits": [0.0, 0.0, 0.0, 0.0], "mask": [False, False, False, True]}
    )
    assert edge.probabilities == (0.0, 0.0, 0.0, 1.0)
    assert edge.admitted_count == 1
    for logit in (1000, -1000, 1000.0, -1000.0):
        lone = estimate_masked_categorical({"logits": [logit], "mask": [True]})
        assert lone.probabilities == (1.0,)
    span = estimate_masked_categorical({"logits": [0.0, 700.0], "mask": [True, True]})
    assert span.admitted_count == 2
    _close(span.probability_sum, 1.0)
    with pytest.raises(ContractViolation, match="row length exceeds the declared bound"):
        estimate_masked_categorical({"logits": [0.0, 0.0, 0.0, 0.0, 0.0], "mask": [True]})
    for logit in (1001, -1001, math.nextafter(1000.0, math.inf), 10**400):
        with pytest.raises(ContractViolation, match="logit magnitude exceeds the declared bound"):
            estimate_masked_categorical({"logits": [logit], "mask": [True]})
    with pytest.raises(ContractViolation, match="admitted span exceeds the declared bound"):
        estimate_masked_categorical({"logits": [0.0, 701.0], "mask": [True, True]})
    with pytest.raises(ContractViolation, match="categorical work exceeds the declared bound"):
        estimate_masked_categorical(
            {"logits": [0.0, 0.0, 0.0, 0.0], "mask": [True, True, True, True]}
        )
    with pytest.raises(ContractViolation, match="serialized categorical output exceeds the declared bound"):
        estimate_masked_categorical(
            {"logits": [0.0, 0.0, 0.0, 0.0], "mask": [True, True, False, False]}
        )


def test_tv09_empty_and_coercive_rows_are_rejected() -> None:
    cases = (
        ({"logits": [], "mask": []}, "logits must be a nonempty sequence"),
        ({"logits": "0", "mask": [True]}, "logits requires a list"),
        ({"logits": None, "mask": [True]}, "logits rejects explicit null"),
        ({"logits": [True], "mask": [True]}, "logits require an int or float"),
        ({"logits": ["0"], "mask": [True]}, "logits require an int or float"),
        ({"logits": [0.0], "mask": None}, "mask rejects explicit null"),
        ({"logits": [0.0], "extra": 1, "mask": [True]}, "request contains an unknown parameter"),
    )
    for raw, message in cases:
        with pytest.raises(ContractViolation, match=message):
            estimate_masked_categorical(raw)
