"""Tests for the paired comparison statistics."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_report import mcnemar_exact, paired_bootstrap  # noqa: E402


def test_mcnemar_agreement_gives_p_one():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_hand_computed():
    # b=8, c=2: two-sided exact binomial p = 2 * P(X <= 2 | n=10, 0.5) = 2 * 56/1024
    assert mcnemar_exact(8, 2) == pytest.approx(2 * 56 / 1024)


def test_mcnemar_extreme_discordance():
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_mcnemar_is_symmetric():
    for b in range(0, 6):
        for c in range(0, 6):
            assert mcnemar_exact(b, c) == pytest.approx(mcnemar_exact(c, b))


def test_mcnemar_matches_binomial_cdf():
    def cdf(n, k):
        return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n

    assert mcnemar_exact(7, 3) == pytest.approx(min(1.0, 2 * cdf(10, 3)))


def test_paired_bootstrap_identical_models_give_zero():
    truth = ["fire_only", "neither", "smoke_only"] * 10
    pred = ["fire_only", "smoke_only", "smoke_only"] * 10
    result = paired_bootstrap(truth, pred, pred, resamples=20, seed=1)
    acc = result["accuracy"]
    assert acc["difference_a_minus_b"] == 0.0
    assert acc["ci95_low"] == 0.0 and acc["ci95_high"] == 0.0 and acc["ci_excludes_zero"] is False


def test_paired_bootstrap_detects_a_clear_difference():
    truth = ["fire_only", "neither", "smoke_only", "fire_and_smoke"] * 15
    good = list(truth)
    bad = ["smoke_only"] * len(truth)
    result = paired_bootstrap(truth, good, bad, resamples=100, seed=1)
    acc = result["accuracy"]
    # 'bad' labels everything smoke_only, which is right for one image in four.
    assert acc["difference_a_minus_b"] == pytest.approx(0.75)
    assert acc["ci_excludes_zero"] is True and acc["ci95_low"] > 0


def test_paired_bootstrap_is_reproducible():
    truth = ["fire_only", "neither"] * 20
    pred = ["neither", "neither"] * 20
    a = paired_bootstrap(truth, truth, pred, resamples=30, seed=7)
    b = paired_bootstrap(truth, truth, pred, resamples=30, seed=7)
    assert a == b
