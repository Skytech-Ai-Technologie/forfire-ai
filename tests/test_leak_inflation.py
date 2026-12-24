"""Tests for the leak-inflation analysis grouping."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

from analyze_leak_inflation import analyse, seen_images


def test_seen_images_reads_train_and_validation(tmp_path):
    (tmp_path / "train.jsonl").write_text('{"image": "a.jpg"}\n{"image": "b.jpg"}\n', encoding="utf-8")
    (tmp_path / "validation.jsonl").write_text('{"image": "c.jpg"}\n', encoding="utf-8")
    (tmp_path / "test.jsonl").write_text('{"image": "d.jpg"}\n', encoding="utf-8")
    assert seen_images(tmp_path) == {"a.jpg", "b.jpg", "c.jpg"}


def test_analyse_splits_by_group_and_detects_inflation():
    truth = ["fire_only", "neither", "smoke_only"] * 20
    clean = list(truth)
    # The leaky model is perfect on images it has seen and wrong on the others.
    leaky = [t if seen else "neither" for t, seen in zip(truth, [True, True, False] * 20)]
    groups = [True, True, False] * 20
    result = analyse(truth, clean, leaky, groups, resamples=50, seed=1)
    assert result["seen_by_leaky_model"]["n"] == 40 and result["unseen_by_both"]["n"] == 20
    assert result["seen_by_leaky_model"]["leaky"]["accuracy"] == 1.0
    # every unseen image is a smoke_only one that the leaky model calls "neither"
    assert result["unseen_by_both"]["leaky"]["accuracy"] == 0.0
    diff = result["unseen_by_both"]["clean_minus_leaky"]["accuracy"]
    assert diff["ci_excludes_zero"] is True and diff["difference_a_minus_b"] > 0.5
    assert result["seen_by_leaky_model"]["clean_minus_leaky"]["accuracy"]["difference_a_minus_b"] == 0.0
