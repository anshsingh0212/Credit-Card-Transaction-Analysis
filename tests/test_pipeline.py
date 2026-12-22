"""Tests for the generator and the model script. Run from the repo root with:  pytest"""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def small_csv(tmp_path_factory):
    out = tmp_path_factory.mktemp("fresh_clone") / "data" / "transactions.csv"
    _load("generate_data").main(rows=40_000, out=str(out))   # data/ doesn't exist yet
    return out


def test_generator_creates_missing_folder(small_csv):
    df = pd.read_csv(small_csv)
    assert len(df) >= 40_000
    assert df["is_fraud"].between(0, 1).all()


def test_legitimate_cards_also_burst(small_csv):
    df = pd.read_csv(small_csv, parse_dates=["trans_datetime"]).sort_values("trans_datetime")
    fast = df.groupby("cc_num")["trans_datetime"].diff().dt.total_seconds() < 600
    assert fast[df["is_fraud"] == 0].sum() > fast[df["is_fraud"] == 1].sum() * 0.5
    assert df.loc[fast, "is_fraud"].mean() < 0.9      # a fast charge is not proof of fraud


def test_train_model_outputs(small_csv, tmp_path):
    _load("train_model").main(str(small_csv), str(tmp_path))
    metrics = json.loads((tmp_path / "model_metrics.json").read_text())
    assert metrics["best_model"] in metrics["results"]
    assert metrics["rows_train"] > metrics["rows_test"] > 0

    features = pd.read_csv(tmp_path / "feature_importance.csv")["feature"]
    # gender is one column now, never a collinear gender_F + gender_M pair
    assert not ({"gender_F", "gender_M"} <= set(features))
    assert (tmp_path / "fraud_model.joblib").exists()
    perm = pd.read_csv(tmp_path / "permutation_importance.csv")
    assert {"feature", "pr_auc_drop", "std"} <= set(perm.columns)
    assert perm["pr_auc_drop"].is_monotonic_decreasing
    assert len(pd.read_csv(tmp_path / "scored_top500.csv")) == 500

