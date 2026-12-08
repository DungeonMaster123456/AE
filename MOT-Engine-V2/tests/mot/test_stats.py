"""Tests for statistics module."""

import pytest
import numpy as np

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_describe(engine: MOTEngine) -> None:
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    r = engine.describe(data)
    assert r.success
    assert r.value["n"] == 5
    assert r.value["mean"] == pytest.approx(3.0)
    assert r.value["median"] == pytest.approx(3.0)


def test_sample_normal(engine: MOTEngine) -> None:
    r = engine.stats.sample("norm", 1000, params={"loc": 0, "scale": 1}, seed=42)
    assert r.success
    assert len(r.value) == 1000
    assert abs(r.secondary["mean"]) < 0.15


def test_pdf_norm(engine: MOTEngine) -> None:
    r = engine.stats.pdf_pmf("norm", 0.0)
    assert r.success
    # Standard normal PDF at 0 is 1/sqrt(2π) ≈ 0.3989
    assert r.value == pytest.approx(0.3989422804, rel=1e-5)


def test_cdf_norm(engine: MOTEngine) -> None:
    r = engine.stats.cdf("norm", 0.0)
    assert r.success
    assert r.value == pytest.approx(0.5)


def test_ttest(engine: MOTEngine) -> None:
    data = list(np.random.default_rng(0).normal(loc=5.0, scale=1.0, size=50))
    r = engine.stats.ttest_1samp(data, popmean=5.0)
    assert r.success
    assert "pvalue" in r.value