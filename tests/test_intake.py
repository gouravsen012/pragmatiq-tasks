"""Smoke tests for the intake path (raw tables -> mapping draft)."""
from datetime import datetime, timedelta

import pytest

from pragmatiq import api

pl = pytest.importorskip("polars")
pytest.importorskip("yaml")


def _write_tables(root):
    (root / "customer_profile").mkdir(parents=True)
    pl.DataFrame({
        "customer_id": [f"c{i}" for i in range(50)],
        "segment": ["retail", "premium"] * 25,
    }).write_parquet(root / "customer_profile" / "part0.parquet")

    t0 = datetime(2025, 1, 1)
    (root / "txn_event").mkdir()
    pl.DataFrame({
        "customer_id": [f"c{i % 50}" for i in range(1000)],
        "txn_timestamp": [t0 + timedelta(hours=i) for i in range(1000)],
        "channel": ["card", "transfer", "atm", "online"] * 250,
    }).write_parquet(root / "txn_event" / "part0.parquet")


def test_ingest_discover_drafts_mapping(tmp_path):
    src = tmp_path / "raw"
    _write_tables(src)
    res = api.ingest_discover(src, out=tmp_path / "mapping.yaml", client="test")
    assert (tmp_path / "mapping.yaml").exists()
    assert set(res["tables"]) == {"customer_profile", "txn_event"}


def test_ingest_writes_valid_contract(tmp_path):
    src = tmp_path / "raw"
    _write_tables(src)
    mapping = tmp_path / "mapping.yaml"
    api.ingest_discover(src, out=mapping, client="test")
    res = api.ingest(src, mapping, out=tmp_path / "out", device="cpu", now="2025-03-01")
    assert res["events_written"] == 1000
    assert res["profiles_written"] == 50
    assert res["readiness"]["band"] != "RED"
    assert api.validate(tmp_path / "out")["ok"]
