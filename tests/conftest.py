import pandas as pd
import pytest

from evidence import config


@pytest.fixture
def export_dir(tmp_path, monkeypatch):
    """Tiny gold tables: report 1 has two versions upstream (already deduped here),
    report 3 is a compounded product, report 4 is liraglutide."""
    monkeypatch.setattr(config, "EXPORT", tmp_path)
    rd = pd.DataFrame({
        "safetyreportid": ["1", "2", "3", "4"],
        "drug_key": ["semaglutide", "semaglutide", "semaglutide", "liraglutide"],
        "compounded": [False, False, True, False],
        "medicinal_product": ["OZEMPIC", "WEGOVY", "COMPOUNDED SEMAGLUTIDE", "VICTOZA"],
        "receive_date": pd.to_datetime(["2023-01-05", "2024-02-01", "2024-03-01", "2022-06-01"]),
        "year": [2023, 2024, 2024, 2022],
        "serious": [True, False, True, True],
        "death": [False, False, False, False],
        "hospitalization": [True, False, False, True],
        "country": ["US"] * 4, "sex": [2, 1, 2, 2], "age": [50.0, 41.0, 39.0, 60.0],
    })
    rr = pd.DataFrame({
        "safetyreportid": ["1", "1", "2", "3", "4"],
        "drug_key": ["semaglutide", "semaglutide", "semaglutide", "semaglutide", "liraglutide"],
        "compounded": [False, False, False, True, False],
        "year": [2023, 2023, 2024, 2024, 2022],
        "serious": [True, True, False, True, True],
        "death": [False] * 5,
        "reaction_pt": ["NAUSEA", "DIARRHOEA", "NAUSEA", "NAUSEA", "PANCREATITIS"],
        "reaction_outcome": [1, 1, 1, 1, 2],
    })
    rd.to_parquet(tmp_path / "gold_faers_report_drug.parquet")
    rr.to_parquet(tmp_path / "gold_faers_report_reaction.parquet")
    return tmp_path
