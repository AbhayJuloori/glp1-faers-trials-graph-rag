"""Spark pipeline on hand made records: version dedupe, primary suspect filter, compounded flag."""

import gzip
import json

import pytest

from evidence import config


def _report(rid, version, date, drugs, reactions, serious=1):
    return {"safetyreportid": rid, "safetyreportversion": str(version), "receivedate": date, "serious": str(serious),
            "seriousnessdeath": None, "seriousnesshospitalization": "1", "occurcountry": "US",
            "primarysource": {"qualification": "1"}, "companynumb": "X",
            "patient": {"patientsex": "2", "patientonsetage": "50", "patientonsetageunit": "801",
                        "drug": [{"medicinalproduct": n, "drugcharacterization": str(c), "drugindication": "T2DM",
                                  "openfda": {"generic_name": [g] if g else [], "brand_name": []},
                                  "activesubstance": {"activesubstancename": g or n}} for n, c, g in drugs],
                        "reaction": [{"reactionmeddrapt": r, "reactionoutcome": "1"} for r in reactions]}}


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    raw = root / "raw"
    for d in ("faers", "trials", "labels"):
        (raw / d).mkdir(parents=True)
    reports = [
        _report("1", 1, "20230101", [("OZEMPIC", 1, "ORAL SEMAGLUTIDE")], ["NAUSEA"]),
        _report("1", 2, "20230301", [("OZEMPIC", 1, "ORAL SEMAGLUTIDE")], ["NAUSEA", "VOMITING"]),  # follow up
        _report("2", 1, "20240101", [("METFORMIN", 1, "METFORMIN"), ("MOUNJARO", 2, "TIRZEPATIDE")], ["DIARRHOEA"]),
        _report("3", 1, "20240201", [("CYANOCOBALAMIN\\\\SEMAGLUTIDE", 1, None)], ["NAUSEA"], serious=2),
    ]
    with gzip.open(raw / "faers" / "a.jsonl.gz", "wt") as fh:
        fh.write("\n".join(json.dumps(r) for r in reports))
    trial = {"protocolSection": {
        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Tirzepatide in OSA",
                                 "officialTitle": "A Study of Tirzepatide in Obstructive Sleep Apnea"},
        "statusModule": {"overallStatus": "COMPLETED", "startDateStruct": {"date": "2022-01"},
                         "primaryCompletionDateStruct": {"date": "2024-01"},
                         "lastUpdatePostDateStruct": {"date": "2025-01-01"}},
        "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE3"], "enrollmentInfo": {"count": 400}},
        "conditionsModule": {"conditions": ["Obstructive Sleep Apnea", "Obesity"], "keywords": ["OSA"]},
        "armsInterventionsModule": {"interventions": [{"name": "Tirzepatide", "description": "SC weekly"}]},
        "outcomesModule": {"primaryOutcomes": [{"measure": "Change in AHI"}]},
        "descriptionModule": {"briefSummary": "A study."},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Eli Lilly and Company", "class": "INDUSTRY"}}},
        "hasResults": True}
    with gzip.open(raw / "trials" / "q0_page_0000.json.gz", "wt") as fh:
        json.dump([trial, trial], fh)
    label = {"set_id": "s1", "version": "3", "effective_time": "20250101", "boxed_warning": ["Thyroid C-cell tumors"],
             "adverse_reactions": ["Nausea, diarrhea"], "openfda": {"brand_name": ["MOUNJARO"],
             "generic_name": ["TIRZEPATIDE"], "manufacturer_name": ["Eli Lilly"]}}
    with gzip.open(raw / "labels" / "labels.jsonl.gz", "wt") as fh:
        fh.write(json.dumps(label))
    return root


@pytest.fixture(scope="module")
def counts(lake):
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "RAW", lake / "raw")
    mp.setattr(config, "LAKE", lake / "delta")
    mp.setattr(config, "EXPORT", lake / "export")
    from evidence import pipeline
    from evidence.spark import get_spark

    spark = get_spark()
    out = {}
    out.update(pipeline.bronze(spark))
    out.update(pipeline.silver_faers(spark))
    out.update(pipeline.silver_trials(spark))
    out.update(pipeline.silver_labels(spark))
    out.update(pipeline.gold(spark))
    yield out
    mp.undo()


def test_versions_deduplicated(counts):
    assert counts["bronze_faers"] == 4
    assert counts["silver_faers_reports"] == 3


def test_primary_suspect_and_compounded(counts, lake):
    import pandas as pd

    rd = pd.read_parquet(lake / "export" / "gold_faers_report_drug.parquet")
    # report 2: tirzepatide is concomitant, not primary suspect -> dropped
    assert set(rd.safetyreportid) == {"1", "3"}
    assert rd.set_index("safetyreportid").loc["3", "compounded"]
    rr = pd.read_parquet(lake / "export" / "gold_faers_report_reaction.parquet")
    assert set(rr[rr.safetyreportid == "1"].reaction_pt) == {"NAUSEA", "VOMITING"}  # latest version kept


def test_trials_and_labels(counts, lake):
    import pandas as pd

    t = pd.read_parquet(lake / "export" / "silver_trials.parquet")
    assert counts["silver_trials"] == 1 and list(t.drug_keys[0]) == ["tirzepatide"]
    docs = pd.read_parquet(lake / "export" / "gold_documents.parquet")
    assert set(docs.doc_id) == {"trial:NCT00000001", "label:s1:boxed_warning", "label:s1:adverse_reactions"}
