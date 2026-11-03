from evidence.tools import Toolbox


def test_counts_exclude_compounded_by_default(export_dir):
    out = Toolbox().adverse_event_counts("Ozempic", reaction="nausea")
    assert out["drug"] == "semaglutide"
    assert out["reports"] == 2  # reports 1 and 2; compounded report 3 excluded
    assert out["compounded_reports_excluded"] == 1
    assert out["query_id"] in out["ids"]


def test_counts_include_compounded_and_serious(export_dir):
    tb = Toolbox()
    assert tb.adverse_event_counts("semaglutide", "NAUSEA", include_compounded=True)["reports"] == 3
    assert tb.adverse_event_counts("semaglutide", "NAUSEA", serious_only=True)["reports"] == 1


def test_us_spelling_maps_to_meddra(export_dir):
    out = Toolbox().adverse_event_counts("semaglutide", reaction="diarrhea")
    assert out["reaction"] == "DIARRHOEA" and out["reports"] == 1


def test_year_filter_and_top_reactions(export_dir):
    out = Toolbox().adverse_event_counts("semaglutide", year_from=2024)
    assert out["reports"] == 1 and out["years"] == [2024, 2024]
    assert out["top_reactions"] == {"NAUSEA": 1}


def test_unknown_drug_and_tool(export_dir):
    tb = Toolbox()
    assert "error" in tb.adverse_event_counts("metformin")
    assert tb.call("delete_records", {})["error"] == "unknown tool"
    assert "bad arguments" in tb.call("adverse_event_counts", {"nope": 1})["error"]


def test_phase_normalisation():
    from evidence.tools import _phase_digit

    assert {_phase_digit(p) for p in ["Phase 3", "PHASE3", "3", "phase III", "PHASE_3"]} == {"PHASE3"}


def test_tool_exceptions_become_errors(export_dir):
    class Boom:
        def search(self, *a, **k):
            raise ValueError("index missing")

    out = Toolbox(retriever=Boom()).call("search_trials", {"query": "x"})
    assert out["error"].startswith("ValueError")
