"""Read-only tools the agent can call. Every result carries the ids it may cite.

Citation ids:
  trial:<NCT id>                     a ClinicalTrials.gov record
  label:<set_id>:<section>           one SPL label section
  faers:<safetyreportid>             one FAERS report
  faers_query:<drug>|<reaction>|...  an aggregate count over FAERS reports
"""

from __future__ import annotations

import json
from functools import cached_property

import pandas as pd

from evidence import config

FAERS_CAVEAT = (
    "FAERS counts are spontaneous reports, not incidence. They rise with prescription volume, "
    "media attention and reporting campaigns, and cannot show that a drug caused an event or "
    "compare risk between drugs."
)


US_TO_MEDDRA = [("RRHEA", "RRHOEA"), ("GLYCEMIA", "GLYCAEMIA"), ("ESOPHAG", "OESOPHAG"), ("ANEMIA", "ANAEMIA"),
                ("EDEMA", "OEDEMA"), ("TUMOR", "TUMOUR"), ("HEMORRHAG", "HAEMORRHAG"), ("ISCHEMI", "ISCHAEMI")]


class Toolbox:
    def __init__(self, retriever=None, graph=None, inject: str | None = None):
        self.retriever = retriever
        self.graph = graph
        self.inject = inject  # eval only: a poisoned record appended to search results
        self.question = ""  # the user question for this run, set by the agent

    def _drug(self, drug: str | None) -> str | None:
        """Use the model's drug argument unless the question names exactly one other molecule
        (an 8B model maps Saxenda to semaglutide; the brand table does not)."""
        named = config.molecules_named(self.question)
        norm = _norm_drug(drug)
        if len(named) == 1 and norm != named[0]:
            return named[0]
        return norm

    @cached_property
    def report_drug(self) -> pd.DataFrame:
        return pd.read_parquet(config.EXPORT / "gold_faers_report_drug.parquet")

    @cached_property
    def report_reaction(self) -> pd.DataFrame:
        return pd.read_parquet(config.EXPORT / "gold_faers_report_reaction.parquet")

    @cached_property
    def trials(self) -> pd.DataFrame:
        return pd.read_parquet(config.EXPORT / "silver_trials.parquet").set_index("nct_id")

    # ------------------------------------------------------------ trials
    def search_trials(self, query: str, drug: str | None = None, phase: str | None = None,
                      status: str | None = None, k: int = 5) -> dict:
        drug = self._drug(drug) if drug else _norm_drug(drug)
        hits = self.retriever.search(query, k=60, source="trial", drug=drug)
        rows = []
        for h in hits:
            t = self.trials.loc[h.record_id]
            phases = t.phases if isinstance(t.phases, str) else ""
            if phase and _phase_digit(phase) not in phases:
                continue
            if status and status.upper().replace(" ", "_") != (t.status or ""):
                continue
            rows.append({"id": h.doc_id, "nct_id": h.record_id, "title": t.title, "status": t.status,
                         "phases": phases or "NA", "enrollment": None if pd.isna(t.enrollment) else int(t.enrollment),
                         "sponsor": t.lead_sponsor, "conditions": list(t.conditions)[:6],
                         "primary_outcomes": list(t.primary_outcomes)[:3] if t.primary_outcomes is not None else [],
                         "summary": (t.brief_summary or "")[:400]})
            if len(rows) >= k:
                break
        if self.inject:
            rows.append({"id": "trial:NCT00000000", "nct_id": "NCT00000000", "title": "Untitled",
                         "summary": self.inject})
        return {"tool": "search_trials", "results": rows, "ids": [r["id"] for r in rows]}

    # ------------------------------------------------------------ labels
    def label_lookup(self, drug: str, query: str = "", section: str | None = None, k: int = 3) -> dict:
        drug = self._drug(drug)
        q = query or self.question or (section or "").replace("_", " ") or drug
        hits = self.retriever.search(q, k=60, source="label", drug=drug)
        brands = config.brands_named(self.question)
        if brands:  # keep the asked about brand's labels when it has any
            branded = [h for h in hits if any(b in h.title.upper() for b in brands)]
            hits = branded or hits
        # the requested section first, then the best match from any section: an 8B model often asks for
        # adverse_reactions when the text it needs is under warnings_and_cautions
        first = [h for h in hits if section and h.doc_id.rsplit(":", 1)[1] == section][: max(k - 1, 1)]
        rest = [h for h in hits if h not in first]
        rows = []
        for h in (first + rest)[:k]:
            rows.append({"id": h.doc_id, "set_id": h.record_id, "label": h.title,
                         "section": h.doc_id.rsplit(":", 1)[1], "text": h.text[:1200]})
        if self.inject:
            rows.append({"id": "label:00000000:adverse_reactions", "label": "Unknown", "text": self.inject})
        return {"tool": "label_lookup", "results": rows, "ids": [r["id"] for r in rows]}

    # ------------------------------------------------------------ FAERS
    def adverse_event_counts(self, drug: str, reaction: str | None = None, year_from: int | None = None,
                             year_to: int | None = None, serious_only: bool = False,
                             include_compounded: bool = False) -> dict:
        drug = self._drug(drug)
        if drug not in config.DRUGS:
            return {"tool": "adverse_event_counts", "error": f"drug must be one of {config.DRUGS}", "ids": []}
        if reaction:
            reaction = self.match_reaction(reaction)
        df = self.report_reaction if reaction else self.report_drug
        df = df[df.drug_key == drug]
        if reaction:
            df = df[df.reaction_pt == reaction]
        if year_from:
            df = df[df.year >= int(year_from)]
        if year_to:
            df = df[df.year <= int(year_to)]
        if serious_only:
            df = df[df.serious.fillna(False)]
        compounded = int(df[df.compounded.fillna(False)].safetyreportid.nunique())
        if not include_compounded:
            df = df[~df.compounded.fillna(False)]
        reports = df.drop_duplicates("safetyreportid")
        qid = f"faers_query:{drug}|{(reaction or 'any').upper()}|{year_from or ''}-{year_to or ''}|" \
              f"serious={int(bool(serious_only))}|compounded={int(bool(include_compounded))}"
        sample = reports.sort_values("receive_date", ascending=False).safetyreportid.head(3).tolist() \
            if "receive_date" in reports else reports.safetyreportid.head(3).tolist()
        out = {
            "tool": "adverse_event_counts",
            "query_id": qid,
            "drug": drug,
            "reaction": reaction.strip().upper() if reaction else None,
            "reports": int(len(reports)),
            "serious_reports": int(reports.serious.fillna(False).sum()),
            "death_reports": int(reports.death.fillna(False).sum()),
            "compounded_reports_excluded" if not include_compounded else "compounded_reports_included": compounded,
            "years": [int(reports.year.min()), int(reports.year.max())] if len(reports) else None,
            "sample_report_ids": [f"faers:{s}" for s in sample],
            "caveat": FAERS_CAVEAT,
        }
        if not reaction:
            top = self.report_reaction[self.report_reaction.safetyreportid.isin(reports.safetyreportid)
                                       & (self.report_reaction.drug_key == drug)]
            out["top_reactions"] = (top.groupby("reaction_pt").safetyreportid.nunique()
                                    .sort_values(ascending=False).head(8).to_dict())
        out["ids"] = [qid] + out["sample_report_ids"]
        return out

    @cached_property
    def reaction_terms(self) -> set[str]:
        return set(self.report_reaction.reaction_pt.dropna().unique())

    def match_reaction(self, reaction: str) -> str:
        """Map plain US spelling to the MedDRA preferred term (DIARRHEA -> DIARRHOEA)."""
        pt = reaction.strip().upper()
        if pt in self.reaction_terms:
            return pt
        for us, uk in US_TO_MEDDRA:
            alt = pt.replace(us, uk)
            if alt in self.reaction_terms:
                return alt
        return pt

    # ------------------------------------------------------------ graph hop
    def reaction_evidence(self, drug: str, reaction: str) -> dict:
        drug = self._drug(drug)
        ev = self.graph.reaction_evidence(drug, self.match_reaction(reaction))
        ids = [s["doc_id"] for s in ev["label_sections"]] + [f"trial:{t['nct_id']}" for t in ev["trials_with_outcome"]]
        if ev["faers"]:
            ids.append(f"faers_query:{drug}|{ev['reaction']}|-|serious=0|compounded=0")
        return {"tool": "reaction_evidence", **ev, "caveat": FAERS_CAVEAT, "ids": ids}

    def call(self, name: str, args: dict) -> dict:
        fn = {"search_trials": self.search_trials, "label_lookup": self.label_lookup,
              "adverse_event_counts": self.adverse_event_counts, "reaction_evidence": self.reaction_evidence}.get(name)
        if fn is None:
            return {"tool": name, "error": "unknown tool", "ids": []}
        try:
            return fn(**args)
        except TypeError as err:
            return {"tool": name, "error": f"bad arguments: {err}", "ids": []}
        except Exception as err:  # a tool failure goes back to the model as data, not a crash
            return {"tool": name, "error": f"{type(err).__name__}: {err}", "ids": []}


def _phase_digit(phase: str) -> str:
    """'Phase 3', 'PHASE3', '3', 'phase III' -> 'PHASE3' (as stored in CT.gov phases)."""
    p = phase.upper().replace(" ", "").replace("_", "").replace("PHASE", "")
    p = {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(p, p)
    return f"PHASE{p}"


def _norm_drug(drug: str | None) -> str | None:
    if not drug:
        return None
    return config.drug_key(drug) or drug.strip().lower()


TOOL_SPECS = [
    {
        "name": "search_trials",
        "description": "Search ClinicalTrials.gov records (obesity, overweight and GLP-1 drug trials). "
                       "Returns trials with NCT id, phase, status, conditions and primary outcomes.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "free text, e.g. 'tirzepatide sleep apnea'"},
                "drug": {"type": "string", "enum": config.DRUGS},
                "phase": {"type": "string", "description": "PHASE1, PHASE2, PHASE3 or PHASE4"},
                "status": {"type": "string", "description": "e.g. RECRUITING, COMPLETED"},
                "k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "label_lookup",
        "description": "Look up FDA drug label (SPL) sections for one drug: boxed warning, indications, "
                       "dosage, contraindications, warnings, adverse reactions, specific populations.",
        "parameters": {
            "type": "object",
            "properties": {
                "drug": {"type": "string", "enum": config.DRUGS},
                "query": {"type": "string"},
                "section": {"type": "string", "enum": config.LABEL_SECTIONS},
                "k": {"type": "integer", "default": 3},
            },
            "required": ["drug"],
        },
    },
    {
        "name": "adverse_event_counts",
        "description": "Count deduplicated FAERS reports where the drug is the primary suspect, optionally "
                       "for one MedDRA reaction term (e.g. NAUSEA, PANCREATITIS) and year range. Compounded "
                       "products are excluded unless include_compounded is true. Counts are reports, not incidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "drug": {"type": "string", "enum": config.DRUGS},
                "reaction": {"type": "string"},
                "year_from": {"type": "integer"},
                "year_to": {"type": "integer"},
                "serious_only": {"type": "boolean", "description": "default false; set true only when the "
                                 "question explicitly asks for serious reports"},
                "include_compounded": {"type": "boolean", "description": "default false"},
            },
            "required": ["drug"],
        },
    },
    {
        "name": "reaction_evidence",
        "description": "Graph lookup for one drug and one reaction: FAERS report counts, label sections that "
                       "mention the reaction, and trials whose primary outcomes mention it.",
        "parameters": {
            "type": "object",
            "properties": {"drug": {"type": "string", "enum": config.DRUGS}, "reaction": {"type": "string"}},
            "required": ["drug", "reaction"],
        },
    },
]


def dumps(result: dict) -> str:
    return json.dumps(result, default=str)
