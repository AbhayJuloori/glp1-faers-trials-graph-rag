"""Neo4j knowledge graph linking drugs, trials, conditions, label sections and reported reactions.

(:Drug)<-[:STUDIES]-(:Trial)-[:FOR_CONDITION]->(:Condition)
(:Trial)-[:SPONSORED_BY]->(:Sponsor)
(:Drug)-[:HAS_LABEL]->(:Label)-[:HAS_SECTION]->(:Section)-[:MENTIONS]->(:Reaction)
(:Drug)-[:REPORTED_WITH {reports, serious, deaths, compounded_reports}]->(:Reaction)

REPORTED_WITH carries FAERS report counts (primary suspect, deduplicated, compounded products
counted separately in compounded_reports).
They are counts of reports, not incidence.

Load: python -m evidence.graph
"""

from __future__ import annotations

import json
import re

import pandas as pd
from neo4j import GraphDatabase

from evidence import config

TOP_REACTIONS_PER_DRUG = 400
MENTION_SECTIONS = {"adverse_reactions", "warnings_and_cautions", "boxed_warning", "contraindications"}


def _batches(rows: list[dict], n: int = 2000):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def driver():
    return GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))


def load() -> dict:
    trials = pd.read_parquet(config.EXPORT / "silver_trials.parquet")
    sections = pd.read_parquet(config.EXPORT / "silver_label_sections.parquet")
    rr = pd.read_parquet(config.EXPORT / "gold_faers_report_reaction.parquet")

    trial_rows = [
        {"nct_id": t.nct_id, "title": t.title, "status": t.status, "phases": t.phases or "NA",
         "start_date": t.start_date, "enrollment": int(t.enrollment) if pd.notna(t.enrollment) else None,
         "sponsor": t.lead_sponsor, "study_type": t.study_type,
         "drugs": list(t.drug_keys),
         "conditions": sorted({c.strip().lower() for c in (t.conditions if t.conditions is not None else []) if c}),
         "outcomes": " | ".join(t.primary_outcomes) if t.primary_outcomes is not None else ""}
        for t in trials.itertuples(index=False)
    ]

    comp = rr.compounded.fillna(False)
    agg = rr[~comp].groupby(["drug_key", "reaction_pt"]).agg(
        reports=("safetyreportid", "nunique"),
        serious=("serious", "sum"),
        deaths=("death", "sum"),
    ).reset_index()
    comp_n = rr[comp].groupby(["drug_key", "reaction_pt"]).safetyreportid.nunique().rename("compounded_reports")
    agg = agg.join(comp_n, on=["drug_key", "reaction_pt"]).fillna({"compounded_reports": 0})
    agg = agg.sort_values("reports", ascending=False).groupby("drug_key").head(TOP_REACTIONS_PER_DRUG)
    edge_rows = [dict(drug=r.drug_key, pt=r.reaction_pt, reports=int(r.reports), serious=int(r.serious),
                      deaths=int(r.deaths), compounded_reports=int(r.compounded_reports)) for r in agg.itertuples()]

    section_rows, mention_rows = [], []
    pts = sorted(set(agg.reaction_pt))
    for s in sections.itertuples(index=False):
        doc_id = f"label:{s.set_id}:{s.section}"
        section_rows.append({"doc_id": doc_id, "set_id": s.set_id, "section": s.section, "brand": s.brand,
                             "drug": s.drug_key, "version": int(s.version), "effective_time": s.effective_time})
        if s.section in MENTION_SECTIONS:
            low = s.text.lower()
            for pt in pts:
                if len(pt) >= 5 and re.search(r"\b" + re.escape(pt.lower()) + r"\b", low):
                    mention_rows.append({"doc_id": doc_id, "pt": pt})

    with driver() as drv, drv.session() as ses:
        ses.run("MATCH (n) DETACH DELETE n")
        for c in ["CREATE CONSTRAINT IF NOT EXISTS FOR (n:Trial) REQUIRE n.nct_id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Drug) REQUIRE n.name IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Condition) REQUIRE n.name IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Reaction) REQUIRE n.pt IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Section) REQUIRE n.doc_id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Label) REQUIRE n.set_id IS UNIQUE",
                  "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Sponsor) REQUIRE n.name IS UNIQUE"]:
            ses.run(c)
        ses.run("UNWIND $d AS name MERGE (:Drug {name: name})", d=config.DRUGS)
        for b in _batches(trial_rows):
            ses.run(
                """UNWIND $rows AS r
                MERGE (t:Trial {nct_id: r.nct_id})
                SET t.title = r.title, t.status = r.status, t.phases = r.phases, t.start_date = r.start_date,
                    t.enrollment = r.enrollment, t.study_type = r.study_type, t.outcomes = r.outcomes
                FOREACH (s IN CASE WHEN r.sponsor IS NULL THEN [] ELSE [r.sponsor] END |
                    MERGE (sp:Sponsor {name: s}) MERGE (t)-[:SPONSORED_BY]->(sp))
                FOREACH (c IN r.conditions | MERGE (cn:Condition {name: c}) MERGE (t)-[:FOR_CONDITION]->(cn))
                WITH t, r UNWIND r.drugs AS dn
                MATCH (d:Drug {name: dn}) MERGE (t)-[:STUDIES]->(d)""",
                rows=b,
            )
        for b in _batches(section_rows):
            ses.run(
                """UNWIND $rows AS r
                MATCH (d:Drug {name: r.drug})
                MERGE (l:Label {set_id: r.set_id}) SET l.brand = r.brand, l.version = r.version,
                    l.effective_time = r.effective_time
                MERGE (d)-[:HAS_LABEL]->(l)
                MERGE (s:Section {doc_id: r.doc_id}) SET s.section = r.section
                MERGE (l)-[:HAS_SECTION]->(s)""",
                rows=b,
            )
        for b in _batches(edge_rows):
            ses.run(
                """UNWIND $rows AS r
                MATCH (d:Drug {name: r.drug}) MERGE (x:Reaction {pt: r.pt})
                MERGE (d)-[e:REPORTED_WITH]->(x)
                SET e.reports = r.reports, e.serious = r.serious, e.deaths = r.deaths,
                    e.compounded_reports = r.compounded_reports""",
                rows=b,
            )
        for b in _batches(mention_rows):
            ses.run(
                """UNWIND $rows AS r MATCH (s:Section {doc_id: r.doc_id}), (x:Reaction {pt: r.pt})
                MERGE (s)-[:MENTIONS]->(x)""",
                rows=b,
            )
        counts = {rec["label"]: rec["n"] for rec in ses.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")}
        counts.update({f"rel_{rec['t']}": rec["n"] for rec in ses.run(
            "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n")})
    out = config.DATA / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "graph_counts.json").write_text(json.dumps(counts, indent=2))
    return counts


class Graph:
    """Read-only access used by retrieval and the agent tools."""

    def __init__(self):
        self.drv = driver()
        with self.drv.session() as ses:
            self.conditions = [r["n"] for r in ses.run("MATCH (c:Condition) RETURN c.name AS n")]
            self.reactions = [r["n"] for r in ses.run("MATCH (x:Reaction) RETURN x.pt AS n")]
        self._cond_set = {c for c in self.conditions if len(c) >= 4}

    def close(self):
        self.drv.close()

    def _run(self, q: str, **params) -> list[dict]:
        with self.drv.session(default_access_mode="READ") as ses:
            return [r.data() for r in ses.run(q, **params)]

    def entities(self, query: str) -> dict:
        low = query.lower()
        drugs = [k for k, p in config.DRUG_PATTERNS.items() if p.search(query)]
        conds = [c for c in self._cond_set if re.search(r"\b" + re.escape(c) + r"\b", low)]
        # keep the most specific condition strings ("type 2 diabetes" over "diabetes")
        conds = [c for c in conds if not any(c != o and c in o for o in conds)]
        reacts = [r for r in self.reactions if len(r) >= 5 and re.search(r"\b" + re.escape(r.lower()) + r"\b", low)]
        return {"drugs": drugs, "conditions": conds, "reactions": reacts}

    def candidate_docs(self, query: str, source: str | None = None, drug: str | None = None,
                       limit: int = 50) -> list[str]:
        ent = self.entities(query)
        drugs = [drug] if drug else ent["drugs"]
        out: list[str] = []
        if source in (None, "trial") and drugs and ent["conditions"]:
            rows = self._run(
                """MATCH (t:Trial)-[:STUDIES]->(d:Drug), (t)-[:FOR_CONDITION]->(c:Condition)
                WHERE d.name IN $drugs AND c.name IN $conds
                RETURN DISTINCT t.nct_id AS id, coalesce(t.enrollment, 0) AS n ORDER BY n DESC LIMIT $limit""",
                drugs=drugs, conds=ent["conditions"], limit=limit)
            out += [f"trial:{r['id']}" for r in rows]
        if source in (None, "label") and drugs and ent["reactions"]:
            rows = self._run(
                """MATCH (d:Drug)-[:HAS_LABEL]->(:Label)-[:HAS_SECTION]->(s:Section)-[:MENTIONS]->(x:Reaction)
                WHERE d.name IN $drugs AND x.pt IN $pts
                RETURN DISTINCT s.doc_id AS id LIMIT $limit""",
                drugs=drugs, pts=ent["reactions"], limit=limit)
            out += [r["id"] for r in rows]
        return out

    def reaction_evidence(self, drug: str, reaction: str) -> dict:
        pt = reaction.strip().upper()
        edge = self._run(
            """MATCH (d:Drug {name: $drug})-[e:REPORTED_WITH]->(x:Reaction {pt: $pt})
            RETURN e.reports AS reports, e.serious AS serious, e.deaths AS deaths,
                   e.compounded_reports AS compounded_reports""", drug=drug, pt=pt)
        sections = self._run(
            """MATCH (d:Drug {name: $drug})-[:HAS_LABEL]->(l:Label)-[:HAS_SECTION]->(s:Section)-[:MENTIONS]->
                  (:Reaction {pt: $pt})
            RETURN s.doc_id AS doc_id, l.brand AS brand, s.section AS section ORDER BY doc_id""", drug=drug, pt=pt)
        trials = self._run(
            """MATCH (t:Trial)-[:STUDIES]->(:Drug {name: $drug})
            WHERE toLower(t.outcomes) CONTAINS toLower($term)
            RETURN t.nct_id AS nct_id, t.title AS title, t.phases AS phases ORDER BY nct_id LIMIT 10""",
            drug=drug, term=reaction.strip())
        return {"drug": drug, "reaction": pt, "faers": edge[0] if edge else None,
                "label_sections": sections, "trials_with_outcome": trials}


if __name__ == "__main__":
    print(json.dumps(load(), indent=2))
