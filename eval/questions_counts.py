"""Count and multi hop questions, appended to eval/questions.jsonl. Gold numbers are not stored here:
evaluate.recount() recomputes them from the gold tables at scoring time."""

import json
from pathlib import Path

C = [
    ("c01", "How many FAERS reports list pancreatitis with tirzepatide as the primary suspect drug?",
     dict(drug="tirzepatide", reaction="PANCREATITIS")),
    ("c02", "How many adverse event reports mention nausea for semaglutide?", dict(drug="semaglutide", reaction="NAUSEA")),
    ("c03", "Number of FAERS reports of vomiting with Mounjaro?", dict(drug="tirzepatide", reaction="VOMITING")),
    ("c04", "How many reports of diarrhea list liraglutide as primary suspect?", dict(drug="liraglutide", reaction="DIARRHOEA")),
    ("c05", "How many FAERS reports of gallstones (cholelithiasis) name semaglutide?",
     dict(drug="semaglutide", reaction="CHOLELITHIASIS")),
    ("c06", "How many reports of suicidal ideation were filed for semaglutide?",
     dict(drug="semaglutide", reaction="SUICIDAL IDEATION")),
    ("c07", "How many FAERS reports list Zepbound or Mounjaro as primary suspect in 2024?",
     dict(drug="tirzepatide", year_from=2024, year_to=2024)),
    ("c08", "How many serious FAERS reports name liraglutide as primary suspect?", dict(drug="liraglutide", serious_only=True)),
    ("c09", "How many FAERS reports of intestinal obstruction list semaglutide?",
     dict(drug="semaglutide", reaction="INTESTINAL OBSTRUCTION")),
    ("c10", "Between 2022 and 2023, how many FAERS reports named semaglutide as primary suspect?",
     dict(drug="semaglutide", year_from=2022, year_to=2023)),
    ("c11", "How many hypoglycemia reports list liraglutide?", dict(drug="liraglutide", reaction="HYPOGLYCAEMIA")),
    ("c12", "How many FAERS reports of constipation involve tirzepatide?", dict(drug="tirzepatide", reaction="CONSTIPATION")),
    ("c13", "How many injection site pain reports list tirzepatide?", dict(drug="tirzepatide", reaction="INJECTION SITE PAIN")),
    ("c14", "Total number of FAERS reports with liraglutide as primary suspect?", dict(drug="liraglutide")),
    ("c15", "How many reports of impaired gastric emptying name semaglutide?",
     dict(drug="semaglutide", reaction="IMPAIRED GASTRIC EMPTYING")),
]
M = [
    ("m01", "Is pancreatitis mentioned in the tirzepatide label, and how many FAERS reports list it?",
     dict(drug="tirzepatide", reaction="PANCREATITIS")),
    ("m02", "Does the semaglutide label mention cholelithiasis, and how many reports are in FAERS?",
     dict(drug="semaglutide", reaction="CHOLELITHIASIS")),
    ("m03", "For liraglutide and hypoglycemia: what does the label say and how many FAERS reports are there?",
     dict(drug="liraglutide", reaction="HYPOGLYCAEMIA")),
    ("m04", "Nausea with tirzepatide: label mention plus FAERS report count?", dict(drug="tirzepatide", reaction="NAUSEA")),
    ("m05", "Is acute kidney injury covered by the semaglutide label, and how many FAERS reports list it?",
     dict(drug="semaglutide", reaction="ACUTE KIDNEY INJURY")),
    ("m06", "Does the liraglutide label warn about pancreatitis and how many reports name it in FAERS?",
     dict(drug="liraglutide", reaction="PANCREATITIS")),
]

rows = [dict(id=i, type="count", question=q, gold_tools=["adverse_event_counts", "reaction_evidence"],
             gold_drug=g["drug"], gold=g) for i, q, g in C]
rows += [dict(id=i, type="multihop", question=q, gold_tools=["reaction_evidence", "adverse_event_counts"],
              gold_drug=g["drug"], gold=g) for i, q, g in M]
root = Path(__file__).parent
base = (root / "questions_base.jsonl").read_text().splitlines()
(root / "questions.jsonl").write_text("\n".join(base + [json.dumps(r) for r in rows]) + "\n")
print(len(base) + len(rows))
