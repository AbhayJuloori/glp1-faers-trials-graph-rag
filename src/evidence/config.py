"""Paths, drug vocabulary and service settings shared across the pipeline and agent."""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("EVIDENCE_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
LAKE = DATA / "lake"  # Delta tables: bronze_*, silver_*, gold_*
EXPORT = DATA / "export"  # parquet copies of gold tables read by the agent tools
INDEX = DATA / "index"  # BM25 + embedding index

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "glp1evidence")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")  # ollama | openai_compatible
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3:8b")
# USD per million tokens for an openai_compatible endpoint, copied from the provider's price page for
# LLM_MODEL. Ollama runs locally and is recorded as $0. Unset on an API run: cost is reported as None.
LLM_PRICE_PROMPT_PER_MTOK = os.environ.get("LLM_PRICE_PROMPT_PER_MTOK")
LLM_PRICE_COMPLETION_PER_MTOK = os.environ.get("LLM_PRICE_COMPLETION_PER_MTOK")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Brand names map to the molecule. openFDA tags some Ozempic reports with the
# generic "ORAL SEMAGLUTIDE" because one SPL covers both Ozempic and Rybelsus,
# so the molecule is matched on any name and the route is not inferred from it.
DRUG_PATTERNS = {
    "semaglutide": re.compile(r"SEMAGLUTIDE|OZEMPIC|WEGOVY|RYBELSUS", re.I),
    "tirzepatide": re.compile(r"TIRZEPATIDE|MOUNJARO|ZEPBOUND", re.I),
    "liraglutide": re.compile(r"LIRAGLUTIDE|VICTOZA|SAXENDA|XULTOPHY", re.I),
}
BRANDS = ["OZEMPIC", "WEGOVY", "RYBELSUS", "MOUNJARO", "ZEPBOUND", "VICTOZA", "SAXENDA", "XULTOPHY"]
# No product says "compounded" in FAERS. Compounded semaglutide and tirzepatide show up as the
# molecule mixed with additives no approved GLP-1 product contains (B12, B6, glycine, L-carnitine,
# NAD). Bare generic names ("SEMAGLUTIDE") may also be compounded but cannot be told apart.
COMPOUNDED = re.compile(
    r"COMPOUND|COBALAMIN|PYRIDOXINE|GLYCINE|LEVOCARNITINE|CARNITINE|NIACINAMIDE|NADIDE|INOSITOL|"
    r"METHIONINE|CHOLINE|CITRULLINE|CHROMIUM", re.I)
DRUGS = list(DRUG_PATTERNS)
BRAND_TO_DRUG = {b: drug_key_name for drug_key_name, pat in DRUG_PATTERNS.items() for b in BRANDS if pat.search(b)}

# SPL sections kept for retrieval (openFDA drug/label field names).
LABEL_SECTIONS = [
    "boxed_warning",
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings_and_cautions",
    "adverse_reactions",
    "drug_interactions",
    "use_in_specific_populations",
    "pregnancy",
    "overdosage",
    "clinical_studies",
]


def drug_key(text: str | None) -> str | None:
    if not text:
        return None
    for key, pat in DRUG_PATTERNS.items():
        if pat.search(text):
            return key
    return None


def molecules_named(text: str) -> list[str]:
    """Molecules a question names, by generic or brand name."""
    return [k for k, p in DRUG_PATTERNS.items() if p.search(text or "")]


def brands_named(text: str) -> list[str]:
    up = (text or "").upper()
    return [b for b in BRANDS if re.search(r"\b" + b + r"\b", up)]
