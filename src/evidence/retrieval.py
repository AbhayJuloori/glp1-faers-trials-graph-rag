"""Hybrid retrieval over trial records and label sections.

BM25 catches exact tokens (NCT IDs, drug and brand names, MedDRA terms) that
embeddings blur; dense vectors catch paraphrases. Rankings are fused with
reciprocal rank fusion, and the optional graph step adds trials linked to the
drug and condition entities found in the query (see evidence.graph).

Build: python -m evidence.retrieval
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from evidence import config

CHUNK_CHARS = 1000
CHUNK_OVERLAP = 200
RRF_K = 60
TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")
STOP = set("the a an of and or in on for to with by is are was be as at from this that which what how".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def chunk(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text]
    out, start = [], 0
    while start < len(text):
        out.append(text[start : start + CHUNK_CHARS])
        start += CHUNK_CHARS - CHUNK_OVERLAP
    return out


def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def build_index() -> dict:
    docs = pd.read_parquet(config.EXPORT / "gold_documents.parquet")
    rows = []
    for d in docs.itertuples(index=False):
        # Trial chunks repeat the title so every chunk carries the record's identity.
        for i, c in enumerate(chunk(d.text)):
            text = c if i == 0 or d.source != "trial" else f"{d.title}\n{c}"
            rows.append({"chunk_id": f"{d.doc_id}#{i}", "doc_id": d.doc_id, "source": d.source,
                         "record_id": d.record_id, "title": d.title, "drug_keys": list(d.drug_keys), "text": text})
    chunks = pd.DataFrame(rows)
    enc = _encoder()
    emb = enc.encode(chunks.text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    config.INDEX.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(config.INDEX / "chunks.parquet")
    np.save(config.INDEX / "embeddings.npy", emb.astype(np.float32))
    stats = {"documents": len(docs), "chunks": len(chunks), "dim": int(emb.shape[1]), "model": config.EMBED_MODEL}
    (config.INDEX / "index_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


@dataclass
class Hit:
    doc_id: str
    source: str
    record_id: str
    title: str
    score: float
    text: str

    def as_dict(self, snippet_chars: int = 600) -> dict:
        return {"doc_id": self.doc_id, "source": self.source, "record_id": self.record_id,
                "title": self.title, "score": round(self.score, 4), "text": self.text[:snippet_chars]}


class Retriever:
    def __init__(self, graph=None):
        self.chunks = pd.read_parquet(config.INDEX / "chunks.parquet")
        self.emb = np.load(config.INDEX / "embeddings.npy")
        self.bm25 = BM25Okapi([tokenize(t) for t in self.chunks.text])
        self.enc = _encoder()
        self.graph = graph
        self.doc_first = self.chunks.groupby("doc_id").head(1).set_index("doc_id")

    def _mask(self, source: str | None, drug: str | None) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        if source:
            m &= (self.chunks.source == source).to_numpy()
        if drug:
            m &= self.chunks.drug_keys.map(lambda ks: drug in ks).to_numpy()
        return m

    @staticmethod
    def _doc_ranking(chunk_scores: np.ndarray, chunks: pd.DataFrame, mask: np.ndarray, depth: int) -> list[str]:
        idx = np.where(mask)[0]
        order = idx[np.argsort(-chunk_scores[idx])]
        seen, out = set(), []
        for i in order:
            d = chunks.doc_id.iat[i]
            if d not in seen:
                seen.add(d)
                out.append(d)
                if len(out) >= depth:
                    break
        return out

    def rank(self, query: str, mode: str = "hybrid", source: str | None = None,
             drug: str | None = None, depth: int = 50) -> list[tuple[str, float]]:
        mask = self._mask(source, drug)
        lists: list[list[str]] = []
        if mode in ("bm25", "hybrid", "hybrid_graph"):
            lists.append(self._doc_ranking(self.bm25.get_scores(tokenize(query)), self.chunks, mask, depth))
        if mode in ("dense", "hybrid", "hybrid_graph"):
            q = self.enc.encode([query], normalize_embeddings=True)[0]
            lists.append(self._doc_ranking(self.emb @ q, self.chunks, mask, depth))
        if mode == "hybrid_graph" and self.graph is not None:
            g = self.graph.candidate_docs(query, source=source, drug=drug, limit=depth)
            if g:
                lists.append(g)
        scores: dict[str, float] = {}
        for lst in lists:
            for r, d in enumerate(lst):
                scores[d] = scores.get(d, 0.0) + 1.0 / (RRF_K + r + 1)
        return sorted(scores.items(), key=lambda kv: -kv[1])[:depth]

    def search(self, query: str, k: int = 5, mode: str = "hybrid_graph", source: str | None = None,
               drug: str | None = None) -> list[Hit]:
        hits = []
        for doc_id, s in self.rank(query, mode=mode, source=source, drug=drug, depth=max(k, 50))[:k]:
            first = self.doc_first.loc[doc_id]
            text = "\n".join(self.chunks.text[self.chunks.doc_id == doc_id].tolist()[:2])
            hits.append(Hit(doc_id, first.source, first.record_id, first.title, s, text))
        return hits


if __name__ == "__main__":
    print(json.dumps(build_index(), indent=2))
