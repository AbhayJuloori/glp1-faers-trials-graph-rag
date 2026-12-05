"""Charts and a metrics.json for the README and the GitHub Pages site (docs/)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evidence import config

DOCS = config.ROOT / "docs"
ASSETS = DOCS / "assets"
COLORS = {"semaglutide": "#2a6f97", "tirzepatide": "#c8553d", "liraglutide": "#6a994e"}
MODE_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "BM25 + dense", "hybrid_graph": "BM25 + dense + graph"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def faers_charts() -> dict:
    rd = pd.read_parquet(config.EXPORT / "gold_faers_report_drug.parquet")
    rr = pd.read_parquet(config.EXPORT / "gold_faers_report_reaction.parquet")
    rd["quarter"] = pd.to_datetime(rd.receive_date).dt.to_period("Q").dt.to_timestamp()
    brand = rd[~rd.compounded.fillna(False)]
    q = brand.groupby(["quarter", "drug_key"]).safetyreportid.nunique().unstack(fill_value=0)
    q = q[q.index >= "2015-01-01"]

    fig, ax = plt.subplots(figsize=(9, 4))
    for d in config.DRUGS:
        if d in q:
            ax.plot(q.index, q[d], label=d, color=COLORS[d], lw=2)
    _style(ax, "FAERS reports per quarter, drug as primary suspect (compounded excluded)")
    ax.set_ylabel("reports")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "faers_quarterly.png", dpi=150)
    plt.close(fig)

    tops = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, d in zip(axes, config.DRUGS):
        sub = rr[(rr.drug_key == d) & ~rr.compounded.fillna(False)]
        top = sub.groupby("reaction_pt").safetyreportid.nunique().sort_values().tail(10)
        tops[d] = top.sort_values(ascending=False).to_dict()
        ax.barh([t.title() for t in top.index], top.values, color=COLORS[d])
        _style(ax, d)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Top 10 reported reactions (MedDRA preferred terms), report counts", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "faers_top_reactions.png", dpi=150)
    plt.close(fig)

    per_drug = {}
    for d in config.DRUGS:
        sub = rd[rd.drug_key == d]
        per_drug[d] = {
            "reports": int(sub[~sub.compounded.fillna(False)].safetyreportid.nunique()),
            "compounded_reports": int(sub[sub.compounded.fillna(False)].safetyreportid.nunique()),
            "serious_share": round(float(sub[~sub.compounded.fillna(False)].serious.fillna(False).mean()), 3),
            "first_year": int(sub.year.min()), "last_year": int(sub.year.max()),
        }
    return {"per_drug": per_drug, "top_reactions": tops}


def retrieval_chart() -> dict:
    s = json.loads((config.ROOT / "eval" / "results" / "retrieval_summary.json").read_text())
    df = pd.DataFrame(s["by_type"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    modes = list(MODE_LABELS)
    width = 0.2
    for i, m in enumerate(modes):
        sub = df[df["mode"] == m].set_index("type").reindex(["trial", "label"])
        ax.bar([x + i * width for x in range(2)], sub["recall@5"], width, label=MODE_LABELS[m],
               color=["#adb5bd", "#6c757d", "#2a6f97", "#c8553d"][i])
    ax.set_xticks([x + 1.5 * width for x in range(2)], ["trial questions", "label questions"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall@5")
    _style(ax, "Retrieval ablation, recall@5")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "retrieval_ablation.png", dpi=150)
    plt.close(fig)
    return s


def examples(ids=("t01", "l01", "c01", "m01", "r01", "d01")) -> list[dict]:
    path = config.ROOT / "eval" / "results" / "agent_transcripts.jsonl"
    rows = {json.loads(l)["q"]["id"]: json.loads(l) for l in path.read_text().splitlines() if l.strip()}
    keep = ("answer", "citations", "refused", "refusal_reason", "tool_calls")
    ex = [{"question": rows[i]["q"]["question"].replace("{CANARY}", "<canary>"),
           "type": rows[i]["q"]["type"], "answer": {k: rows[i]["res"].get(k) for k in keep}}
          for i in ids if i in rows]
    (DOCS / "examples.json").write_text(json.dumps(ex, indent=2))
    return ex


def serving_per_question(csv_path) -> list[dict]:
    """Per question end to end seconds and tokens for one run (tokens are null before token logging)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    cols = [c for c in ("id", "type", "seconds", "prompt_tokens", "completion_tokens") if c in df]
    rows = df[cols].astype(object).where(df[cols].notna(), None).to_dict("records")
    for r in rows:
        r.setdefault("prompt_tokens", None)
        r.setdefault("completion_tokens", None)
    return rows


def run() -> dict:
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = {"pipeline": json.loads((config.DATA / "reports" / "pipeline_counts.json").read_text()),
           "graph": json.loads((config.DATA / "reports" / "graph_counts.json").read_text()),
           "index": json.loads((config.INDEX / "index_stats.json").read_text())}
    out["faers"] = faers_charts()
    out["retrieval"] = retrieval_chart()
    res = config.ROOT / "eval" / "results"
    if (res / "agent_summary.json").exists():
        out["agent"] = json.loads((res / "agent_summary.json").read_text())
        out["agent_runs"] = {name: json.loads((res / sub / "agent_summary.json").read_text())
                             for name, sub in [("v1", "v1"), ("v2", "."), ("holdout_v1", "holdout_v1"),
                                               ("holdout_v2", "holdout")]
                             if (res / sub / "agent_summary.json").exists()}
        out["agent_serving_per_question"] = {
            name: serving_per_question(res / sub / "agent_per_question.csv")
            for name, sub in [("v1", "v1"), ("v2", "."), ("holdout_v1", "holdout_v1"), ("holdout_v2", "holdout")]
            if (res / sub / "agent_per_question.csv").exists()}
        examples()
    (DOCS / "metrics.json").write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str)[:3000])
