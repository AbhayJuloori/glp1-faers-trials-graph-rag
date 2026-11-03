"""Fail (exit 1) when the latest committed eval report is below release thresholds.

CI runs this before the deploy job; the eval itself runs offline because it needs the
data lake, Neo4j and a model server. Thresholds live in eval/thresholds.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    th = json.loads((ROOT / "eval" / "thresholds.json").read_text())
    agent = json.loads((ROOT / "eval" / "results" / "agent_summary.json").read_text())
    retr = json.loads((ROOT / "eval" / "results" / "retrieval_summary.json").read_text())
    hg = next(r for r in retr["overall"] if r["mode"] == "hybrid_graph")
    observed = {**{k: agent[k] for k in th if k in agent}, "retrieval_recall@5": hg["recall@5"],
                "false_refusal_rate_max": agent["false_refusal_rate"]}
    failed = []
    for k, v in th.items():
        got = observed.get(k)
        ok = got is not None and (got <= v if k.endswith("_rate_max") else got >= v)
        print(f"{'PASS' if ok else 'FAIL'} {k}: {got} (threshold {v})")
        if not ok:
            failed.append(k)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
