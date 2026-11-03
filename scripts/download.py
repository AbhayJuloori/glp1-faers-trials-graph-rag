"""Download raw sources into data/raw.

- openFDA drug/event: every report naming semaglutide, tirzepatide or liraglutide
  (generic or brand name, any role). Primary suspect filtering happens in silver.
- ClinicalTrials.gov API v2: interventional and observational studies for obesity
  or a GLP-1 drug.
- openFDA drug/label: SPL labels whose generic name is one of the three drugs.

Stdlib only so it runs before the package environment exists.
Usage: python scripts/download.py [faers|trials|labels|all]
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BRANDS = ["ozempic", "wegovy", "rybelsus", "mounjaro", "zepbound", "victoza", "saxenda"]
GENERICS = ["semaglutide", "tirzepatide", "liraglutide"]

FAERS_QUERY = (
    f"patient.drug.openfda.generic_name:({' OR '.join(GENERICS)})"
    f" OR patient.drug.medicinalproduct:({' OR '.join(GENERICS + BRANDS)})"
)


def get(url: str, retries: int = 6) -> tuple[dict, str | None]:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                link = resp.headers.get("Link")
                return json.loads(resp.read()), link
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return {"results": []}, None
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def next_link(link: str | None) -> str | None:
    if not link:
        return None
    m = re.search(r"<([^>]+)>;\s*rel=\"next\"", link)
    return m.group(1) if m else None


def download_faers() -> None:
    out = RAW / "faers"
    out.mkdir(parents=True, exist_ok=True)
    params = {"search": FAERS_QUERY, "limit": 1000, "sort": "receivedate:asc"}
    url: str | None = "https://api.fda.gov/drug/event.json?" + urllib.parse.urlencode(params)
    page = 0
    total = 0
    while url:
        target = out / f"page_{page:05d}.jsonl.gz"
        data, link = get(url)
        rows = data.get("results", [])
        if not rows:
            break
        if not target.exists():
            with gzip.open(target, "wt") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        total += len(rows)
        if page % 20 == 0:
            print(f"faers page {page} rows {total} of {data['meta']['results']['total']}", flush=True)
        page += 1
        url = next_link(link)
        time.sleep(0.3)
    print(f"faers done: {page} pages, {total} rows", flush=True)


def download_trials() -> None:
    out = RAW / "trials"
    out.mkdir(parents=True, exist_ok=True)
    term = " OR ".join(GENERICS + ["GLP-1"])
    params = {
        "query.cond": "obesity OR overweight",
        "pageSize": 500,
        "format": "json",
    }
    queries = [params, {"query.intr": term, "pageSize": 500, "format": "json"}]
    for qi, base in enumerate(queries):
        token = None
        page = 0
        while True:
            p = dict(base)
            if token:
                p["pageToken"] = token
            data, _ = get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(p))
            with gzip.open(out / f"q{qi}_page_{page:04d}.json.gz", "wt") as fh:
                json.dump(data.get("studies", []), fh)
            page += 1
            token = data.get("nextPageToken")
            if not token:
                break
            time.sleep(0.3)
        print(f"trials query {qi}: {page} pages", flush=True)


def download_labels() -> None:
    out = RAW / "labels"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in GENERICS:
        params = {"search": f"openfda.generic_name:{g}", "limit": 1000}
        data, _ = get("https://api.fda.gov/drug/label.json?" + urllib.parse.urlencode(params))
        rows.extend(data.get("results", []))
        print(f"labels {g}: {len(data.get('results', []))}", flush=True)
        time.sleep(0.3)
    with gzip.open(out / "labels.jsonl.gz", "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("labels", "all"):
        download_labels()
    if what in ("trials", "all"):
        download_trials()
    if what in ("faers", "all"):
        download_faers()
