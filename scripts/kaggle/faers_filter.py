"""Filter the openFDA drug/event bulk download to reports that name a GLP-1 drug.

Runs as a Kaggle kernel: the full bulk set is ~100 GB zipped, too much for a laptop.
Every report where any drug entry names semaglutide, tirzepatide or liraglutide
(medicinal product text, active ingredient or openFDA generic name) is kept whole;
drug role (primary suspect, concomitant) is decided later in the silver layer.
Output: glp1_reports.jsonl.gz + scan_stats.json in /kaggle/working.
"""

import gzip
import io
import json
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

PAT = re.compile(
    r"SEMAGLUTIDE|TIRZEPATIDE|LIRAGLUTIDE|OZEMPIC|WEGOVY|RYBELSUS|MOUNJARO|ZEPBOUND|VICTOZA|SAXENDA|XULTOPHY",
    re.I,
)
MIN_YEAR = 2010  # liraglutide (Victoza) approved January 2010


def drug_text(d):
    parts = [d.get("medicinalproduct") or "", (d.get("activesubstance") or {}).get("activesubstancename") or ""]
    parts += (d.get("openfda") or {}).get("generic_name", [])
    parts += (d.get("openfda") or {}).get("brand_name", [])
    return " ".join(parts)


def process(part):
    url = part["file"]
    for attempt in range(5):
        try:
            raw = urllib.request.urlopen(url, timeout=300).read()
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    else:
        return url, 0, 0, None, "download failed"
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        data = json.loads(zf.read(name))
    rows = data.get("results", [])
    kept = [r for r in rows if any(PAT.search(drug_text(d)) for d in (r.get("patient") or {}).get("drug", []))]
    lines = "".join(json.dumps(r) + "\n" for r in kept)
    return url, len(rows), len(kept), lines, None


def main():
    idx = json.load(urllib.request.urlopen("https://api.fda.gov/download.json"))
    parts = idx["results"]["drug"]["event"]["partitions"]
    meta_total = idx["results"]["drug"]["event"]["total_records"]
    todo = []
    for p in parts:
        m = re.match(r"(\d{4})", p["display_name"])
        if m and int(m.group(1)) >= MIN_YEAR:
            todo.append(p)
    print(f"{len(todo)} of {len(parts)} partitions from {MIN_YEAR}", flush=True)
    stats = {"partitions": len(todo), "scanned": 0, "kept": 0, "failed": [], "bulk_total_records": meta_total,
             "export_date": idx["results"]["drug"]["event"].get("export_date")}
    t0 = time.time()
    with gzip.open("/kaggle/working/glp1_reports.jsonl.gz", "wt") as out, ProcessPoolExecutor(4) as ex:
        futs = [ex.submit(process, p) for p in todo]
        for i, f in enumerate(as_completed(futs)):
            url, n, k, lines, err = f.result()
            if err:
                stats["failed"].append(url)
                continue
            out.write(lines)
            stats["scanned"] += n
            stats["kept"] += k
            if i % 50 == 0:
                print(f"{i}/{len(todo)} scanned {stats['scanned']} kept {stats['kept']} {time.time()-t0:.0f}s", flush=True)
    json.dump(stats, open("/kaggle/working/scan_stats.json", "w"), indent=2)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
