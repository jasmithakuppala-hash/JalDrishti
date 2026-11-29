"""Independently reconcile the audit exports to the 15 original source files."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "audit"


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=120000)
def parse(value, fmt):
    try:
        return datetime.strptime(value.strip(), fmt)
    except ValueError:
        return None


def main():
    records = read("dataset_summary.csv")
    sources = {p.name for p in ROOT.iterdir() if p.suffix.lower() in {".csv",".geojson",".pdf"}}
    assert len(records) == len(sources) == 15 and {r["file"] for r in records} == sources
    rollups = []
    for name in ["locations.csv","monthly_coverage.csv","district_coverage.csv"]:
        totals = Counter()
        for r in read(name):
            totals[r["file"]] += int(r["rows"])
        rollups.append(totals)
    total = 0
    for r in records:
        p = ROOT / r["file"]
        assert p.stat().st_size == int(r["bytes"])
        with p.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == r["sha256"]
        if p.suffix == ".pdf":
            with pymupdf.open(p) as doc:
                assert len(doc) == int(r["pages"])
        elif p.suffix == ".geojson":
            features=json.loads(p.read_bytes())["features"]
            assert len(features)==int(r["rows"])
            assert set(json.loads(r["column_names"])) == set().union(*(f["properties"] for f in features))
        else:
            with p.open(encoding=r["encoding"],newline="") as stream:
                reader=csv.reader(stream,strict=True)
                header=next(reader)
                if header[0]=="latitude":
                    assert dict(zip(header,next(reader),strict=True))==json.loads(r["metadata"])
                    assert not next(reader)
                    header=next(reader)
                assert header==json.loads(r["column_names"]) and len(header)==int(r["columns"])
                col=header.index(r["date_basis"])
                fmt={"SlNo":"%d-%m-%Y %H:%M","Well ID":"%d-%m-%Y","District":"%d-%b-%y",
                     "State":"%Y-%m-%d","time":"%Y-%m-%d"}[header[0]]
                times=set()
                rows=invalid=0
                for row in reader:
                    assert len(row)==len(header), (p,reader.line_num)
                    rows+=1
                    ts=parse(row[col],fmt)
                    if ts is None:
                        invalid+=1
                    else:
                        times.add(ts)
                assert invalid==int(r["invalid_dates"])
                assert str(min(times))==r["start"] and str(max(times))==r["end"]
                assert rows==int(r["rows"]) and all(c[p.name]==rows for c in rollups)
                total+=rows
        print(f"Verified {p.name}",flush=True)
    print(f"{len(records)} original files, {total:,} observations, all checks passed.")


if __name__=="__main__":
    main()
