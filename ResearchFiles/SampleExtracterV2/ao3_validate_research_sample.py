#!/usr/bin/env python3
#46263551

"""Validate an AO3 research sample against its full scraped sampling frame.

Example:
  python3 ao3_validate_research_sample.py \
      --population ao3_all_works.csv --sample ao3_handcoding_1200.csv

Repeat --population when the frame is split across multiple CSV files. The
matching *_design_report.json file is read automatically unless --report is
provided. This checks unique IDs, frame membership, sampled quotas, and the
stored stratum weights. It does not verify crossover exclusion if the source
only stores the first fandom tag, nor does it validate hand coding.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from ao3_make_research_sample import clean, detect_fandom


def read(paths):
    rows = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            rows.extend({clean(k): clean(v) for k, v in r.items() if k is not None}
                        for r in csv.DictReader(f))
    return rows


def main():
    p = argparse.ArgumentParser(description="Check a sample against the source population frame.")
    p.add_argument("--population", action="append", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--report", default=None)
    p.add_argument("--id-column", default="work_id")
    args = p.parse_args()
    pop_paths = [Path(x).expanduser().resolve() for x in args.population]
    sample_path = Path(args.sample).expanduser().resolve()
    if not sample_path.exists() or any(not x.exists() for x in pop_paths):
        p.error("One or more input files do not exist.")
    report_path = Path(args.report).expanduser().resolve() if args.report else sample_path.with_name(sample_path.stem + "_design_report.json")
    if not report_path.exists():
        p.error(f"Design report not found: {report_path}")

    pop = read(pop_paths)
    sample = read([sample_path])
    report = json.loads(report_path.read_text(encoding="utf-8"))

    frame_ids = {clean(r.get(args.id_column)) for r in pop if clean(r.get(args.id_column))}
    sample_ids = [clean(r.get(args.id_column)) for r in sample]
    duplicates = [x for x, n in Counter(sample_ids).items() if x and n > 1]
    missing_ids = sum(not x for x in sample_ids)
    outside = [x for x in sample_ids if x and x not in frame_ids]

    quotas = {(r["fandom"], r["category_group"]): r for r in report.get("strata", [])}
    sample_counts = Counter((clean(r.get("sampling_fandom")), clean(r.get("sampling_group"))) for r in sample)
    weight_errors = []
    for row in sample:
        key = (clean(row.get("sampling_fandom")), clean(row.get("sampling_group")))
        expected = quotas.get(key)
        if not expected:
            weight_errors.append((row.get(args.id_column), "missing stratum in design report"))
            continue
        n = int(expected["sample_quota_n"])
        N = int(expected["eligible_population_N"])
        expected_weight = N / n if n else math.nan
        try:
            actual_weight = float(row.get("sampling_weight", ""))
        except (TypeError, ValueError):
            actual_weight = math.nan
        if not math.isfinite(actual_weight) or not math.isclose(actual_weight, expected_weight, rel_tol=1e-8, abs_tol=1e-8):
            weight_errors.append((row.get(args.id_column), f"weight {actual_weight} != {expected_weight}"))

    quota_errors = []
    for key, item in quotas.items():
        actual = sample_counts[key]
        expected_n = int(item["sample_quota_n"])
        if actual != expected_n:
            quota_errors.append((key, actual, expected_n))

    missing_metrics = Counter()
    zero_hits = 0
    for r in sample:
        for col in ("hits", "kudos", "bookmarks", "comments"):
            if not clean(r.get(col)):
                missing_metrics[col] += 1
        h = clean(r.get("hits"))
        try:
            if float(h.replace(",", "")) == 0:
                zero_hits += 1
        except (ValueError, AttributeError):
            pass

    print(f"Population frame rows: {len(pop):,}")
    print(f"Sample rows: {len(sample):,}")
    print(f"Unique sample IDs: {len(set(x for x in sample_ids if x)):,}")
    print(f"Duplicate sample IDs: {len(duplicates)}")
    print(f"Missing sample IDs: {missing_ids}")
    print(f"Sample IDs absent from frame: {len(outside)}")
    print("\nFandom/category allocation (eligible N and planned n from design report):")
    for key, item in quotas.items():
        actual = sample_counts[key]
        print(f"  {key[0]:<14} {key[1]:<18} N={int(item['eligible_population_N']):>7}  planned n={int(item['sample_quota_n']):>4}  actual n={actual:>4}")
    print(f"\nRows with incorrect/missing sampling weights: {len(weight_errors)}")
    print(f"Rows with missing hits: {missing_metrics['hits']}")
    print(f"Rows with zero hits: {zero_hits}")
    print("Missing engagement fields: " + ", ".join(f"{k}={missing_metrics[k]}" for k in ("hits", "kudos", "bookmarks", "comments")))

    problems = []
    if duplicates: problems.append("duplicate sample work IDs")
    if missing_ids: problems.append("missing sample work IDs")
    if outside: problems.append("sample contains IDs absent from the supplied population frame")
    if quota_errors: problems.append("sample counts do not match planned stratum quotas")
    if weight_errors: problems.append("one or more sampling weights are incorrect")
    if len(sample) != len(set(x for x in sample_ids if x)): problems.append("sample row count differs from unique ID count")
    if problems:
        print("\nVALIDATION: CHECK REQUIRED")
        for problem in problems:
            print(f"  * {problem}")
        return 1
    print("\nVALIDATION: structural checks passed.")
    print("This confirms the sample matches its recorded design and supplied frame, not all AO3 works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())