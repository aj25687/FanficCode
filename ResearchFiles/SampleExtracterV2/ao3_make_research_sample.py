#!/usr/bin/env python3
"""Build a fandom-stratified, category-oversampled AO3 hand-coding sample.

The input must be the FULL scraped population/frame for the three project
fandoms, not the existing 382-work hand-coding sample. The script samples
locally from that frame. It does not make AO3 requests.

Default design:
  * 400 works per fandom (1,200 total)
  * at least 100 each of M/M, F/F, and no-category per fandom, when available
  * remaining places allocated proportionally across all remaining strata
  * F/M and other/multiple categories retained as comparison groups
  * no upper word-count limit
  * English works with at least 100 words
  * Excludes crossovers when the source has an is_crossover field
  * Excludes non-text works when the source has an is_text_work field
  * AI tags are checked only if freeform_tags or equivalent tag fields exist
  * missing/zero hits do NOT exclude a work from content coding

Each row receives a design weight = eligible population in its fandom/category
stratum divided by the number sampled from that stratum. Use weights when
making population-level estimates. For within-sample group comparisons, report
both weighted and unweighted results where appropriate.

Example:
  python3 ao3_make_research_sample.py --population ao3_all_works.csv \
      --out ao3_handcoding_1200.csv --target-per-fandom 400 \
      --primary-min 100 --min-words 100 --seed 20261220

If your full scrape is split across files, repeat --population for each file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

TAG_SEP = " | "
FANDOMS = ("Harry Potter", "Arcane", "Avatar")
GROUPS = ("M/M", "F/F", "NO_CATEGORY", "F/M", "OTHER_OR_MULTIPLE")
PRIMARY = ("M/M", "F/F", "NO_CATEGORY")
AI_ASSISTED_RE = re.compile(
    r"\b(?:ai[\s-]*(?:assisted|generated|written|co-?written)|"
    r"generated\s+by\s+ai|written\s+with\s+ai|chatgpt|gpt[\w.-]*)\b",
    re.I,
)
AI_OPTOUT_RE = re.compile(
    r"\b(?:do\s+not\s+consent|don't\s+consent|does\s+not\s+consent|"
    r"no\s+ai\s+training|not\s+for\s+ai\s+training|"
    r"do\s+not\s+use\s+for\s+ai|not\s+to\s+be\s+used\s+for\s+ai|"
    r"opt[\s-]?out.*ai|ai.*opt[\s-]?out)\b",
    re.I,
)


def clean(v: object) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.casefold() in {"nan", "none", "null"} else s


def split_tags(v: object) -> list[str]:
    s = clean(v)
    if not s:
        return []
    if TAG_SEP in s:
        return [x.strip() for x in s.split(TAG_SEP) if x.strip()]
    # Some source exports use semicolons. Do not split commas because tags
    # themselves can contain commas.
    if " ; " in s:
        return [x.strip() for x in s.split(" ; ") if x.strip()]
    return [s]


def number(v: object) -> float | None:
    s = clean(v).replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def detect_fandom(v: object) -> str:
    s = clean(v).casefold()
    if "last airbender" in s:
        return "Avatar"
    if "arcane" in s:
        return "Arcane"
    if "harry potter" in s or "j. k. rowling" in s or "j.k. rowling" in s:
        return "Harry Potter"
    return ""


def category_group(v: object) -> str:
    tags = {x.casefold() for x in split_tags(v)}
    if not tags or tags <= {"no category", "none", "uncategorized", "n/a"}:
        return "NO_CATEGORY"
    if tags == {"m/m"}:
        return "M/M"
    if tags == {"f/f"}:
        return "F/F"
    if tags == {"f/m"}:
        return "F/M"
    return "OTHER_OR_MULTIPLE"


def ai_flags(row: dict[str, str]) -> tuple[bool, bool, bool]:
    # The supplied AO3 listing export may not contain freeform tags. Do not
    # pretend AI tagging was checked when those columns are absent.
    tag_columns = [c for c in ("freeform_tags", "tags", "additional_tags") if c in row]
    if not tag_columns:
        return False, False, False
    text = " | ".join(clean(row.get(c, "")) for c in tag_columns)
    optout = bool(AI_OPTOUT_RE.search(text))
    assisted = bool(AI_ASSISTED_RE.search(text))
    return assisted, optout, True


def is_true(v: object) -> bool:
    return clean(v).casefold() in {"1", "true", "yes", "y", "t"}


def is_false(v: object) -> bool:
    return clean(v).casefold() in {"0", "false", "no", "n", "f"}


def latest_observation_key(row: dict[str, str]) -> tuple[str, str]:
    # ISO timestamps sort lexically. Prefer run_timestamp, then sampling_date.
    return (clean(row.get("run_timestamp")), clean(row.get("sampling_date")))


def read_population(paths: list[Path]) -> tuple[list[dict[str, str]], list[str]]:
    all_rows: list[dict[str, str]] = []
    headers: list[str] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"No CSV header found in {path}")
            for h in reader.fieldnames:
                if h not in headers:
                    headers.append(h)
            all_rows.extend({clean(k): clean(v) for k, v in row.items() if k is not None}
                            for row in reader)
    return all_rows, headers


def largest_remainder(total: int, weights: dict[str, float], caps: dict[str, int] | None = None) -> dict[str, int]:
    """Allocate integer places proportionally, respecting optional capacities."""
    out = {k: 0 for k in weights}
    remaining = total
    active = {k for k, w in weights.items() if w > 0 and (caps is None or caps.get(k, 0) > 0)}
    while remaining > 0 and active:
        denom = sum(weights[k] for k in active)
        if denom <= 0:
            break
        raw = {k: remaining * weights[k] / denom for k in active}
        floors = {k: int(math.floor(raw[k])) for k in active}
        placed = 0
        for k in active:
            room = (caps[k] - out[k]) if caps is not None else remaining
            add = min(floors[k], room)
            out[k] += add
            placed += add
        remaining -= placed
        if remaining <= 0:
            break
        # Give remaining slots to the largest fractional remainders.
        order = sorted(active, key=lambda k: (raw[k] - floors[k], weights[k]), reverse=True)
        moved = 0
        for k in order:
            if remaining <= 0:
                break
            if caps is not None and out[k] >= caps[k]:
                continue
            out[k] += 1
            remaining -= 1
            moved += 1
        active = {k for k in active if caps is None or out[k] < caps[k]}
        if placed == 0 and moved == 0:
            break
    return out


def allocate_fandom(counts: dict[str, int], target: int, primary_min: int) -> dict[str, int]:
    if sum(counts.values()) < target:
        raise ValueError(f"Eligible frame has only {sum(counts.values())} works, below target {target}.")
    q = {g: 0 for g in GROUPS}
    # Reserve the requested minimum for the three focal groups, capped by
    # the number actually available in that stratum.
    for g in PRIMARY:
        q[g] = min(primary_min, counts.get(g, 0))
    left = target - sum(q.values())
    # Allocate all remaining places proportionally across remaining capacity.
    remaining_caps = {g: counts.get(g, 0) - q[g] for g in GROUPS}
    extra = largest_remainder(left, {g: float(remaining_caps[g]) for g in GROUPS}, remaining_caps)
    for g in GROUPS:
        q[g] += extra[g]
    if sum(q.values()) != target:
        raise ValueError(f"Could not allocate {target} places. Available counts: {counts}; quota: {q}")
    return q


def main() -> int:
    p = argparse.ArgumentParser(description="Create a weighted, fandom-stratified AO3 hand-coding sample.")
    p.add_argument("--population", action="append", required=True,
                   help="Full scraped population CSV. Repeat for multiple files.")
    p.add_argument("--out", default="ao3_handcoding_1200.csv")
    p.add_argument("--target-per-fandom", type=int, default=400)
    p.add_argument("--primary-min", type=int, default=100,
                   help="Minimum per fandom for M/M, F/F, and no-category, when available.")
    p.add_argument("--min-words", type=int, default=100)
    p.add_argument("--max-words", type=int, default=0,
                   help="0 means no upper limit.")
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--allow-nonenglish", action="store_true")
    p.add_argument("--include-ai-assisted", action="store_true")
    p.add_argument("--id-column", default="work_id")
    args = p.parse_args()

    paths = [Path(x).expanduser().resolve() for x in args.population]
    for path in paths:
        if not path.exists():
            p.error(f"Population CSV not found: {path}")
    rows, headers = read_population(paths)
    if not rows:
        p.error("Population CSVs contain no data rows.")
    if args.id_column not in headers:
        p.error(f"Missing ID column '{args.id_column}'. Available columns: {headers}")

    eligible: list[dict[str, str]] = []
    reasons = Counter()
    excluded_rows: list[dict[str, str]] = []
    # The listing CSV can contain the same work more than once if it was
    # encountered in multiple sampling runs. Keep the latest recorded
    # observation so each work contributes only once.
    latest_by_id: dict[str, dict[str, str]] = {}
    missing_id_rows: list[dict[str, str]] = []
    duplicate_ids = 0
    for row in rows:
        wid = clean(row.get(args.id_column))
        if not wid:
            missing_id_rows.append(row)
            continue
        if wid in latest_by_id:
            duplicate_ids += 1
            if latest_observation_key(row) > latest_observation_key(latest_by_id[wid]):
                latest_by_id[wid] = row
        else:
            latest_by_id[wid] = row
    unique_rows = list(latest_by_id.values()) + missing_id_rows

    for row in unique_rows:
        wid = clean(row.get(args.id_column))
        if not wid:
            reasons["missing_work_id"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "missing_work_id"})
            continue
        fandom = detect_fandom(row.get("fandom", ""))
        if not fandom:
            reasons["out_of_scope_fandom"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "out_of_scope_fandom"})
            continue
        if "is_crossover" in row and is_true(row.get("is_crossover")):
            reasons["crossover"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "crossover"})
            continue
        if "is_text_work" in row and is_false(row.get("is_text_work")):
            reasons["non_text_work"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "non_text_work"})
            continue
        words = number(row.get("words"))
        if words is None or words < args.min_words:
            reasons["missing_or_short_word_count"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "missing_or_short_word_count"})
            continue
        if args.max_words and words > args.max_words:
            reasons["above_max_word_count"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "above_max_word_count"})
            continue
        if not args.allow_nonenglish and clean(row.get("language")).casefold() != "english":
            reasons["nonenglish_or_missing_language"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "nonenglish_or_missing_language"})
            continue
        assisted, optout, ai_tags_available = ai_flags(row)
        if assisted and not args.include_ai_assisted:
            reasons["ai_assisted_tag"] += 1
            excluded_rows.append({**row, "sampling_exclusion_reason": "ai_assisted_tag"})
            continue
        row = dict(row)
        row["project_fandom"] = fandom
        row["category_group"] = category_group(row.get("category", ""))
        row["ai_optout_tag"] = "yes" if optout else ("no" if ai_tags_available else "not_checked")
        row["ai_assisted_tag"] = "yes" if assisted else ("no" if ai_tags_available else "not_checked")
        row["llm_eligible"] = "no" if optout else ("yes" if ai_tags_available else "unknown")
        # Hits are intentionally not an eligibility filter. Zero-hit and
        # missing-hit works can still be content-coded; engagement analyses
        # must handle their denominators separately.
        hits = number(row.get("hits"))
        row["engagement_data_status"] = "missing_hits" if hits is None else ("zero_hits" if hits == 0 else "has_hits")
        eligible.append(row)

    by_fandom_group: dict[str, dict[str, list[dict[str, str]]]] = {
        f: {g: [] for g in GROUPS} for f in FANDOMS
    }
    for row in eligible:
        by_fandom_group[row["project_fandom"]][row["category_group"]].append(row)

    rng = random.Random(args.seed)
    selected: list[dict[str, str]] = []
    quota_rows = []
    for fandom in FANDOMS:
        counts = {g: len(by_fandom_group[fandom][g]) for g in GROUPS}
        if sum(counts.values()) < args.target_per_fandom:
            p.error(f"{fandom} has only {sum(counts.values())} eligible works, below target {args.target_per_fandom}. Counts: {counts}")
        quotas = allocate_fandom(counts, args.target_per_fandom, args.primary_min)
        for group in GROUPS:
            pool = by_fandom_group[fandom][group]
            n = quotas[group]
            if n:
                picks = rng.sample(pool, n)
                population_n = len(pool)
                weight = population_n / n
                for row in picks:
                    outrow = dict(row)
                    outrow["sampling_fandom"] = fandom
                    outrow["sampling_group"] = group
                    outrow["stratum_population_N"] = str(population_n)
                    outrow["stratum_sample_n"] = str(n)
                    outrow["sampling_weight"] = f"{weight:.10f}"
                    selected.append(outrow)
            quota_rows.append({
                "fandom": fandom, "category_group": group,
                "eligible_population_N": counts[group], "sample_quota_n": n,
                "sampling_fraction": (n / counts[group]) if counts[group] else 0,
                "sampling_weight": (counts[group] / n) if n else "",
            })

    rng.shuffle(selected)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_headers = list(headers)
    for col in ("project_fandom", "category_group", "ai_optout_tag", "ai_assisted_tag", "llm_eligible",
                "engagement_data_status", "sampling_fandom", "sampling_group",
                "stratum_population_N", "stratum_sample_n", "sampling_weight"):
        if col not in output_headers:
            output_headers.append(col)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output_headers, extrasaction="ignore", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(selected)
    tmp.replace(out_path)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_files": [str(x) for x in paths],
        "eligible_frame_n": len(eligible),
        "raw_input_rows": len(rows),
        "duplicate_work_ids_skipped": duplicate_ids,
        "filters": {
            "language": "English" if not args.allow_nonenglish else "all languages",
            "minimum_words": args.min_words,
            "maximum_words": args.max_words if args.max_words else None,
            "ai_assisted_exclusion_requested": not args.include_ai_assisted,
            "ai_tag_screening": ("checked using available tag columns" if any(c in headers for c in ("freeform_tags", "tags", "additional_tags")) else "not possible: no freeform tag column in the input files; AI status is unknown"),
            "ai_optout": "retained for human coding and marked LLM-ineligible only when tag columns are present",
            "hits": "not used as an eligibility filter; missing and zero-hit works remain in the content sample",
            "crossover": "rows marked true in is_crossover are excluded when that column is present",
            "text_work": "rows marked false in is_text_work are excluded when that column is present",
            "duplicate_ids": "one row per work_id; latest run_timestamp/sampling_date retained",
        },
        "design": {
            "target_per_fandom": args.target_per_fandom,
            "total_target": args.target_per_fandom * len(FANDOMS),
            "minimum_per_primary_group": args.primary_min,
            "primary_groups": list(PRIMARY),
            "all_groups": list(GROUPS),
            "seed": args.seed,
            "allocation": "minimum quota for M/M, F/F, and no-category, then proportional allocation of remaining places across available fandom/category strata",
            "weights": "eligible population stratum size divided by selected stratum size",
        },
        "exclusions": dict(reasons),
        "strata": quota_rows,
    }
    report_path = out_path.with_name(out_path.stem + "_design_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    quota_path = out_path.with_name(out_path.stem + "_strata.csv")
    with quota_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(quota_rows[0].keys()))
        w.writeheader()
        w.writerows(quota_rows)
    excluded_path = out_path.with_name(out_path.stem + "_excluded.csv")
    if excluded_rows:
        excluded_headers = list(headers)
        if "sampling_exclusion_reason" not in excluded_headers:
            excluded_headers.append("sampling_exclusion_reason")
        with excluded_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=excluded_headers, extrasaction="ignore", quoting=csv.QUOTE_ALL)
            w.writeheader()
            w.writerows(excluded_rows)

    print(f"Input rows: {len(rows):,}")
    print(f"Eligible frame: {len(eligible):,}")
    print(f"Duplicate work IDs skipped: {duplicate_ids:,}")
    print("Excluded: " + (", ".join(f"{k}={v}" for k, v in reasons.most_common()) or "none"))
    print(f"\nSample: {len(selected):,} works ({args.target_per_fandom} per fandom)")
    print("Fandom/category allocation:")
    for r in quota_rows:
        print(f"  {r['fandom']:<14} {r['category_group']:<18} N={r['eligible_population_N']:>7}  n={r['sample_quota_n']:>4}  weight={r['sampling_weight']}")
    print(f"\nWrote: {out_path}")
    print(f"Wrote: {report_path}")
    print(f"Wrote: {quota_path}")
    if excluded_rows:
        print(f"Wrote: {excluded_path}")
    print("\nIMPORTANT: These quotas are a deliberate oversample, not a Cochran 5% margin-of-error sample.")
    print("Use sampling_weight for population-level estimates. The design supports comparisons among the sampled strata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())