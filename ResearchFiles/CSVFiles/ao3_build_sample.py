#!/usr/bin/env python3
"""
ao3_build_sample.py
===================
Turns your existing sample CSV into a clean, representative hand-coding sample.

1. FILTER  drop rows that fail the eligibility rules (offline, instant).
2. RESIZE  fandom quota = target x fandom share. Trim random excess, then draw uniform random
           replacements from live AO3 (ao3_fix_sample.py's date-window method) for any shortfall.
3. REPAIR  run ao3_fix_sample.py's swap loop so ratings / warnings / categories / characters /
           relationships match the population, then enrich the new rows and re-check.

Population counts are read from AO3 with the same language, minimum-word, and crossover filters
used for draws. AI-tag exclusions and the category requirement are applied to sample rows and draws,
but AO3 sidebar totals cannot subtract those works, so the checker is an approximation for those
additional exclusions.

Needs in the same folder: ao3_fix_sample.py, sample_checker.py, ao3_enrich_sample.py
(and ao3statswithplaywright.py, found the same way ao3_fix_sample.py finds it).

  python3 ao3_build_sample.py --dry-run     # offline: what would be removed, what quotas look like
  python3 ao3_build_sample.py               # real run (backup made first); safe to re-run to resume
  python3 ao3_build_sample.py --target 385 --seed 7

Options this script does not know (--cookie-file, --scraper-path, --seed, --worst, ...) go to ao3_fix_sample.py.
"""

import argparse
import csv
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone

import ao3_fix_sample as fix

SEP = " | "
REMOVED_LOG = "sample_ineligible_removed.csv"
R = None  # this script's options

# ── AI tags ──────────────────────────────────────────────────
# Per tag: opt-out notice -> "ai_optout"; negated ("no AI", "not created using AI") -> clean;
# "AI-assisted / generated / written by ChatGPT" -> "ai_assisted". Matches are printed so you can eyeball them.
NEG = re.compile(r"\b(no|not|non|without|never|human)\b", re.I)
OPTOUT = re.compile(r"(consent|permission|train|scrap|feed|opt[\s-]?out|not\s+(be\s+)?used?|do\s*n.?t\s+use).*\b(ai|llms?|machine learning)\b"
                    r"|\b(ai|llms?)\b.*(consent|train|scrap)", re.I)
ASSISTED = re.compile(r"\b(ai|a\.i\.|llms?|chatgpt|gpt[\w-]*)[\s-]*(assisted|generated|written|co-?written|edited|translated|translation|art|images?|content|use[ds]?|usage|tools?)\b"
                      r"|\b(generated|written|made|created|edited|translated|assisted|helped)\s+(by|with|using|via)\s+(an?\s+)?(ai|chatgpt|gpt[\w-]*|llms?)\b"
                      r"|\bchatgpt\b", re.I)


def split(v):
    return [t.strip() for t in str(v or "").split(SEP) if t.strip()]


def num(v):
    try:
        return int(float(str(v).replace(",", "")))
    except ValueError:
        return None


def ai_status(tags):
    status, hits = "", []
    for t in tags:
        if OPTOUT.search(t):
            s = "ai_optout"
        elif NEG.search(t):
            continue
        elif ASSISTED.search(t):
            s = "ai_assisted"
        else:
            continue
        hits.append(f"{s}: {t}")
        if s == "ai_assisted" or not status:
            status = s
    return status, hits


# ── Eligibility (one rule set for CSV rows AND live search cards) ──
def reasons(r):
    out = []
    w, h = num(r.get("words")), num(r.get("hits"))
    if w is None or w < R.min_words:
        out.append("too_few_words")
    elif R.max_words and w > R.max_words:
        out.append("too_many_words")
    if h is None or h < R.min_hits:
        out.append("missing_or_low_hits")
    if str(r.get("language", "")).strip().lower() != "english":
        out.append("not_english")
    if not str(r.get("category", "")).strip():
        out.append("no_category")
    status, _ = ai_status(split(r.get("freeform_tags", "")))
    if status and not (status == "ai_optout" and R.keep_ai_optout):
        out.append(status)
    return out


def fandom_reason(chk, row):
    f = chk.detect_fandom(row)
    if f == "Unknown" or fix.base_tag(row.get("fandom", "")) != fix.base_tag(fix.FANDOM_AO3_TAG[f]):
        return "other_fandom"
    return ""


def filter_rows(chk, rows):
    kept, gone, ai = [], [], Counter()
    for r in rows:
        why = reasons(r)
        fr = fandom_reason(chk, r)
        if fr:
            why.insert(0, fr)
        ai.update(ai_status(split(r.get("freeform_tags", "")))[1])
        (gone if why else kept).append((r, why))
    return kept, gone, ai


def report(rows, kept, gone, ai):
    print(f"\nFILTER: kept {len(kept)} of {len(rows)}, removed {len(gone)}")
    for k, v in Counter(x for _, why in gone for x in why).most_common():
        print(f"  {k:<22}{v:>4}")
    other = Counter(r.get("fandom", "") or "(blank)" for r, why in gone if "other_fandom" in why)
    if other:
        print("  other_fandom texts: " + "; ".join(f"'{k}' x{v}" for k, v in other.most_common(8)))
    if ai:
        print("  AI tag matches (check for false positives):")
        for k, v in ai.most_common():
            print(f"    {v:>3}  {k}")


def log_removed(items):
    if not items:
        return
    new = not os.path.exists(REMOVED_LOG)
    with open(REMOVED_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        if new:
            w.writerow(["timestamp", "sample_id", "work_id", "title", "fandom", "reasons"])
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r, why in items:
            w.writerow([ts, r.get("sample_id", ""), r.get("work_id", ""), r.get("title", ""),
                        r.get("fandom", ""), ";".join(why)])


# ── Sizes ────────────────────────────────────────────────────
def cochran(p, e, z=1.96):
    return math.ceil(z * z * p * (1 - p) / (e * e))


def quotas(chk, target):
    tot = {f: chk.FANDOMS[f]["total"] for f in chk.FANDOMS}
    raw = {f: target * t / sum(tot.values()) for f, t in tot.items()}
    q = {f: int(v) for f, v in raw.items()}
    for f in sorted(raw, key=lambda f: raw[f] - q[f], reverse=True)[: target - sum(q.values())]:
        q[f] += 1
    return q


# ── Drawing replacements ─────────────────────────────────────
def make_accept(chk, fandom, in_sample):
    target = fix.base_tag(fix.FANDOM_AO3_TAG[fandom])
    seen = set()

    def accept(c):
        if c["work_id"] in in_sample or c["work_id"] in seen:
            return False, "duplicate"
        seen.add(c["work_id"])
        tags = c.get("_fandoms", [])
        if chk.detect_fandom(c) != fandom or not tags or any(fix.base_tag(x) != target for x in tags):
            return False, "other_fandom"
        why = reasons(c)
        return (False, why[0]) if why else (True, "")
    return accept


def phase_fill(chk, path, fieldnames, target, free_ids, max_id):
    fix.set_fandom_tags(chk, path)
    fetcher = fix.LiveFetcher(fix.CFG.scraper_path, fix.CFG.cookie_file)
    client = fix.Client(fetcher)
    store = fix.StratumStore(client, fix.STRATA_CACHE, fix.CFG.cache_days, fix.CFG.date_semantics)
    rng = random.Random(fix.CFG.seed) if fix.CFG.seed is not None else random.SystemRandom()
    try:
        fix.refresh_population(chk, store)  # filtered sidebar counts -> checker totals and flags
        quota = quotas(chk, target)
        print(f"\nFandom quotas for {target}: {quota}")

        rows = chk.read_csv(path)
        trim = []
        for f in quota:
            idx = [i for i, r in enumerate(rows) if chk.detect_fandom(r) == f]
            trim += rng.sample(idx, max(0, len(idx) - quota[f]))
        tset = set(trim)
        log_removed([(rows[i], ["fandom_over_quota"]) for i in trim])
        free_ids = free_ids + [rows[i].get("sample_id", "") for i in trim]
        rows = [r for i, r in enumerate(rows) if i not in tset]

        pool = sorted((x for x in free_ids if x), key=lambda s: (len(s), s))
        nxt = [max_id]

        def new_id():
            if pool:
                return pool.pop(0)
            nxt[0] += 1
            return str(nxt[0])

        sampler = fix.RandomSampler(store, client, rng, fix.CFG.sep)
        in_sample = {r.get("work_id", "") for r in rows}
        for f in quota:
            need = quota[f] - sum(chk.detect_fandom(r) == f for r in rows)
            if need <= 0:
                continue
            print(f"\n{f}: drawing {need} replacement(s)")
            accept = make_accept(chk, f, in_sample)
            for _ in range(need):
                cand = sampler.draw(fix.Spec(f), accept)
                if cand is None:
                    print(f"  Could not fill every {f} slot; re-run the script to continue.")
                    break
                row = {k: "" for k in fieldnames}
                row.update({k: v for k, v in cand.items() if k in fieldnames})
                row["sample_id"] = new_id()
                rows.append(row)
                in_sample.add(cand["work_id"])
                fix.save_rows(path, fieldnames, rows)
                print(f"  + #{row['sample_id']}: work {cand['work_id']}")
        rows.sort(key=lambda r: num(r.get("sample_id")) or 0)
        fix.save_rows(path, fieldnames, rows)
        print(f"\nRejected draws: {dict(sampler.rejections) or 'none'}. Sample now has {len(rows)} works.")
    finally:
        fetcher.close()


# ── Main ─────────────────────────────────────────────────────
def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="ao3_testing_sample.csv")
    ap.add_argument("--target", type=int, default=None, help="Sample size. Default: Cochran n from --p and --margin.")
    ap.add_argument("--p", type=float, default=0.5, help="Expected prevalence for Cochran (0.5 = most conservative).")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--max-words", type=int, default=0,
                    help="Maximum word count. 0 means no upper limit (default).")
    ap.add_argument("--min-hits", type=int, default=1, help="1 = drop only missing/zero-hit works. Apply a bigger cutoff in the engagement models instead.")
    ap.add_argument("--keep-ai-optout", action="store_true", help="Keep works whose author opted out of AI use.")
    ap.add_argument("--skip-repair", action="store_true", help="Stop after filter + resize.")
    ap.add_argument("--dry-run", action="store_true")
    R, rest = ap.parse_known_args()
    target = R.target or cochran(R.p, R.margin)
    path = os.path.abspath(R.csv)
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found.")

    fix.CFG = fix.parse_args(rest + ["--csv", path])
    chk = fix.load_checker(fix.CFG.checker)
    # Eligibility is enforced three ways: here, on AO3's own filters (population counts + draws), and in the fixer's swaps.
    fix.eligible = lambda c: not reasons(c)
    fix.BASE_URL = ("https://archiveofourown.org/works?work_search[language_id]=en"
                    f"&work_search[words_from]={R.min_words}&")
    if R.max_words:
        fix.BASE_URL += f"work_search[words_to]={R.max_words}&"
    fix.STRATA_CACHE = "ao3_eligible_strata_cache.json"  # keep unfiltered caches out of this run

    rows = chk.read_csv(path)
    fieldnames = list(rows[0].keys()) + [f for f in fix.ENRICH_FIELDS_ORDER if f not in rows[0]]
    kept, gone, ai = filter_rows(chk, rows)
    report(rows, kept, gone, ai)

    if R.dry_run:
        print(f"\nTarget {target} -> quotas (checker's built-in totals; the real run re-reads them from AO3): {quotas(chk, target)}")
        have = Counter(chk.detect_fandom(r) for r, _ in kept)
        print(f"Kept rows per fandom: {dict(have)}")
        print("--dry-run: nothing written.")
        return 0

    backup = path.replace(".csv", f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    shutil.copy2(path, backup)
    print(f"\nBackup: {backup}")
    log_removed(gone)
    fix.save_rows(path, fieldnames, [r for r, _ in kept])

    ids = [num(r.get("sample_id")) or 0 for r in rows]
    phase_fill(chk, path, fieldnames, target, [r.get("sample_id", "") for r, _ in gone], max(ids, default=0))

    code = 0
    if not R.skip_repair:
        # Run the fixer in this process so its candidate eligibility check keeps
        # using this script's full rules, including the AI tag and category rules.
        code = fix.main(rest + ["--csv", path, "--yes", "--no-refresh", "--no-enrich"])
    enrich = fix.HERE / "ao3_enrich_sample.py"  # idempotent: skips rows already enriched
    if enrich.exists():
        print("\nEnriching new rows from their work pages...")
        subprocess.run([sys.executable, str(enrich), "--csv", path, "--cookie-file", fix.CFG.cookie_file], check=False)
    return code


if __name__ == "__main__":
    sys.exit(main())