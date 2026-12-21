AO3 HAND-CODING SAMPLE WORKFLOW


Your three full listing CSVs can be used directly. Put these files and the two
Python scripts in the same folder:
  ao3_results_hp.csv
  ao3_results_atla.csv
  ao3_results_arcane.csv
  ao3_make_research_sample.py
  ao3_validate_research_sample.py

FIRST: inspect the input files without changing them:
  python3 -c "import csv; files=['ao3_results_hp.csv','ao3_results_atla.csv','ao3_results_arcane.csv'];\nfor p in files:\n f=open(p,encoding='utf-8-sig',newline=''); r=csv.DictReader(f); rows=list(r); print(p, 'rows=',len(rows), 'headers=',r.fieldnames, 'unique IDs=',len({x.get('work_id','') for x in rows}))"

THEN: create a 1,200-work sample, 400 per fandom:
  python3 ao3_make_research_sample.py \
    --population ao3_results_hp.csv \
    --population ao3_results_atla.csv \
    --population ao3_results_arcane.csv \
    --out ao3_handcoding_1200.csv \
    --target-per-fandom 400 \
    --primary-min 100 \
    --min-words 100 \
    --max-words 0 \
    --seed 20261220

THEN: validate it:
  python3 ao3_validate_research_sample.py \
    --population ao3_results_hp.csv \
    --population ao3_results_atla.csv \
    --population ao3_results_arcane.csv \
    --sample ao3_handcoding_1200.csv

OUTPUTS:
  ao3_handcoding_1200.csv             selected works
  ao3_handcoding_1200_design_report.json  population counts, quotas, filters, weights
  ao3_handcoding_1200_strata.csv      fandom x category allocation
  ao3_handcoding_1200_excluded.csv    rows excluded by eligibility filters

IMPORTANT METHODOLOGY NOTES

* This is a deliberate oversample for comparisons, not a Cochran 5% margin
  of error sample. The minimums are 100 M/M, 100 F/F, and 100 no-category
  works per fandom when those populations have enough eligible works.
* F/M, Gen, Multi, Other, and mixed category combinations are retained in the
  OTHER_OR_MULTIPLE group. Inspect that group before deciding whether to
  analyze it separately.
* Blank category is classified as NO_CATEGORY.
* is_crossover=true is excluded when the column exists.
* is_text_work=false is excluded when the column exists.
* English works with at least 100 words are eligible. There is no maximum
  word count. Zero-hit and missing-hit works remain eligible for content
  coding, but their engagement outcomes need separate handling.
* Duplicate work IDs are reduced to one row, retaining the latest
  run_timestamp and then sampling_date.
* The listing CSV headers you supplied do not include freeform tags. AI
  assisted and AI opt-out tags therefore cannot be screened from these files.
  The script marks AI status unknown if tag columns are absent. Check AI tags
  during work-page enrichment or manual screening before any LLM analysis.
* Sampling weights are eligible population count / selected count within each
  fandom x category group. Use these for population-level estimates. Report
  unweighted group comparisons too, and be explicit about the oversampling.
* Do not use this as proof of a 95% confidence interval or statistical power.
  Power depends on outcome variance, effect size, and the analysis model.