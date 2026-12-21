# FanficCode

A Python and Zsh toolkit for collecting Archive of Our Own (AO3) metadata, sampling and cleaning datasets, running statistical/engagement analyses, and generating plots—alongside archival scraping iterations and a secondary library-data study. All personal files for this research project are in ResearchFiles. ALL files usuable for the general public are in UsableScripts. DO NOT touch anything in ResearchFiles. 

## Repository Layout

```text
FanficCode/
├── README.md
├── UsableScripts/
│   ├── SETUP.zsh
│   ├── Collect Data/
│   │   └── AO3_SCRAPER.py
│   └── GraphAndOrganizeData/
│       ├── ao3_enrich_sample.py
│       ├── ao3_fix_sample.py
│       ├── ao3_stratified_sampler.py
│       ├── ao3_supply.py
│       └── sample_checker.py
└── ResearchFiles/
    ├── CSVFiles/
    │   ├── setup.zsh
    │   ├── analyser_grapher.py (under GRAPHS/)
    │   ├── ao3_results.csv
    │   ├── ao3_results_hp.csv
    │   ├── ao3_results_arcane.csv
    │   ├── ao3_results_atla.csv
    │   ├── ao3_testing_sample.csv
    │   ├── ao3_random_strata_cache.json
    │   ├── checker_summary.txt
    │   ├── summary.txt
    │   └── GRAPHS/
    │       ├── analyser_grapher.py
    │       ├── figures_raw/
    │       └── FigureOldComparison/
    │           ├── figures_raw/
    │           └── figures_normalized/
    ├── LibraryData/
    │   ├── CSVFromSeattle.csv
    │   └── seattle_analysis.py
    ├── ao3 research fics/
    └── Old Data Archive/
        ├── LostAndFound/
        ├── OldCode/
        ├── V4/
        └── Take2/

```

## Environment Setup

Use `UsableScripts/SETUP.zsh` to create and populate a local `.venv` with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `statsmodels`, `beautifulsoup4`, and `playwright` (plus Chromium).

```zsh
# Build .venv and keep it active in the current shell:
source UsableScripts/SETUP.zsh

# Or run standalone, then activate manually:
./UsableScripts/SETUP.zsh
source .venv/bin/activate

```

*(Note: `ResearchFiles/CSVFiles/setup.zsh` is an earlier environment script kept with the CSV workspace; prefer `UsableScripts/SETUP.zsh` for new setups.)*

## Active Scripts (`UsableScripts/`)

### Collection

* **`Collect Data/AO3_SCRAPER.py`** — Browser-backed AO3 scraper using Playwright and BeautifulSoup.

### Sampling, Cleaning & Auditing

* **`GraphAndOrganizeData/ao3_supply.py`** — Supply count utilities for AO3 categories/tags.
* **`GraphAndOrganizeData/ao3_stratified_sampler.py`** — Stratified sampling across AO3 datasets.
* **`GraphAndOrganizeData/ao3_enrich_sample.py`** — Enriches sampled records with additional metadata.
* **`GraphAndOrganizeData/ao3_fix_sample.py`** — Repairs/normalizes malformed rows or fields in sampled CSVs.
* **`GraphAndOrganizeData/sample_checker.py`** — Audits sample integrity and writes diagnostic summaries.

## Analysis & Outputs (`ResearchFiles/`)

* **`CSVFiles/GRAPHS/analyser_grapher.py`** — Statistical analysis (non-parametric tests, correlations, regression modeling) and figure generation.
```zsh
python ResearchFiles/CSVFiles/GRAPHS/analyser_grapher.py ResearchFiles/CSVFiles/ao3_results.csv

```


* **`CSVFiles/ao3_results*.csv`** — Main and fandom-specific datasets (`ao3_results.csv`, `ao3_results_hp.csv`, `ao3_results_arcane.csv`, `ao3_results_atla.csv`) plus `ao3_testing_sample.csv`.
* **`CSVFiles/GRAPHS/`** — Current raw figures (`figures_raw/`) and historical comparisons (`FigureOldComparison/figures_raw/`, `FigureOldComparison/figures_normalized/`).
* **`LibraryData/`** — Separate Seattle library dataset (`CSVFromSeattle.csv`) and analysis script (`seattle_analysis.py`).
* **`ao3 research fics/`** — Saved local AO3 HTML files used for reference/parsing tests.
* **`V4/` & `Old Data Archive/`** — Earlier scraper iterations (`ao3statswithplaywright.py`, `Take2/`, `OldCode/`, `LostAndFound/`), caches, logs, and recovery scripts.

## Responsible Scraping Notes

* Respect AO3's Terms of Service and CloudFlare's rate limits, otherwise it's possible the scripts stop working. If you start hitting errors, be pacient and wait for at least 24 hours before running anything again. Keep request pacing conservative and reuse cached JSON/CSV artifacts when iterating on analysis.
* Large CSVs, caches, logs, and local HTML dumps can bloat Git history. When using this, make a copy of UsableScripts and keep your data on your own repo or local computer. Opionally, you can add the data dump files in the .gitignore
