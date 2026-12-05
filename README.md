# Markov Chains on the US Job Market

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcmordan/markov-stochastic-processes/blob/main/demo.ipynb)

**UASD · Master's in Data Science and AI · EST-8515 — Final Project 1: Random Variables and Markov Processes**
Group **Neural Minds** (#5)

> **For the teacher (3 steps):** 1) click **Open in Colab** above · 2) choose **Runtime → Run all** ·
> 3) wait about one minute. The first cell downloads this project; every section is tagged `[Topic N]` (1–20).

Every month, each adult in the United States is in one of three states:

| State | Meaning |
|---|---|
| **E** | Employed: has a job |
| **U** | Unemployed: has no job, but is looking for one |
| **N** | Not in the labor force: has no job and is not looking (students, retired people, …) |

Some people move from one state to another every month. This project models these moves as a
**Markov chain**. We use real US government data (BLS, through FRED), estimate the 3 × 3 transition
matrix **P**, forecast the share of people in each state, find the long-run (stationary)
distribution, and check the theory with Monte Carlo simulations. Along the way, the project covers the
**20 course topics**: random variables, linear algebra and Markov chains.

**The story in three numbers** (long-run unemployment rate from the model vs. the real average):

| | Model | Reality |
|---|---|---|
| **Learn** — rules of 1990–2019 | 5.79% | 5.84% (average UNRATE) |
| **Break** — April 2020, forecast with the 1990–2019 rules | 5.3% | 14.8% |
| **Recover** — rules of 2022–2026 | 3.91% | 3.94% (average UNRATE) |

---

## Quick start

### Option 1: Google Colab (no install)

Click the **Open in Colab** badge and choose **Runtime → Run all**. The first cell clones this repo and
adds `src/` to the Python path. All cells run in about 15 seconds; the widgets (sliders, dropdowns)
let you change periods, months, sample sizes and seeds live.

### Option 2: Local

Requires Python 3.12 (the same version as Google Colab).

```bash
git clone https://github.com/jcmordan/markov-stochastic-processes.git
cd markov-stochastic-processes
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the tests
.venv/bin/python -m pytest -q

# Run the notebook end to end (refreshes outputs/)
.venv/bin/jupyter execute --inplace demo.ipynb
```

### Small example

```python
import sys; sys.path.insert(0, "src")

from markov_labor import data, markov

df = data.load_snapshot()                      # offline FRED snapshot, 1990-2026
model = markov.fit_period(df, data.PERIODS["normal"])

print(model.P)                                 # 3 x 3 transition matrix (rows add up to 1)
print(model.stationary)                        # long-run shares of E, U, N
print(markov.unemployment_rate(model.stationary))
print(markov.regularity(model.P))              # (True, k): P^k has all entries > 0
```

---

## The data

All numbers come from **`data/fred_snapshot.csv`**, a saved copy of 14 public series downloaded from
FRED on 2026-11-29 (monthly, 1990-01 to 2026-10). Because the file is saved in the repo, the demo works
without internet and always gives the same numbers.

```
US households → Current Population Survey (CPS) → Bureau of Labor Statistics (BLS) → FRED → data/fred_snapshot.csv
```

- **Flows (9 series):** thousands of people who were in state *i* last month and are in state *j* this
  month (for example `LNS17400000` = E → U). These fill the 3 × 3 table of moves.
- **Stocks (3 series):** the number of people in E, U and N each month (`CE16OV`, `UNEMPLOY`,
  `LNS15000000`). We use them to start forecasts and to compare forecasts with reality.
- **Check series:** `UNRATE` (unemployment rate) and `UEMPMEAN` (average weeks unemployed).
- **Empty months are skipped, never filled with guesses.** October 2025 is empty because the US
  federal government shutdown stopped the survey that month.

To get the newest months, call `data.refresh_snapshot()` (needs internet, no API key). If the
download fails, the old file stays unchanged.

Full details, including why flows do not match stocks exactly: **[docs/data.md](docs/data.md)**.

### Periods compared

| Key | Label | Months |
|---|---|---|
| `normal` | Normal years | 1990-02 to 2019-12 |
| `covid` | COVID shock | 2020-01 to 2021-12 |
| `recovery` | Recovery | 2022-01 to latest |

COVID changed the rules of the labor market. This breaks the assumption that **P** stays the same
every month (time-homogeneity), and we discuss it in the paper.

---

## The model in four steps

1. **Estimate P** (maximum likelihood): add up the flow counts over a period and divide each row by
   its total.
   `P[i, j] = (people who moved from i to j) / (all people who started in i)`
2. **Move the distribution forward:** π⁽ᵗ⁾ = π⁽⁰⁾ Pᵗ, starting from the real shares of E, U and N.
3. **Check regularity:** find the smallest *k* where every entry of Pᵏ is > 0 (Wielandt's bound
   (n−1)² + 1 is enough for n states).
4. **Find the stationary distribution π** (π P = π) in two independent ways, as a left eigenvector
   and as a linear system, and measure how fast any start converges to π using |λ₂| and the mixing
   time.

A **sensitivity analysis** changes one transition (for example E → U by +10%) and shows how the
long-run unemployment rate moves.

---

## Repository layout

```
markov-stochastic-processes/
├── demo.ipynb                 # the live Colab demo (cover page, [Topic N] sections, widgets)
├── data/
│   └── fred_snapshot.csv      # offline copy of the 14 FRED series
├── docs/
│   ├── assignment.md          # the assignment, translated to English
│   ├── data.md                # where the data comes from and its limits
│   ├── glossary.md            # simple definitions of every term, tagged by topic
│   └── agents/stack.md        # stack, commands and coding conventions
├── src/markov_labor/
│   ├── __init__.py            # STATES, SEED, PROB_TOL
│   ├── data.py                # load / validate / refresh the snapshot, flows, stocks, periods
│   ├── linalg.py              # Topics 14–17: validators, manual matrix multiplication, powers, eigen
│   ├── markov.py              # Topics 18–20: P, π(t), forecasts, regularity, stationarity, sensitivity
│   ├── random_vars.py         # Topics 1–10: PMF, E, Var, joint, independence, g(X), Geometric, Exponential, CDF
│   ├── simulation.py          # Topics 11–13: PCG64 + seed, inverse transform, LLN, CLT, Monte Carlo error
│   ├── plots.py               # every chart, one colorblind-safe style
│   └── exports.py             # saves figures (PDF + PNG), tables (CSV + LaTeX) and results.json
├── outputs/                   # generated by the notebook: figures/, tables/, results.json
├── report/paper/              # LaTeX source of the IEEE paper (numbers come from generated/numbers.tex)
├── deliverables/              # the built paper (PDF) and slides (PPTX)
├── scripts/build_notebook.py  # rebuilds demo.ipynb from its cell texts
├── scripts/build_report.py    # builds the paper and the slides from outputs/
├── tests/                     # pytest suite (153 tests)
└── requirements.txt
```

### Modules

| Module | What it does | Main functions |
|---|---|---|
| `data` | Loads and validates the snapshot, downloads fresh data from FRED, sums flows by period, computes stock shares and the flow–stock gap | `load_snapshot`, `refresh_snapshot`, `period_flow_counts`, `stock_distribution`, `flow_stock_gap` |
| `linalg` | Probability-vector and stochastic-matrix validators, row-normalization, matrix multiplication **written by hand with loops** (checked against NumPy's `@`), matrix powers, sorted eigenvalues, left eigenvector | `validate_stochastic_matrix`, `row_normalize`, `matmul_manual`, `matrix_power_manual`, `eigenvalues_sorted` |
| `markov` | Fits P per period and per month, distribution paths, forecast vs. real unemployment rate, regularity, stationary distribution (two methods), TV distance, mixing time, sensitivity table | `fit_period`, `distribution_path`, `forecast_vs_actual`, `regularity`, `stationary_by_eigenvector`, `stationary_by_linear_system`, `mixing_time`, `sensitivity_table` |
| `random_vars` | PMF table, expectation, variance, fair premium, joint table and marginals, χ² test with Cramér's V, Cov = 0 but dependent example, capped benefit (Jensen), Geometric and Exponential durations, step and empirical CDFs | `pmf_table`, `expectation`, `variance`, `fair_premium`, `joint_from_counts`, `chi_square_independence`, `expected_capped_benefit`, `geometric_pmf`, `exponential_rate`, `step_cdf` |
| `simulation` | Seeded PCG64 generator, inverse transform sampling, simulated paths, LLN running share, streak check, CLT sample means, unemployment durations, Monte Carlo RMSE | `make_rng`, `inverse_transform`, `simulate_paths`, `running_share`, `stay_probability_after_streak`, `clt_sample_means`, `monte_carlo_error` |
| `plots` / `exports` | One chart function per topic; save charts as vector PDF + 300-dpi PNG, tables as CSV + LaTeX, numbers to `results.json` | `plot_*`, `save_figure`, `save_table`, `update_results` |

---

## Coverage of the 20 topics

| Block | Topics | Where |
|---|---|---|
| I. Random variable fundamentals | 1–4: RVs, finite PMF, expectation (incl. fair unemployment-insurance premium c* = P(E→U)·B), variance | `random_vars` ✅ |
| II. Multivariate, transformations, types | 5–10: joint distribution, independence (χ² test), Y = g(X) with income per state and Jensen's inequality, Geometric vs. Exponential unemployment duration, CDF | `random_vars` ✅ |
| III. Asymptotics and randomness | 11–13: CLT, LLN (no "compensation" of streaks), PRNG (PCG64), seed, inverse transform sampling | `simulation` ✅ |
| IV. Linear algebra | 14–17: vectors, square matrices, manual matrix multiplication, probability vectors and stochastic matrices | `linalg` ✅ |
| V. Markov chains | 18–20: transition matrix, state distribution, regularity and stationary distribution | `markov` ✅ |

Every topic is tagged as `[Topic N]` in **`demo.ipynb`** (with a clickable table of contents) and in
**[docs/glossary.md](docs/glossary.md)**.

---

## Engineering conventions

- **Reproducible:** one fixed seed (`SEED = 8515`) and `numpy.random.default_rng` everywhere.
- **Pure functions:** inputs are never changed; functions return new arrays and tables.
- **Float checks use a tolerance** (`PROB_TOL = 1e-9`), never `==`.
- **Clear errors:** validators raise `ValueError` with a message that says what is wrong (for example,
  "row 1 must add up to 1 (sum = 0.98…)").
- **Tested:** pytest covers stochastic properties (rows add up to 1, π P = π, both stationary methods
  agree, manual multiplication = NumPy) and the data pipeline (FRED download is replaced by a fake
  function in tests, so no internet is needed).
- **Simple English** in code, docs and notebook.

---

## Project status

| Part | Status |
|---|---|
| Data snapshot + `data` module | ✅ Done |
| `linalg` module (Topics 14–17) | ✅ Done |
| `markov` module (Topics 18–20) | ✅ Done |
| `random_vars` (Topics 1–10), `simulation` (Topics 11–13), `plots`, `exports` | ✅ Done |
| `demo.ipynb` (Colab, ipywidgets + matplotlib, cover page) | ✅ Done |
| Report builder: IEEE paper (LaTeX → PDF) and slides (python-pptx), built from `outputs/` | ✅ Done |

Charts are saved to `outputs/figures/` (PDF + PNG), tables to `outputs/tables/` (CSV + LaTeX) and key
numbers to `outputs/results.json`, so the paper and slides are built from the program's own results.

---

## Paper and slides

The two deliverables are in **`deliverables/`**, in English (main version) and in Spanish (`_ES`):

| File | What it is |
|---|---|
| `NeuralMinds_EST8515_Paper.pdf` | IEEE-format paper (cover page + 9 pages, 7 books + 7 articles) |
| `NeuralMinds_EST8515_Slides.pptx` | 21 slides (16:9) with **speaker notes** for every slide |
| `NeuralMinds_EST8515_Paper_ES.pdf` | The same paper in Spanish (cover page + 10 pages) |
| `NeuralMinds_EST8515_Slides_ES.pptx` | The same 21 slides in Spanish, with Spanish speaker notes |

The Spanish versions use the same figures as the English ones, so the chart labels stay in English.

All four are **generated by the program**, never edited by hand:

```bash
.venv/bin/python scripts/build_report.py                  # rerun the notebook, then build everything
.venv/bin/python scripts/build_report.py --skip-analysis  # reuse the current outputs/
.venv/bin/python scripts/build_report.py --only slides    # or: --only paper
.venv/bin/python scripts/build_report.py --lang es        # only one language (en or es)
```

- The paper text lives in `report/paper/` (LaTeX). Every number in it is a macro such as `\RNormalRate`,
  generated from `outputs/results.json` into `report/paper/generated/numbers.tex`; figures are the vector
  PDFs in `outputs/figures/`. Building the PDF needs a LaTeX install with `latexmk` (MacTeX or TeX Live).
- The slides are drawn by `src/markov_labor/report/slides.py` with the 300-dpi PNG charts and the same numbers.
  They follow the Neural Minds team style (UASD banner, navy title bar, cards and footer): the shared
  geometry is in `slides_layout.py` and the cover in `slides_cover.py`. Slide text lives in
  `slides_text_en.py` and `slides_text_es.py`, so both decks always have the same layout.
- Spanish: `report/paper/main_es.tex` + `report/paper/sections_es/` and `slides_text_es.py`.
  They mirror the English files one to one; tests check that both papers use the same labels, figures and
  numbers, and that both decks have the same text keys, figures and topics on each slide. When you change
  the English text, change the Spanish text too.
- To change wording, edit the `.tex` files or `slides_text_en.py` / `slides_text_es.py` and rebuild. If the data is
  refreshed, rebuilding updates every number, chart and table in all four files.

**Due date:** Sunday, December 6, 2026.

---

## Team: Neural Minds (#5)

| Member | Student ID |
|---|---|
| Jhonatan Inoa Otero | 100801326 |
| Juan Carlos Mordan | CF5810 |
| Rafael Guitian Terrero | 100834627 |
| Marvin de la Cruz | 100839170 |
| Jesus Adalberto Rivera Martínez | 100834304 |

**Teacher:** Ing. Rubén Darío Estrella

---

## Data credits

- U.S. Bureau of Labor Statistics, *Current Population Survey: Labor Force Status Flows*.
  <https://www.bls.gov/cps/cps_flows.htm>
- Federal Reserve Bank of St. Louis, *FRED, Federal Reserve Economic Data*.
  <https://fred.stlouisfed.org>

The data is public. FRED asks users to cite the original source (BLS) and FRED.
