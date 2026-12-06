# Stack facts — markov-stochastic-processes

One-time school project (UASD EST-8515, Final Project 1). Keep it light.

## Stack
- Language: Python 3.12 (same as Google Colab). Local venv: `.venv/` (created with `python3.12 -m venv .venv`).
- Libraries: numpy, scipy, pandas, matplotlib, ipywidgets. No web framework, no database, no API, no frontend app.
- Exception (approved 2026-12-06): `gradio==6.32.0` for the optional probability web app (`calculator_web.py`); it is imported lazily and the notebook runs without it.
- Package: `src/markov_labor/` (modules: data, linalg, markov, random_vars, simulation, plots, calculator, calculator_app, calculator_web).
- Demo: `demo.ipynb` (Google Colab; first cell clones the repo and adds `src/` to the path).

## Commands
- Install: `.venv/bin/pip install -r requirements.txt`
- Tests: `.venv/bin/python -m pytest -q`
- Run the notebook end to end: `.venv/bin/jupyter execute demo.ipynb` (or nbclient)

## Conventions
- Everything in simple English (code comments, docstrings, notebook, docs).
- Type hints + docstrings on every public function. Named constants, no magic numbers.
- Fixed seed everywhere (`SEED` constant). Use `numpy.random.default_rng`.
- Pure functions; do not mutate inputs (return new arrays/frames).
- Float checks use tolerances (`PROB_TOL`), never `==`.
- Every chart is saved to `outputs/figures/*.png`; every key number to `outputs/results.json`.

## Workflow
- Work directly on `main`. No branches, PRs, CI, deployment or review rounds.
- Tracker: none (no tickets).
