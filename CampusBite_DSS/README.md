# CampusBite DSS - Smart Restaurant Food Preparation Decision Support System
Academic DSS project (fictional campus restaurant, **synthetic data**). Current status: **Phase 5 of 6** (backend API + interactive frontend done).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## Rebuild data, database, ER diagram, data dictionary and validation
```bash
python run_phase1.py
```
Individual steps: `python -m src.data_generation.generate_data`, `python -m src.database.build_db`,
`python -m src.database.documentation`, `python -m src.database.validate_db`.

## Phase 2: SQL, OLAP and data quality
```bash
python run_phase2.py        # runs 12 SQL queries, 4 OLAP operations, data-quality detection + cleaning, then self-verification
```
Results: `outputs/results/phase2_results.md`, `outputs/results/data_quality_report.md`, tables in `outputs/tables/`, charts in `outputs/charts/`.

## Phase 3: decision model, criteria, recommendation
```bash
python run_phase3.py        # payoff + regret matrices, Maximin / Maximax / Minimax Regret / EMV, sensitivity, recommendation
```
Results: `outputs/results/phase3_results.md`, `phase3_management_recommendation.md`; assumptions live in `src/config.py`.

## Phase 4: Decision Tree and performance analysis
```bash
python run_phase4.py          # Decision Tree (+ baseline, balanced), Amdahl's Law, pre-aggregation / warm-start experiments (~1 min)
python run_phase4.py --fast   # same method, fewer repetitions
```
Results: `outputs/results/phase4_results.md`. Requires `scikit-learn` (in `requirements.txt`). Creates the derived table `agg_weekly_sales`. Timings vary between runs.

## Phase 5: system architecture (FastAPI backend + Streamlit frontend)
Three layers: **Data** (`data/database/campusbite.db`, opened READ-ONLY by the API) -> **Service** (`src/api/`: FastAPI + Pydantic + the shared decision
engine in `src/decision_model`, `src/decision_analysis`, `src/olap`, `src/decision_tree`, `src/performance`) -> **Presentation** (`src/ui/`: Streamlit + Plotly,
HTTP only; it never computes payoffs, regrets, criteria or aggregations).
```bash
pip install -r requirements.txt
# terminal 1 - API (docs at http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000
# terminal 2 - UI (set API_URL if the API is not on localhost:8000)
streamlit run src/ui/app.py
# tests (API tests need fastapi + httpx; the service tests run anywhere)
pytest tests/test_api.py -v
pytest tests -q
```
Windows PowerShell: `$env:API_URL="http://localhost:8000"; streamlit run src/ui/app.py`.  Other API settings: `CAMPUSBITE_DB_PATH` (alternative database file).

Endpoints: `GET /api/health`, `/api/meta/filters`, `/api/kpis`, `/api/sales/{monthly,meals,outlets}`, `/api/data-quality/summary`,
`/api/olap/{rollup,drilldown,slice}`, `POST /api/olap/dice`, `GET /api/dss/defaults`, `POST /api/dss/simulate`, `POST /api/dss/sensitivity`, `GET /api/model-insights/summary`.
Filters (`date_from`, `date_to`, `category`, `meal_name`, `outlet`; repeat a parameter for several values): a selection that matches nothing returns zeros / empty lists with HTTP 200.
Invalid input (probabilities not summing to 1 or outside 0..1, negative money, < 2 alternatives, unknown OLAP member ...) returns HTTP 422 with `{"message": ..., "detail": [...]}`.

## Tests
```bash
python -m unittest discover -s tests -v     # 100 independent tests for Phases 1-4 (real code, real database)
pytest tests -q                              # Phases 1-5 (test_api.py is skipped automatically if fastapi / httpx are missing)
```

## Key files
`PROJECT_SPEC.md` (source of truth) · `src/config.py` (all assumptions) · `src/database/schema.sql` ·
`docs/er_diagram.png` · `docs/data_dictionary.md` · `outputs/results/phase1_validation.md` · `data/raw/*.csv` · `data/database/campusbite.db`

## Troubleshooting
Run commands from the project root (the folder containing `src/`). `ModuleNotFoundError: src` means you are in the wrong folder.
