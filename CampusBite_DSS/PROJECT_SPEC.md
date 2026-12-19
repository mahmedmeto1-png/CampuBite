# PROJECT_SPEC.md - CampusBite DSS (source of truth)

**Status: Phases 1-4 of 6 complete (Phase 4 awaiting approval)** - Phases 1-2 finalized, Phase 3 delivered (Phase 1: design and data engineering; Phase 2: SQL, OLAP, data quality, with independent automated tests and a corrected financial-impact analysis). Phases 5-6 are NOT implemented.

## 1. Purpose and business problem
CampusBite is a **fictional** university-campus restaurant. A Decision Support System (DSS) helps management choose
**how many meals to prepare each day when demand is uncertain**.
- Over-preparing -> food waste, wasted ingredient and preparation cost.
- Under-preparing -> lost sales, unhappy customers.

This is an independent project: no Delta Foods data, names or scenario is used. **All data is synthetic.**

## 2. Decision variables (all in `src/config.py`, nothing hard-coded elsewhere)
| Item | Value | Nature |
|---|---|---|
| Alternatives (meals/day) | 50, 100, 150, 200 | given by the brief |
| Demand conditions (meals/day) | Low 50, Normal 100, High 150 | ASSUMPTION, calibrated on simulated demand (tercile medians 44.5 / 93 / 147) |
| EMV probabilities | 0.25 / 0.50 / 0.25 | ASSUMPTION (subjective; sum = 1). Not from historical data. |
| Selling price / meal | 45 EGP | ASSUMPTION (~ demand-weighted average menu price 46.4) |
| Preparation cost / meal | 27 EGP | ASSUMPTION (60% of price) |
| Waste (disposal) cost / unsold meal | 4 EGP | ASSUMPTION |
| Lost-sales (goodwill) penalty / unmet meal | 5 EGP | ASSUMPTION |

**Payoff formula (implemented in Phase 3, `src/decision_model/payoff.py`)** for prepare quantity *Q* and demand *D*:
`Payoff = price*min(Q,D) - prep_cost*Q - waste_cost*max(Q-D,0) - lost_sales_penalty*max(D-Q,0)`.
The foregone margin on unmet demand appears in the regret matrix; the penalty adds the customer-dissatisfaction effect.

## 3. Database design (SQLite, `data/database/campusbite.db`)
Star schema + supporting tables; diagram `docs/er_diagram.png` (Mermaid in `docs/er_diagram.md`), full column
descriptions in `docs/data_dictionary.md` (both generated from the live schema).

| Table | Role | Rows |
|---|---|---|
| dim_date | calendar, academic period, exam/weekend flags | 365 |
| dim_meal | 8 meals, category, serving size, price, standard cost | 8 |
| dim_outlet | 3 outlets, type, seating capacity, zone | 3 |
| dim_supplier | 6 suppliers (canonical names) | 6 |
| dim_ingredient | 20 ingredients, standard UOM (kg/L/piece), unit cost, preferred supplier | 20 |
| bridge_meal_ingredient | recipes (quantity per meal) - resolves meal<->ingredient M:N | 37 |
| fact_sales | date x meal x outlet: prepared, sold, wasted, unmet, revenue, cost | 8,760 |
| raw_orders | RAW supplier purchase orders with controlled defects (no quality constraints by design) | 2,120 |

8 foreign-key relationships (fact_sales->date/meal/outlet; bridge->meal/ingredient; ingredient->supplier;
raw_orders->ingredient/supplier). `raw_orders` keeps `supplier_id` valid but `supplier_name_raw` as typed; its
`order_id` is intentionally NOT unique and it has no CHECK constraints so defects can be stored. **Raw vs cleaned:**
raw data is never modified; Phase 2 cleaning will write to separate tables/files (e.g. `clean_orders`, `data/processed/`).

## 4. Data-generation process (`src/data_generation/generate_data.py`, seed 42)
1. Calendar 2024-09-01..2025-08-31 with academic periods (Semester Start, Regular Term, Exam Period, Winter Break, Summer Break); weekend = Fri/Sat.
2. Master data (meals, outlets, suppliers, ingredients, recipes) defined in the generator.
3. **Demand**: `mean = 125 x meal popularity x outlet share x weekday factor x period factor x daily shock x outlet-day shock`;
   `demand ~ Poisson(mean)` (shocks are lognormal: campus-wide sigma 0.15, outlet-day sigma 0.10).
4. **Preparation**: planner's forecast = mean without shocks x lognormal(bias 5%, sigma 0.15) (min 1 meal).
   `sold = min(prepared, demand)`, `wasted = prepared - sold`, `unmet = max(0, demand - prepared)`.
   *Assumption:* the simulated POS logs customers turned away, so demand = sold + unmet is recoverable (real systems usually only see sold = censored demand).
5. **Ingredient orders**: orders on Sunday and Wednesday sized from the ingredients the kitchen actually needed (x1.10), unit price = cost x noise; 15% of orders go to the general wholesaler (8% premium).
6. **Controlled defects** (disjoint rows, ground truth in `data/raw/defect_log.csv`): 25 delivery-before-order, 15 negative quantity,
   15 zero price, 15 NULL + 15 empty-string delivery dates, 80 supplier-name variants, 20 UOM label variants, 20 wrong UOM,
   20 duplicate order_ids (10 exact copies + 10 with a different quantity). By DSS category: validity-dates 25, validity-numeric 30,
   completeness 30, consistency 80, UOM 40, uniqueness 20 (= 225 injected rows; 2,120 raw rows incl. the 20 duplicates).
   The log is only for verifying Phase 2 detection; detection itself must work from the data, not the log.

Simulated demand profile (from `outputs/results/phase1_validation.md`): mean daily demand 93.5 meals, mean prepared 99.8,
waste 23.1% of prepared meals, unmet demand 18.0% of demand; daily-demand quantiles P10/25/50/75/90 = 34/50/92/134/160.
Waste and unmet are both high because per meal-outlet quantities are small (often < 10) and the planner cannot see daily shocks - a modelling consequence, not an observed fact.

## 5. Technology and architecture
Python 3.12, SQLite (stdlib `sqlite3`), pandas, NumPy, Matplotlib (+ `tabulate` for pandas `to_markdown`).
SQLite is enough for ~11k rows; DuckDB is not used (no meaningful benefit). Scikit-learn and Streamlit will be added to
`requirements.txt` when Phases 4-5 need them (scikit-learn 1.9.1 is already present in the environment; Streamlit is not installed yet).
Modules (`src/`): `config.py`, `data_generation/`, `database/` (schema, build, documentation, validation);
`sql_analysis/` (Phase 2), `olap/` (Phase 2), `data_quality/` (Phase 2), plus shared `db.py` (connection/query helpers) and `plotting.py` (one chart style).
`decision_model/` (payoff model + observed-data helpers, Phase 3), `decision_analysis/` (criteria, sensitivity, recommendation, charts, Phase 3).
`decision_tree/` (dataset, labels, model, charts, Phase 4) and `performance/` (Amdahl, measurement tools, experiments, charts, Phase 4).

## 6. Implementation decisions
- One central `config.py` for every assumption; schema in a plain `schema.sql`.
- CSVs are the raw layer; the database is always rebuilt from them (`build_db.py`), CSVs always rebuilt from the seed.
- CSV NULL token is `\N`; an empty field means the empty string, so NULL and '' stay distinguishable (needed for the Completeness check).
- ER diagram and data dictionary are generated from the live schema so documentation cannot drift from the code.

## 7. Phase 1 test results (actual run: `python run_phase1.py`)
17/17 validation checks PASS (details: `outputs/results/phase1_validation.md`): integrity, PK/FK design, `foreign_key_check`
= 0 violations, FK enforcement rejects an orphan insert, row counts DB = CSV, column types, fact grain/business rules,
calendar coverage, defect log = configured counts, determinism. A clean-room rebuild (sources only, fresh folder) produced
byte-identical `fact_sales.csv`, `raw_orders.csv`, `defect_log.csv`.

## 7b. Phase 2 - SQL, OLAP, data quality (implemented)
**Run:** `python run_phase2.py` (needs the database from `run_phase1.py`). Full results: `outputs/results/phase2_results.md`,
`outputs/results/data_quality_report.md`; tables in `outputs/tables/`, charts in `outputs/charts/`.

- **SQL** (`src/sql_analysis/queries.sql`, runner `run_queries.py`): 12 queries using SELECT, WHERE, JOIN (up to 3 tables), GROUP BY,
  HAVING, ORDER BY, COUNT, SUM, AVG, MIN, MAX, CASE, CTEs and a subquery. Each answers a business question; the one-sentence
  insight is computed from the result, not typed in.
- **OLAP** (`src/olap/olap_ops.py`): the cube is `fact_sales` joined to date, meal, outlet (8,760 cells). Four operations:
  Roll-up (month x meal -> quarter x category -> category -> total), Drill-down (category -> meal -> outlet), Slice
  (academic_period = Exam Period), Dice (category IN, outlet IN, quarter IN). Roll-up reconciliation: revenue is identical at all levels.
- **Data quality** (`src/data_quality/dq.py`): rules detect all six categories (9 defect types) directly in `raw_orders`; the Phase-1
  ground-truth log is used only to score the detector (precision = recall = 1.0 for all types - expected on cleanly injected synthetic
  defects; a real dataset would be messier). Counts: invalid dates 25, negative quantity 15, zero price 15, missing delivery 30
  (15 NULL + 15 ''), supplier-name variants 80 (37 spellings for 6 suppliers), UOM 40 (20 label variants + 20 wrong units), duplicate order_ids 20.
- **Cleaning keeps raw data intact:** new tables `clean_orders` (2,100 rows) and `rejected_orders` (20 rows) plus `data/processed/*.csv`.
  `raw_orders` is unchanged (SHA-256 fingerprint compared before/after). `clean_orders` has CHECK/UNIQUE constraints, so a bad row is refused.
  Every correction is flagged in `cleaning_flags`. Corrections/imputations are ASSUMPTIONS (sign error -> abs; zero price -> median price;
  dates -> order date + supplier median lead time; UOM label -> standard unit, supported by quantity-magnitude evidence: 20/20 wrong-unit rows have normal-sized quantities).
- **Financial impact (exact, spend = quantity x unit price; computed in `dq.financial_impact`, reconciled to the penny):**

  | Item | EGP |
  |---|---|
  | Raw total spend | 827,278.22 |
  | Duplicate rows removed (20) - double-counted spend | 7,578.35 |
  | Negative-quantity rows (15): ORIGINAL contribution | -14,482.78 |
  | Negative-quantity rows (15): CORRECTED contribution (abs of quantity) | +14,482.78 |
  | **Difference caused by the sign correction** | **+28,965.56** (= 2 x 14,482.78) |
  | Zero-price rows (15): original -> imputed contribution | 0.00 -> 11,481.47 (assumption: median price) |
  | Clean total spend | 860,146.91 |
  | Total change (clean - raw) | +32,868.69 = -7,578.35 + 28,965.56 + 11,481.47 |

  The 15 negative rows pulled raw spend DOWN by 14,482.78 EGP; converting them to positive values moves them from -14,482.78 to
  +14,482.78, so the correction itself raises total spend by 28,965.56 EGP, not 14,483. (An earlier version of this report
  described only the first half of that effect; it was corrected in the final Phase 2 review.)
- `clean_orders`/`rejected_orders` are created by `dq.py` (not `schema.sql`) because they are derived tables; rebuilding the database with
  `run_phase1.py` removes them until `run_phase2.py` is run again.

**Phase 2 verification (actual run):** `python run_phase2.py` -> 18/18 self-checks PASS (the 17 original checks plus the spend
reconciliation check added in the final review). Re-running produces byte-identical output tables; a Phase 1 -> Phase 2 rebuild from scratch passes.

**Independent automated tests (`tests/test_phase2.py`, Python `unittest`, 33 tests):**
`python -m unittest discover -s tests -v` -> 33/33 PASS. The tests run the real project code against the real SQLite database but compute
their expected values with separate SQL/pandas written inside the test file (they do not reuse `run_phase2.verify()`). Coverage:
- SQL: all 12 queries run; required SQL keywords present; results for Q1-Q5, Q7, Q9, Q10, Q12 recomputed independently from the tables.
- OLAP: roll-up (totals identical at every level + one independently computed cell), drill-down (real top category/meal, level totals),
  slice (only exam-period data, cell recomputed, differs from the yearly average), dice (multi-dimension filter recomputed in SQL).
- Data quality: all six categories detected and counted against independent SQL on `raw_orders`; every flagged row really violates its rule;
  detection code never reads `defect_log.csv` (source inspection + a guarded `read_csv` that fails if the log is touched); planting new defects
  in a COPY of `raw_orders` makes the detector find them (so detection depends on `raw_orders` only); the log is used only afterwards to score the detector.
- Raw data preserved: independent SHA-256 of `raw_orders` identical before/after running Phase 2, and the table equals the original Phase 1 CSV.
- Clean/rejected tables: clean = distinct order_ids, rejected = raw rows - distinct order_ids, clean + rejected = raw, row_id sets disjoint and complete,
  rejected rows are later copies of kept orders, every clean row passes every quality rule, corrections and flags verified row by row, table constraints refuse bad rows.
- Financial impact: negative-quantity original/corrected/difference recomputed from the database, the 2x relationship, the bridge to clean - raw,
  and that this document and the report state the verified figures.

## 7c. Phase 3 - Decision modeling and criteria (implemented)
**Run:** `python run_phase3.py`. Results: `outputs/results/phase3_results.md`, `phase3_management_recommendation.md`, `phase3_recommendation.json`;
tables `outputs/tables/p3_*.csv`; charts `outputs/charts/p3_*.png`.

**Modules.** `decision_model/payoff.py` (`DecisionParameters` with validation, `payoff_components`, `payoff_matrix`, `payoff_breakdown`,
newsvendor critical ratio); `decision_model/demand_profile.py` (observed daily demand, observed unit economics, observed day-frequencies,
historical replay - all from the database); `decision_analysis/criteria.py` (Maximin, Maximax, Minimax Regret, EMV, regret matrix, expected regret, EVPI,
comparison + explanation of disagreements); `decision_analysis/sensitivity.py`; `decision_analysis/recommendation.py`; `decision_analysis/charts.py`.
Every input comes from `src/config.py` or from `DecisionParameters` overrides (Phase 5 will let the user edit them); nothing is typed into the matrix.

**Payoff matrix (EGP/day, computed):**

| Prepare | Low (50) | Normal (100) | High (150) |
|---|---|---|---|
| 50 | 900 | 650 | 400 |
| 100 | -650 | 1,800 | 1,550 |
| 150 | -2,200 | 250 | 2,700 |
| 200 | -3,750 | -1,300 | 1,150 |

Regret matrix (best payoff in the column - payoff): 50: 0 / 1,150 / 2,300; 100: 1,550 / 0 / 1,150; 150: 3,100 / 1,550 / 0; 200: 4,650 / 3,100 / 1,550.

**Criteria results:** Maximin -> 50 (worst case +400); Maximax -> 150 (best case 2,700); Minimax Regret -> 100 (max regret 1,550);
EMV (documented probabilities 0.25/0.50/0.25) -> 100 (EMV 1,125; others 650 / 250 / -1,300). They differ because they encode different attitudes to risk
(pessimist, optimist, regret-averse, risk-neutral). Expected value of perfect information = 675 EGP/day = smallest expected regret (identity verified).
Newsvendor cross-check: critical ratio 23/54 = 0.426 -> smallest demand level reaching that cumulative probability = 100, equal to the EMV choice.

**Recommendation (generated, not typed):** decision rule = EMV is the primary criterion when valid probabilities exist (otherwise Minimax Regret); the result is
then cross-checked by five computed signals. Current result: **prepare 100 meals/day**, support "moderate" (3 of 5 signals):
Minimax Regret agrees (pass); historical replay ranks 100 first (pass, but only 496 vs 491 EGP/day for 50); one-way sensitivity keeps the choice in 23 of 24 cases (96%, pass; the
choice flips to 50 if the selling price falls ~29% or the preparation cost rises ~36%); the choice wins only 47% of 231 probability combinations (fail); and **EMV with the observed
day-frequencies selects 50, not 100** (fail).

**Important honesty note - assumptions vs observed data.** The documented probabilities (25/50/25) are ASSUMPTIONS. In the simulated year the share of days whose demand is nearest to
Low/Normal/High (50/100/150 meals) is 44.7% / 24.4% / 31.0%. With those frequencies EMV(50) = 684 > EMV(100) = 628. Historical replay (same quantity every day, actual daily demand) gives
mean daily payoff 491 (50), 496 (100), -234 (150), -1,625 (200); preparing 100 loses money on 39% of days (50: 8%) with a daily standard deviation of 1,289 EGP (50: 363). So 100 vs 50 is close on
average but 100 is much riskier. The documented probabilities were NOT changed (they are the stated assumptions); management should decide whether to keep them or adopt observed frequencies.
Observed (still simulated) unit economics: realised price 46.59 vs assumed 45; standard preparation cost 27.80 vs assumed 27.

**Phase 3 verification (actual runs):** `python run_phase3.py` -> 16/16 self-checks PASS (formula recomputed cell by cell, regret properties, each criterion vs argmax, EMV + expected regret =
perfect-information value, EVPI, newsvendor, grid validity, replay recomputation). `tests/test_phase3.py`: 31 independent unittest tests (hand-worked examples, brute-force recomputation,
200 random-parameter newsvendor property checks, recommendation changes with inputs and has no hard-coded quantity, sensitivity/break-even flips verified, SQL-based checks of the replay and
observed frequencies, database tables unchanged). Whole suite: `python -m unittest discover -s tests -v` -> 64/64 PASS (33 Phase 1-2 + 31 Phase 3).

## 7d. Phase 4 - Decision Tree and performance analysis (implemented)
**Run:** `python run_phase4.py` (about 1 minute; `--fast` for a quick noisier run). Results: `outputs/results/phase4_results.md`, `phase4_decision_tree_rules.txt`,
`phase4_classification_reports.txt`; tables `outputs/tables/p4_*.csv`; charts `outputs/charts/p4_*.png`. Adds `requirements.txt` entry `scikit-learn>=1.5` (needed for `DecisionTreeClassifier`).

### Part A - Decision Tree (`src/decision_tree/`)
- **Problem:** classify the demand level (Low / Normal / High) of a meal at an outlet on a day. One row = meal x outlet x day (8,592 usable rows; the first 7 days of every meal-outlet are dropped because one feature needs history).
- **Target / labels:** demand = units_sold + units_unmet. Cut points are the 25th/75th percentile of demand in the TRAINING set only (Low <= 1 meal, High > 6 meals, otherwise Normal), then applied to the test rows.
  Labels are relative to this dataset, not absolute business thresholds. Class shares: train Low 30.0% / Normal 50.9% / High 19.0%; test 30.9% / 49.8% / 19.3%.
- **Features (9):** meal category, serving size, outlet capacity (seats), average units sold of the same meal-outlet over the PREVIOUS 28 days (today excluded), day of week, is_weekend, month, is_exam_period, academic_period.
- **Leakage control:** no same-day outcome (units_sold, units_unmet, units_wasted, revenue, preparation_cost, demand) is a feature; `units_prepared` (the kitchen's own forecast) is excluded by design; ids and price excluded. Verified by tests, including a perturbation test (changing one day's sales never moves that day's own feature) and a test that inflating the test rows' demand cannot move the thresholds.
- **Preprocessing / model:** One-Hot Encoding (fitted on training rows) for the two categorical features; `train_test_split(test_size=0.3, random_state=42)` (6,014 train / 2,578 test); `DecisionTreeClassifier(max_depth=3, random_state=42)`; baseline = always predict the training majority class ('Normal'); extra model with `class_weight="balanced"`.
- **Rules (`export_text`)**: the root splits on `avg_units_sold_prev28 <= 3.59`; then `is_weekend`; then `avg_units_sold_prev28` again. Only these two features are used (importance 61% / 39%). Tree picture: `p4_decision_tree.png` (`plot_tree`).

| Test-set result | Accuracy | Balanced acc. | Macro-F1 | Recall Low / Normal / High |
|---|---|---|---|---|
| Decision Tree (depth 3) | 0.632 | 0.552 | 0.581 | 0.44 / 0.86 / 0.36 |
| Tree, class_weight=balanced | 0.618 | 0.654 | 0.625 | 0.75 / 0.50 / 0.71 |
| Baseline (always Normal) | 0.498 | 0.333 | 0.222 | 0 / 1 / 0 |

Confusion matrix of the depth-3 tree (rows actual, columns predicted Low/Normal/High): Low 348/445/3; Normal 152/1,102/30; High 3/315/180. Training accuracy 64.1% vs test 63.2% (no overfitting; a depth-3 tree mostly underfits).
**Reading:** the tree clearly beats the baseline but is wrong on 36.8% of rows, mostly by predicting 'Normal' for real Low/High days. Balancing trades overall accuracy and Normal recall for much better detection of Low and High days.
**It is NOT a perfect forecaster:** synthetic data (the tree can only rediscover the generator's weekday/season structure), depth 3 is very simple, the random split lets neighbouring days appear in both sets (test score probably optimistic), units_sold is censored by what was prepared, and percentile labels are relative.

### Part B - Performance (`src/performance/`)
- **Workflow measured** = one refresh of the decision screen: Data Retrieval (2 SQL queries) -> Model Computation (payoff, criteria, one-way sensitivity) -> Dialog (tables + chart rendered headless to PNG bytes).
  **Dialog is a PROXY** (rendering time only; no interactive UI exists before Phase 5; user think-time not measured). **Network = NOT AVAILABLE** (local SQLite; not measured, not estimated).
- **Typical measured shares (medians, 40 repetitions; exact values and variation are in `p4_perf_components.csv`):** Dialog about 49% (~74 ms, high run-to-run variation, CV ~35%), Model Computation about 47% (~71 ms), Data Retrieval about 4% (~6 ms).
  Inside Model Computation the core model (payoff + regret + 4 criteria) takes about 2 ms and the one-way sensitivity analysis about 62 ms (about 96%).
- **Amdahl's Law** `S = 1 / ((1 - f) + f / s)`: the maximum possible overall speed-up from perfecting a single component is about 1.04x for Data Retrieval, 1.9x for Model Computation and 1.9x for Dialog (full table `p4_perf_amdahl.csv`).
- **Weekly pre-aggregation (applicable, implemented):** derived table `agg_weekly_sales` (week x meal x outlet, 1,296 rows vs 8,760 detail rows; totals verified equal). Weekly query about 3.0 ms -> 0.4 ms (about 7x, identical results). On a temporary in-memory copy with 438,000 rows: about 160 ms -> 0.4 ms (about 375x; pays for its one-time build after about 2 queries).
  Whole request: Amdahl predicts about 1.02x (the weekly query is only f = 2.2% of the request); measured 1.02x-1.07x across runs - the difference is timing noise (Dialog varies by ~35%). Lesson: a large local gain gives a tiny global gain when the component is a small fraction.
- **Warm start (ADAPTED, labelled as such):** the project has no iterative solver, so a solver warm start does not exist. The experiment compares the first workflow run in a fresh Python process with later runs in the same process (mostly saves Dialog: first matplotlib figure). Measured 1.05x-1.30x across runs.
- **Relaxed solver tolerance: NOT APPLICABLE** (no optimization solver; the decision model enumerates 4 x 3 payoffs exactly). No number reported (a test checks that no optimization library is used).
- **Reproducibility:** the Decision Tree results are deterministic (seed 42). Timings are not byte-identical between runs (the method is reproducible; variation is reported).

**Phase 4 verification (actual runs):** `python run_phase4.py` -> 18/18 self-checks PASS. `tests/test_phase4.py`: 36 independent tests (SQL window-function recomputation of the lag feature, perturbation leakage test, split/label/threshold tests, hand-written tree traversal compared with `predict`, hand-computed confusion matrices / precision / recall / F1 / accuracy,
baseline checks, closed-form Amdahl cases, pre-aggregation equality against independent pandas, stored-result consistency). Whole suite: `python -m unittest discover -s tests -v` -> 100/100 PASS (33 Phase 1-2 + 31 Phase 3 + 36 Phase 4).

## 8. Known limitations / open points
- Demand is simulated; any model result reflects the generator's assumptions, not real behaviour.
- The EMV probabilities and all financial parameters are assumptions; the observed simulated frequencies differ from the documented probabilities (see 7c) and change the EMV choice from 100 to 50.
- The demand conditions are three points (50/100/150 meals); real daily demand is continuous (12-230 in the simulated year). The nearest-scenario mapping used for observed frequencies is coarse.
- Support thresholds (>=75% one-way stability, >=50% of probability grid) are design choices, not statistical tests.
- Tie-break rule: smallest quantity (no ties occur with the current parameters).
- The probabilities question from Phase 3 (documented 25/50/25 vs observed 45/24/31, which flips the EMV choice from 100 to 50) is still OPEN and awaits a management decision; Phase 4 did not change any assumption.
- Per-row defect counts differ from "defective order_id" counts for duplicates (20 extra rows -> 20 order_ids appearing twice).
- `requirements.txt` still lists Phase 1-2 dependencies only (no new package was needed for Phase 2).
- Quarter labels follow the calendar: 2024-Q3 (Sep only) and 2025-Q3 (Jul-Aug) are partial/seasonal quarters, so they look small.
- Detection accuracy of 100% reflects synthetic, cleanly separable defects and says nothing about real-world data.
- Q5/Q12 use `raw_orders` directly (defects included, documented in the query notes); cleaned analysis can use `clean_orders`.

## 9. Remaining requirements
Phase 5 Streamlit application; Phase 6 tests for the remaining phases (Phase 1-4 tests exist), end-to-end test, report, PowerPoint, screenshots, final verification.
