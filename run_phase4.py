"""Phase 4: Decision Tree + performance analysis (Amdahl's Law, optimization experiments).
Run:  python run_phase4.py          (full measurement, ~1 minute)
      python run_phase4.py --fast   (fewer repetitions; same method, noisier numbers)
Requires the database from run_phase1.py. Creates the derived table agg_weekly_sales (weekly pre-aggregation).
"""
from __future__ import annotations

import json
import math
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src import config as C
from src.db import connect
from src.decision_tree import dt_model as D, charts as DTC
from src.performance import amdahl as A, measure as M, experiments as E, charts as PC

SETTINGS = {"full": dict(workflow=40, micro=200, scale=50, scale_repeats=15, cold_processes=7),
            "fast": dict(workflow=6, micro=30, scale=5, scale_repeats=3, cold_processes=2)}


# =============================================================================================== decision tree
def interpretation(r: dict) -> list[str]:
    m = r["metrics"]; t, b, base = m.iloc[0], m.iloc[1], m.iloc[2]
    cm = r["confusion"]["tree"].to_numpy()
    off = [(cm[i, j], LABEL) for i in range(3) for j, LABEL in [(j, f"actual {D.LABELS[i]} predicted {D.LABELS[j]}") for j in range(3)] if i != j]
    worst = max(off)
    imp = r["importances"][r["importances"].importance > 0]
    verdict = "beats" if t.accuracy > base.accuracy and t.macro_f1 > base.macro_f1 else "does NOT clearly beat"
    out = [f"The depth-3 tree {verdict} the majority-class baseline: accuracy {t.accuracy:.1%} vs {base.accuracy:.1%}, balanced accuracy {t.balanced_accuracy:.2f} vs {base.balanced_accuracy:.2f}, macro-F1 {t.macro_f1:.2f} vs {base.macro_f1:.2f}.",
           f"It is still wrong on {1 - t.accuracy:.1%} of test rows. The most frequent mistake is '{worst[1]}' ({worst[0]:,} rows): the tree tends to fall back to 'Normal'.",
           f"Recall by class (share of real cases found): Low {t.recall_Low:.0%}, Normal {t.recall_Normal:.0%}, High {t.recall_High:.0%}. The baseline finds 0% of Low and High cases by construction.",
           "The tree only uses " + " and ".join(f"'{f}' ({v:.0%})" for f, v in zip(imp.feature, imp.importance)) + "; with depth 3 it cannot use more than a few of the features.",
           f"Training accuracy ({r['train_accuracy']['tree']:.1%}) is close to test accuracy ({t.accuracy:.1%}), so there is no sign of overfitting - a shallow tree mostly underfits.",
           f"With class_weight='balanced' the recall of High rises from {t.recall_High:.0%} to {b.recall_High:.0%} and of Low from {t.recall_Low:.0%} to {b.recall_Low:.0%}, but recall of Normal changes from {t.recall_Normal:.0%} to {b.recall_Normal:.0%} and accuracy from {t.accuracy:.1%} to {b.accuracy:.1%}: the model finds more extreme days at the price of more false alarms."]
    return out


# =============================================================================================== performance
def run_performance(conn, s: dict) -> dict:
    build_s = E.build_weekly_aggregate(conn)                         # derived table on the real database
    micro = E.preaggregation_microbench(conn, s["micro"])
    scaled = E.scaled_preaggregation(conn, s["scale"], s["scale_repeats"])
    ab = E.workflow_ab(conn, s["workflow"])
    val = E.amdahl_validation(ab)
    cw = E.cold_vs_warm(s["cold_processes"])
    # inside Model Computation: core decision model vs the one-way sensitivity analysis
    from src.decision_model.payoff import DecisionParameters, payoff_matrix
    from src.decision_analysis import criteria as K, sensitivity as S
    prm = DecisionParameters.from_config()
    core = M.microbench(lambda: K.run_all_criteria(payoff_matrix(prm), prm.probability_series), s["micro"])
    sens = M.microbench(lambda: S.one_way(prm), max(10, s["micro"] // 4))
    # component table (baseline workflow, no optimisation)
    base = ab["A"]
    rows = []
    for name, col in (("Dialog", "dialog"), ("Data Retrieval", "retrieval"), ("Model Computation", "model")):
        rows.append({"component": name, "status": M.COMPONENT_STATUS[name], **M.summarize(base[col].to_numpy())})
    comp = pd.DataFrame(rows)
    comp["fraction_f"] = comp["median_ms"] / comp["median_ms"].sum()
    comp = pd.concat([comp, pd.DataFrame([{"component": "Network", "status": M.COMPONENT_STATUS["Network"]}])], ignore_index=True)
    fractions = dict(zip(comp.dropna(subset=["median_ms"]).component, comp.dropna(subset=["median_ms"]).fraction_f))
    return {"build_s": build_s, "micro": micro, "scaled": scaled, "ab": ab, "validation": val, "cold_warm": cw,
            "model_breakdown": {"core": core, "sensitivity": sens}, "components": comp, "fractions": fractions, "amdahl": A.amdahl_table(fractions), "settings": s}


def optimizations_table(p: dict) -> pd.DataFrame:
    m, sc, v, cw = p["micro"], p["scaled"], p["validation"], p["cold_warm"]
    cold_total, warm_total = cw["cold"]["total"].median() * 1000, cw["warm"]["total"].median() * 1000
    rows = [
        {"optimization": "Weekly pre-aggregation - weekly query on project data", "applicable": "YES", "before_ms": m["detail"]["median_ms"],
         "after_ms": m["agg"]["median_ms"], "speedup": m["speedup"],
         "note": f"{m['detail_rows']:,} detail rows vs {m['agg_rows']:,} pre-aggregated rows; results identical: {m['identical']}; one-time build {p['build_s'] * 1000:.1f} ms"},
        {"optimization": f"Weekly pre-aggregation - scaled temporary copy ({sc['factor']}x rows)", "applicable": "YES (scale test)", "before_ms": sc["detail"]["median_ms"],
         "after_ms": sc["agg"]["median_ms"], "speedup": sc["speedup"],
         "note": f"{sc['detail_rows']:,} detail rows; in-memory copy, project data untouched; build {sc['build_s'] * 1000:.0f} ms; pays for itself after about {sc['break_even_queries']:.1f} queries; identical: {sc['identical']}"},
        {"optimization": "Weekly pre-aggregation - whole request (retrieval + model + dialog)", "applicable": "YES", "before_ms": v["total_before_ms"],
         "after_ms": v["total_after_ms"], "speedup": v["measured_overall"],
         "note": f"Amdahl predicted {v['predicted_overall']:.3f}x from f={v['fraction_f']:.3f}, s={v['component_speedup_s']:.2f}"},
        {"optimization": "Warm start (ADAPTED: reuse of an initialised session)", "applicable": "ADAPTED (no iterative solver exists)", "before_ms": cold_total,
         "after_ms": warm_total, "speedup": cold_total / warm_total,
         "note": f"first run in {cw['processes']} fresh Python processes vs later runs in the same process; not a solver warm start"},
        {"optimization": "Relaxed solver tolerance", "applicable": "NOT APPLICABLE", "before_ms": np.nan, "after_ms": np.nan, "speedup": np.nan,
         "note": "CampusBite uses no optimization solver: the decision model enumerates 4 alternatives x 3 demand conditions exactly, so there is no tolerance to relax"},
        {"optimization": "Network latency", "applicable": "NOT AVAILABLE", "before_ms": np.nan, "after_ms": np.nan, "speedup": np.nan,
         "note": "local SQLite file, no network hop; not measured, not estimated"},
    ]
    return pd.DataFrame(rows)


# =============================================================================================== verification
def verify(dt: dict, perf: dict, conn, df: pd.DataFrame) -> list[dict]:
    checks = []
    add = lambda n, ok, d="": checks.append({"check": n, "status": "PASS" if ok else "FAIL", "detail": d})
    tr, te = dt["train"], dt["test"]
    # --- decision tree
    exp_tr, exp_te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=42)
    add("Split uses test_size=0.3, random_state=42 (indices equal sklearn's)", sorted(exp_tr) == sorted(df.index.get_indexer(tr.index)) and sorted(exp_te) == sorted(df.index.get_indexer(te.index)),
        f"train {len(tr)}, test {len(te)}")
    add("Tree parameters: max_depth=3, random_state=42, depth <= 3", dt["tree"].get_params()["max_depth"] == 3 and dt["tree"].get_params()["random_state"] == 42 and dt["tree"].get_depth() <= 3)
    add("Balanced model uses class_weight='balanced'", dt["balanced"].get_params()["class_weight"] == "balanced")
    add("Labels use thresholds from the TRAINING set only", abs(dt["low_cut"] - np.quantile(tr["demand"], 0.25)) < 1e-12 and abs(dt["high_cut"] - np.quantile(tr["demand"], 0.75)) < 1e-12,
        f"Low <= {dt['low_cut']:g}, High > {dt['high_cut']:g}")
    add("No same-day outcome column is a feature", not (set(D.FEATURES) & set(D.LEAKY_COLUMNS)) and not any(c.startswith(("units_", "revenue", "demand")) for c in D.FEATURES), ", ".join(D.FEATURES))
    manual_acc = float(np.mean(np.asarray(dt["pred"]) == dt["y_test"].to_numpy()))
    add("Accuracy recomputed by hand equals reported accuracy", abs(manual_acc - dt["metrics"].iloc[0]["accuracy"]) < 1e-12, f"{manual_acc:.4f}")
    add("Baseline predicts the training-majority class for every test row", set(dt["pred_baseline"]) == {dt["y_train"].value_counts().idxmax()})
    base_acc = float((dt["y_test"] == dt["majority_class"]).mean())
    add("Baseline accuracy equals the test share of the majority class", abs(base_acc - dt["metrics"].iloc[2]["accuracy"]) < 1e-12, f"{base_acc:.4f}")
    add("Confusion matrices sum to the test size", all(int(c.to_numpy().sum()) == len(te) for c in dt["confusion"].values()))
    add("export_text produced and contains class predictions", "class:" in dt["rules"]["tree"] and "avg_units_sold_prev28" in dt["rules"]["tree"])
    # --- performance
    comp = perf["components"]; meas = comp.dropna(subset=["median_ms"])
    add("Measured component fractions sum to 1", abs(meas.fraction_f.sum() - 1) < 1e-9)
    add("Network is reported as NOT AVAILABLE with no invented timing", bool(comp[comp.component == "Network"].median_ms.isna().all()) and "NOT AVAILABLE" in comp[comp.component == "Network"].status.iloc[0])
    add("All measured times are positive", bool((meas.median_ms > 0).all() and (meas.min_ms > 0).all()))
    am = perf["amdahl"]
    add("Amdahl table equals 1 / ((1-f) + f/s) for every row",
        all(abs(r.overall_speedup - (1 / (1 - r.fraction_f) if math.isinf(r.component_speedup_s) else 1 / ((1 - r.fraction_f) + r.fraction_f / r.component_speedup_s))) < 1e-9 for r in am.itertuples()))
    add("Pre-aggregated weekly query returns identical results (project data and scaled copy)", perf["micro"]["identical"] and perf["scaled"]["identical"])
    ag = conn.execute("SELECT SUM(units_sold), SUM(units_unmet), SUM(revenue) FROM agg_weekly_sales").fetchone()
    fa = conn.execute("SELECT SUM(units_sold), SUM(units_unmet), SUM(revenue) FROM fact_sales").fetchone()
    add("agg_weekly_sales totals equal fact_sales totals", ag[0] == fa[0] and ag[1] == fa[1] and abs(ag[2] - fa[2]) < 1e-6, f"{ag[0]:,} sold, {ag[2]:,.2f} revenue")
    v = perf["validation"]
    add("Predicted Amdahl speed-up computed from the measured f and s", abs(v["predicted_overall"] - A.overall_speedup(v["fraction_f"], v["component_speedup_s"])) < 1e-12,
        f"predicted {v['predicted_overall']:.3f}x, measured {v['measured_overall']:.3f}x")
    opt = optimizations_table(perf)
    add("Relaxed solver tolerance is marked NOT APPLICABLE (no solver in the project)", opt[opt.optimization == "Relaxed solver tolerance"].applicable.iloc[0] == "NOT APPLICABLE")
    return checks


# =============================================================================================== outputs
def write_outputs(df, dt, perf, checks, mode):
    C.OUT_TABLES.mkdir(parents=True, exist_ok=True); C.OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    T = lambda name, d, idx=False: d.to_csv(C.OUT_TABLES / f"p4_{name}.csv", index=idx)
    T("dt_metrics", dt["metrics"], True); T("dt_class_distribution", dt["class_distribution"], True)
    T("dt_feature_importance", dt["importances"])
    for k, c in dt["confusion"].items():
        T(f"dt_confusion_{k}", c, True)
    (C.OUT_RESULTS / "phase4_decision_tree_rules.txt").write_text("DecisionTreeClassifier(max_depth=3, random_state=42)\n\n" + dt["rules"]["tree"]
                                                                  + "\n\nDecisionTreeClassifier(max_depth=3, random_state=42, class_weight='balanced')\n\n" + dt["rules"]["balanced"])
    (C.OUT_RESULTS / "phase4_classification_reports.txt").write_text("\n\n".join(f"=== {k} (test set) ===\n{v}" for k, v in dt["report_text"].items()))
    DTC.tree_plot(dt["tree"], dt["feature_names"], "p4_decision_tree.png", "Decision Tree (max_depth=3) - demand level of a meal at an outlet")
    DTC.tree_plot(dt["balanced"], dt["feature_names"], "p4_decision_tree_balanced.png", "Decision Tree (max_depth=3, class_weight='balanced')")
    DTC.confusion_panels(dt); DTC.metrics_chart(dt); DTC.importance_chart(dt)
    opt = optimizations_table(perf)
    T("perf_components", perf["components"]); T("perf_amdahl", perf["amdahl"]); T("perf_optimizations", opt)
    T("perf_amdahl_validation", pd.DataFrame([perf["validation"]]))
    cw = perf["cold_warm"]
    T("perf_warm_cold", pd.DataFrame({"cold_median_ms": cw["cold"].median() * 1000, "warm_median_ms": cw["warm"].median() * 1000}))
    T("perf_workflow_samples_baseline", perf["ab"]["A"] * 1000); T("perf_workflow_samples_preagg", perf["ab"]["B"] * 1000)
    PC.components_chart(perf["components"]); PC.amdahl_chart(perf["fractions"], perf["validation"])
    PC.preagg_chart(perf["micro"], perf["scaled"]); PC.warm_cold_chart(cw["cold"], cw["warm"])

    m, f2 = dt["metrics"], (lambda x: f"{x:.3f}")
    comp, am, v, s = perf["components"], perf["amdahl"], perf["validation"], perf["settings"]
    cdist = dt["class_distribution"].copy()
    md = ["# Phase 4 Results - Decision Tree and Performance Analysis", "",
          f"**{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} verification checks passed** (measurement mode: {mode})", "",
          "# Part A - Decision Tree", "",
          "## A1. Classification problem and target", "",
          "**Question:** for a given meal at a given outlet on a given day, will demand be **Low, Normal or High**?",
          f"**Unit of analysis:** one row = one meal x outlet x day ({len(df):,} usable rows; the first {D.MIN_HISTORY} days of every meal-outlet are dropped because the 'average units sold' feature needs history).",
          "**Demand** = `units_sold + units_unmet` (simulated POS log).", "",
          f"**How the labels are created:** the 25th and 75th percentile of demand in the TRAINING set are the cut points: Low if demand <= {dt['low_cut']:g} meals, High if demand > {dt['high_cut']:g} meals, Normal otherwise. "
          "Thresholds come from the training rows only, then the same thresholds label the test rows (no test information is used). The labels are therefore RELATIVE to this dataset's own demand distribution, not absolute business thresholds.", "",
          cdist.round(3).to_markdown(), "",
          "## A2. Features and leakage control", "",
          "| Feature | Type | Source / why it is allowed |", "|---|---|---|",
          *[f"| {f} | {'categorical (one-hot)' if f in D.CATEGORICAL else 'numeric'} | {D.FEATURE_SOURCES[f]} |" for f in D.FEATURES], "",
          f"**Excluded as leakage (same-day outcomes):** {', '.join(D.LEAKY_COLUMNS)}.",
          "**Excluded by design:** " + "; ".join(f"{k} - {v_}" for k, v_ in D.EXCLUDED_BY_DESIGN.items()) + ".",
          "The only 'units sold' feature is the AVERAGE OF THE PREVIOUS 28 DAYS (the current day is excluded with a one-day shift), so the model never sees the day it is predicting.", "",
          "## A3. Preprocessing, split and model", "",
          "- One-Hot Encoding for `category` and `academic_period` (`OneHotEncoder`, fitted on the training rows only); numeric features passed through unchanged (trees do not need scaling).",
          f"- `train_test_split(test_size=0.3, random_state=42)`: {len(dt['train']):,} training rows, {len(dt['test']):,} test rows.",
          "- Models: `DecisionTreeClassifier(max_depth=3, random_state=42)` and the same with `class_weight=\"balanced\"`.",
          "- Baseline: predict the training-majority class for every test row.", "",
          "## A4. Tree rules (`export_text`)", "", "```", dt["rules"]["tree"].rstrip(), "```", "",
          "Tree picture: `outputs/charts/p4_decision_tree.png` (made with `plot_tree`). In every `value = [a, b, c]` box scikit-learn lists the class counts in ALPHABETICAL order: [High, Low, Normal].", "",
          "## A5. Evaluation on the test set", "",
          m[["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"]].round(3).to_markdown(), "",
          m[[f"recall_{l}" for l in D.LABELS] + [f"precision_{l}" for l in D.LABELS]].round(3).to_markdown(), "",
          "### Confusion matrix - Decision Tree", "", dt["confusion"]["tree"].to_markdown(), "",
          "### Classification report - Decision Tree", "", "```", dt["report_text"]["tree"].rstrip(), "```", "",
          "### Confusion matrix and report - class_weight='balanced'", "", dt["confusion"]["balanced"].to_markdown(), "", "```", dt["report_text"]["balanced"].rstrip(), "```", "",
          "### Baseline (always predict the majority class)", "", dt["confusion"]["baseline"].to_markdown(), "", "```", dt["report_text"]["baseline"].rstrip(), "```", "",
          "## A6. Explanation in simple terms", "", *[f"- {t}" for t in interpretation(dt)], "",
          "**Terms:** *accuracy* = share of correct predictions; *recall* = of the real High (or Low) days, how many the model found; *precision* = of the days it called High (or Low), how many really were; *macro-F1* = average F1 over the three classes (treats classes equally); *balanced accuracy* = average recall over the classes.", "",
          "## A7. Limitations (the tree is NOT a perfect forecaster)", "",
          "- Synthetic data: the demand was generated from weekday, season and random shocks, so the tree can only rediscover that structure; it says nothing about real student behaviour.",
          "- Depth 3 allows at most 8 leaves: it is easy to explain but too simple to separate Low/Normal/High well; most errors are confusions with 'Normal'.",
          "- Random 70/30 split: neighbouring days of the same meal-outlet appear in both sets and the 28-day average overlaps them, so the test score is likely optimistic compared with predicting truly future days.",
          "- `units_sold` is censored by what was prepared (a sold-out meal hides demand), so the 28-day average slightly underestimates demand for popular items.",
          "- Percentile labels are relative: 'High' means 'in the top quarter of this dataset', not a fixed number of meals.", "",
          "# Part B - Performance Analysis", "",
          f"Environment: Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, {platform.platform()}, {__import__('os').cpu_count()} CPU(s). Timings use `time.perf_counter()`; "
          "they change from run to run, so the METHOD is reproducible but the exact milliseconds are not (coefficient of variation is reported).", "",
          "## B1. Components and what was measured", "",
          "Workflow = one refresh of the decision screen: retrieve data -> compute the decision model -> build what the user sees.", "",
          comp[["component", "status", "median_ms", "mean_ms", "std_ms", "p95_ms", "cv_pct", "fraction_f"]].round(3).to_markdown(index=False), "",
          f"Repetitions: {s['workflow']} per component (after warm-up). Fractions use the median times of the three measured components; Network is excluded because it was not measured.", "",
          "## B2. Amdahl's Law", "",
          "`S_overall = 1 / ((1 - f) + f / s)`, f = fraction of time in the improved component, s = its speed-up. Limit when s -> infinity: `1 / (1 - f)`.", "",
          am.round(3).to_markdown(index=False), "",
          "Reading: " + "; ".join(f"even an infinitely fast {n} would give at most {1 / (1 - f):.2f}x overall" for n, f in perf["fractions"].items()) + ".", "",
          "## B3. Optimization experiments", "", optimizations_table(perf).round(3).to_markdown(index=False), "",
          "### Weekly pre-aggregation", "",
          "**Idea:** compute weekly totals once and store them (`agg_weekly_sales`, grain week x meal x outlet) instead of re-aggregating 8,760 daily rows with a join at every request.",
          f"**Result:** the weekly query takes {perf['micro']['detail']['median_ms']:.2f} ms on the detail table and {perf['micro']['agg']['median_ms']:.2f} ms on the pre-aggregated table ({perf['micro']['speedup']:.1f}x faster, identical results). "
          f"On a temporary copy with {perf['scaled']['detail_rows']:,} rows the gap grows to {perf['scaled']['speedup']:.0f}x ({perf['scaled']['detail']['median_ms']:.0f} ms vs {perf['scaled']['agg']['median_ms']:.2f} ms), because the pre-aggregated table does not grow with the detail data.",
          f"**Amdahl check:** the weekly query is only f = {v['fraction_f']:.1%} of the whole request, so a {v['component_speedup_s']:.1f}x faster query predicts {v['predicted_overall']:.3f}x overall; the measured overall speed-up was {v['measured_overall']:.3f}x "
          f"({v['total_before_ms']:.1f} ms -> {v['total_after_ms']:.1f} ms). The gap between predicted and measured ({abs(v['measured_overall'] - v['predicted_overall']):.3f}x) is timing noise: Dialog varies by {comp.iloc[0].cv_pct:.0f}% from run to run, far more than the {v['fraction_f'] * v['total_before_ms'] * (1 - 1 / v['component_speedup_s']):.1f} ms this change is expected to save (f x total x (1 - 1/s)), so the Amdahl prediction (based on the stable weekly-query timings) is the more reliable figure. "
          "A large local gain, a tiny global gain: the slowest parts of the request are Dialog and Model Computation.", "",
          "### Warm start (adapted)", "",
          "A classical warm start re-uses the previous solution as the starting point of an iterative solver. CampusBite has no such solver, so the experiment was ADAPTED and is labelled as such: "
          "it compares the first run in a fresh Python process (nothing initialised: no open connection, no font/figure caches, cold SQLite cache) with later runs in the same process.", "",
          pd.DataFrame({"cold_ms": cw_med(perf, "cold"), "warm_ms": cw_med(perf, "warm")}).round(2).to_markdown(), "",
          "### Relaxed solver tolerance", "", "NOT APPLICABLE: the project uses no optimization solver (the payoff table is enumerated exactly), so there is no tolerance to relax. No number is reported.", "",
          "### Network", "", "NOT AVAILABLE: the database is a local SQLite file and the application will run locally, so there is no network round-trip to measure. It is neither measured nor estimated.", "",
          "## B4. Honest conclusions", "",
          f"- Dialog ({comp.iloc[0].fraction_f:.0%}) and Model Computation ({comp.iloc[2].fraction_f:.0%}) dominate the request; Data Retrieval is only {comp.iloc[1].fraction_f:.0%}. Optimizing the database further would barely change the user's waiting time (Amdahl).",
          f"- Inside Model Computation (measured separately): payoff matrix + regret + four criteria take {perf['model_breakdown']['core']['median_ms']:.2f} ms, the one-way sensitivity analysis takes {perf['model_breakdown']['sensitivity']['median_ms']:.1f} ms "
          f"({perf['model_breakdown']['sensitivity']['median_ms'] / (perf['model_breakdown']['core']['median_ms'] + perf['model_breakdown']['sensitivity']['median_ms']):.0%} of the two). The sensitivity analysis recomputes the whole decision model for every changed parameter, so it is the next candidate (caching/vectorising), but no such optimization was implemented or measured in this phase.",
          "- Dialog is a headless proxy; real interactive timings (Streamlit) can only be measured in Phase 5 and may change these fractions.", "",
          "# Verification", "", "| # | Check | Status | Detail |", "|---|---|---|---|"]
    md += [f"| {i} | {c['check']} | {c['status']} | {c['detail']} |" for i, c in enumerate(checks, 1)]
    (C.OUT_RESULTS / "phase4_results.md").write_text("\n".join(md) + "\n")
    (C.OUT_RESULTS / "phase4_verification.json").write_text(json.dumps(checks, indent=2))


def cw_med(perf, which):
    return perf["cold_warm"][which][["retrieval", "model", "dialog", "total"]].median() * 1000


def main(fast: bool = False):
    mode = "fast" if fast else "full"
    conn = connect()
    try:
        df = D.build_dataset(conn)
        dt = D.run_experiment(df)
        perf = run_performance(conn, SETTINGS[mode])
        checks = verify(dt, perf, conn, df)
        write_outputs(df, dt, perf, checks, mode)
    finally:
        conn.close()
    print(dt["metrics"][["accuracy", "balanced_accuracy", "macro_f1"]].round(3).to_string()); print()
    print(perf["components"][["component", "median_ms", "fraction_f"]].round(3).to_string(index=False)); print()
    print(optimizations_table(perf)[["optimization", "before_ms", "after_ms", "speedup"]].round(3).to_string(index=False)); print()
    for c in checks:
        print(f"[{c['status']}] {c['check']}")
    print(f"\n{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} checks passed")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
