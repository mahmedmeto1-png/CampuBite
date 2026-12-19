"""Phase 2: SQL analysis + OLAP + data quality, followed by self-verification.
Run:  python run_phase2.py      (requires the database from `python run_phase1.py`)
"""
from __future__ import annotations

import json
import sqlite3

from src import config as C
from src.db import connect
from src.sql_analysis import run_queries
from src.olap import olap_ops
from src.data_quality import dq


def verify(sql, ops, dqr, conn) -> list[dict]:
    checks = []
    add = lambda name, ok, detail="": checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    total_rev = conn.execute("SELECT SUM(revenue) FROM fact_sales").fetchone()[0]

    add("All 12 SQL queries executed and returned rows", len(sql) == 12 and all(q["rows"] > 0 for q in sql),
        f"{len(sql)} queries, rows: {[q['rows'] for q in sql]}")
    byname = {q["name"]: q["df"] for q in sql}
    add("Q1 revenue by meal reconciles to fact_sales total", abs(byname["q01_revenue_by_meal"].total_revenue.sum() - total_rev) < 8,
        f"sum of rounded meal revenues vs {total_rev:,.2f}")
    add("Q7 daily summary total = fact_sales total", abs(byname["q07_daily_revenue_summary"].total_revenue.iloc[0] - total_rev) < 1)
    add("Q5 raw rows - distinct orders = duplicates found by data quality",
        int(byname["q05_orders_by_supplier"].raw_rows.sum() - byname["q05_orders_by_supplier"].distinct_orders.sum())
        == int(dqr["summary"].set_index("defect_type").loc["duplicate_order_id", "rows_affected"]))

    add("At least 3 OLAP operations executed (4: roll-up, drill-down, slice, dice)", len(ops) == 4,
        ", ".join(o["operation"] for o in ops))
    lv = ops[0]["tables"]["rollup_levels"]
    add("Roll-up: revenue identical at every hierarchy level", lv.total_revenue.nunique() == 1 and abs(lv.total_revenue.iloc[0] - total_rev) < 0.01)
    d = ops[1]["tables"]
    add("Drill-down: category level reconciles; detail levels are subsets",
        abs(d["drill_1_category"].revenue.sum() - total_rev) < 5 and d["drill_2_meals_in_top_category"].revenue.sum() <= total_rev)
    add("Slice returns the exam-period layer (64 days) for 8 meals x 3 outlets",
        ops[2]["tables"]["slice_exam_meal_outlet"].shape == (8, 4))
    add("Dice sub-cube is a proper subset of the cube", 0 < ops[3]["sub_revenue"] < total_rev)

    s = dqr["summary"]
    add("All 6 defect categories checked (9 defect types)", s.category.nunique() == 6 and len(s) == 9)
    add("Every category has at least one detected defect", (dqr["categories"].rows_affected > 0).all(),
        json.dumps(dict(zip(dqr["categories"].category, dqr["categories"].rows_affected))))
    ev = dqr["evaluation"]
    add("Detector matches ground-truth log (precision = recall = 1.0 for every type)",
        bool((ev.precision == 1.0).all() and (ev.recall == 1.0).all()), "synthetic defects are cleanly separable")
    add("Raw data preserved (raw_orders SHA-256 identical before/after cleaning)", dqr["raw_hash_before"] == dqr["raw_hash_after"])
    add("raw_orders still has all rows and its defects", conn.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0] == dqr["raw_rows"] == 2120)
    di = dqr["impact_detail"]
    add("Spend bridge reconciles: -duplicates + negative-qty correction + zero-price imputation = clean - raw",
        abs(di["bridge_gap"]) < 1e-6 and abs(di["neg_difference"] - 2 * abs(di["neg_original"])) < 1e-6,
        f"neg original {di['neg_original']:,.2f}, corrected {di['neg_corrected']:,.2f}, difference {di['neg_difference']:,.2f}")
    add("clean + rejected = raw rows", len(dqr["clean"]) + len(dqr["rejected"]) == dqr["raw_rows"],
        f"{len(dqr['clean'])} + {len(dqr['rejected'])}")
    add("Residual defects in clean_orders are all zero", all(v == 0 for v in dqr["residual"].values()), json.dumps(dqr["residual"]))
    try:  # the clean table's constraints are real: a bad row must be refused
        conn.execute("SAVEPOINT t")
        conn.execute("INSERT INTO clean_orders (row_id,order_id,order_date,delivery_date,ingredient_id,supplier_id,supplier_name,quantity,uom,unit_price) "
                     "VALUES (99999,'X','2025-01-02','2025-01-01',1,1,'x',-1,'kg',0)")
        rejected = False
    except sqlite3.IntegrityError:
        rejected = True
    finally:
        conn.execute("ROLLBACK TO t"); conn.execute("RELEASE t")
    add("clean_orders constraints refuse an invalid row", rejected)
    return checks


def write_results(sql, ops, checks):
    md = ["# Phase 2 Results", "", f"**{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} verification checks passed**", "",
          "## Verification", "", "| # | Check | Status | Detail |", "|---|---|---|---|"]
    md += [f"| {i} | {c['check']} | {c['status']} | {c['detail']} |" for i, c in enumerate(checks, 1)]
    md += ["", "## SQL analysis (queries in `src/sql_analysis/queries.sql`)", ""]
    for q in sql:
        md += [f"### {q['name']}: {q['question']}", f"*Concepts: {q['concepts']}*", "", f"**Insight:** {q['insight']}", "",
               q["df"].head(10).to_markdown(index=False), ""]
    md += ["## OLAP analysis", ""]
    for o in ops:
        md += [f"### {o['operation']}", f"- **Purpose:** {o['purpose']}", f"- **Dimensions:** {o['dimensions']}",
               f"- **Measures:** {o['measures']}", f"- **Insight:** {o['insight']}", ""]
        for name, df in o["tables"].items():
            md += [f"*{name}*", "", df.to_markdown(index=False), ""]
    (C.OUT_RESULTS / "phase2_results.md").write_text("\n".join(md))
    (C.OUT_RESULTS / "phase2_verification.json").write_text(json.dumps(checks, indent=2))


def main():
    conn = connect()
    try:
        print("SQL analysis ...");   sql = run_queries.run_all(conn)
        print("OLAP operations ...");  ops = olap_ops.run_all(conn)
        print("Data quality ...");   dqr = dq.run_all(conn)
        checks = verify(sql, ops, dqr, conn)
        write_results(sql, ops, checks)
    finally:
        conn.close()
    for c in checks:
        print(f"[{c['status']}] {c['check']}")
    print(f"\n{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} checks passed")


if __name__ == "__main__":
    main()
