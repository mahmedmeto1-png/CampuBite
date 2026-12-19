"""Phase 3: decision model, decision criteria, sensitivity and management recommendation.
Run:  python run_phase3.py     (needs the database from run_phase1.py for the observed-data comparison and replay)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.db import connect
from src.decision_model.payoff import (DecisionParameters, payoff_matrix, payoff_breakdown, critical_ratio, newsvendor_scenario)
from src.decision_model import demand_profile as DP
from src.decision_analysis import criteria as K, sensitivity as S, charts as CH
from src.decision_analysis.recommendation import build_recommendation, recommendation_markdown


def compute(params: DecisionParameters | None = None, conn=None) -> dict:
    """Everything Phase 3 produces, as one dict (reused by the Phase 5 application)."""
    p = params or DecisionParameters.from_config()
    p.validate()
    pay = payoff_matrix(p)
    reg = K.regret_matrix(pay)
    results = K.run_all_criteria(pay, p.probability_series)
    out = {"params": p, "payoff": pay, "regret": reg, "breakdown": payoff_breakdown(p), "results": results,
           "comparison": K.compare(results), "differences": K.explain_differences(results, pay),
           "expected_regret": K.expected_regret(pay, p.probability_series), "evpi": K.evpi(pay, p.probability_series),
           "critical": critical_ratio(p), "newsvendor": newsvendor_scenario(p)}
    out["one_way"] = S.one_way(p)
    out["break_even"] = S.break_even(p)
    out["grid"] = S.probability_grid(p)
    out["sens"] = S.summarise(p, out["one_way"], out["grid"])
    daily = None
    if conn is not None:
        daily = DP.daily_demand(conn)
        out["daily"] = daily
        out["replay"] = DP.historical_replay(daily, p)
        out["empirical_probs"] = DP.empirical_frequencies(daily, p)
        out["observed_economics"] = DP.observed_unit_economics(conn)
        emp_params = p.with_changes(probabilities=out["empirical_probs"].to_dict())
        out["empirical_emv"] = K.emv(pay, emp_params.probability_series)
    out["recommendation"] = build_recommendation(p, pay, results, out["sens"], out.get("replay"), out.get("empirical_probs"),
                                                 out.get("empirical_emv"))
    return out


def verify(r: dict) -> list[dict]:
    p, pay, reg = r["params"], r["payoff"], r["regret"]
    checks = []
    add = lambda n, ok, d="": checks.append({"check": n, "status": "PASS" if ok else "FAIL", "detail": d})

    # payoff recomputed cell by cell with an independent loop
    ok = True
    for q in p.alternatives:
        for name, d in p.scenarios.items():
            sold = min(q, d)
            exp = p.selling_price * sold - p.preparation_cost * q - p.waste_cost * max(q - d, 0) - p.lost_sales_penalty * max(d - q, 0)
            ok &= abs(pay.loc[q, name] - exp) < 1e-9
    add("Payoff matrix equals the formula recomputed cell by cell", ok, f"{pay.size} cells")
    b = r["breakdown"]
    add("Payoff breakdown terms add up to each payoff", np.allclose(b.revenue - b.preparation_cost - b.waste_cost - b.lost_sales_penalty, b.payoff))
    add("Probabilities valid and sum to 1", abs(p.probability_series.sum() - 1) < 1e-9, json.dumps(p.probabilities))
    add("Regret matrix: no negatives, every demand column has a zero", (reg >= -1e-9).all().all() and (reg.min(axis=0).abs() < 1e-9).all())
    res = r["results"]
    add("Maximin = argmax of row minimum", res["Maximin"].selected == int(pay.min(axis=1).idxmax()))
    add("Maximax = argmax of row maximum", res["Maximax"].selected == int(pay.max(axis=1).idxmax()))
    add("Minimax Regret = argmin of row maximum regret", res["Minimax Regret"].selected == int(reg.max(axis=1).idxmin()))
    expected_idx = int(pay.index[int(np.argmax(pay.to_numpy() @ p.probability_series.to_numpy()))])
    add("EMV = argmax of probability-weighted payoff", res["EMV"].selected == expected_idx)
    add("EMV + expected regret = expected payoff under perfect information (every alternative)",
        np.allclose(res["EMV"].scores + r["expected_regret"], (pay.max(axis=0) * p.probability_series).sum()))
    add("EVPI equals the smallest expected regret", abs(r["evpi"] - r["expected_regret"].min()) < 1e-9, f"{r['evpi']:,.2f} EGP")
    if r["newsvendor"] in p.alternatives:
        add("Newsvendor critical-ratio cross-check agrees with the EMV choice", r["newsvendor"] == res["EMV"].selected,
            f"critical ratio {r['critical']['critical_ratio']:.3f} -> {r['newsvendor']} meals")
    rec = r["recommendation"]
    add("Recommendation is built from the primary criterion's result", rec["selected_quantity"] == res[rec["primary_criterion"]].selected)
    add("Recommendation text mentions the selected quantity", str(rec["selected_quantity"]) in rec["explanation"])
    base_row = r["one_way"][r["one_way"].change_pct == 0]
    add("Sensitivity base case equals the main result", (base_row["EMV_choice"] == res["EMV"].selected).all())
    if r.get("grid") is not None:
        add("Probability grid covers valid probability triples", np.allclose(r["grid"].filter(like="p_").sum(axis=1), 1.0) and (r["grid"].filter(like="p_") >= -1e-9).all().all(),
            f"{len(r['grid'])} points")
    if "replay" in r:
        d = r["daily"]["demand"].to_numpy(dtype=float)
        manual = {q: float(np.mean(p.selling_price * np.minimum(q, d) - p.preparation_cost * q - p.waste_cost * np.maximum(q - d, 0)
                                   - p.lost_sales_penalty * np.maximum(d - q, 0))) for q in p.alternatives}
        add("Historical replay equals an independent recomputation", all(abs(manual[q] - r["replay"].loc[q, "mean_daily_payoff"]) < 1e-6 for q in manual))
    return checks


def write_outputs(r: dict, checks: list[dict]):
    p, pay, reg, res, rec = r["params"], r["payoff"], r["regret"], r["results"], r["recommendation"]
    C.OUT_TABLES.mkdir(parents=True, exist_ok=True); C.OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    t = lambda name, df, idx=False: df.to_csv(C.OUT_TABLES / f"p3_{name}.csv", index=idx)
    t("payoff_matrix", pay, True); t("regret_matrix", reg, True); t("payoff_breakdown", r["breakdown"])
    t("criteria_comparison", r["comparison"])
    scores = pd.DataFrame({n: x.scores for n, x in res.items()}); scores["expected_regret"] = r["expected_regret"]
    t("criteria_scores", scores, True)
    t("sensitivity_one_way", r["one_way"]); t("sensitivity_break_even", r["break_even"])
    if r["grid"] is not None:
        t("sensitivity_probability_grid", r["grid"])
    if "replay" in r:
        t("historical_replay", r["replay"], True)
        t("emv_documented_vs_observed_probabilities", pd.DataFrame({"emv_documented_probabilities": res["EMV"].scores,
                                                                    "emv_observed_frequencies": r["empirical_emv"].scores}), True)
    t("recommendation_support", rec["supporting_table"])
    json_rec = {k: v for k, v in rec.items() if k != "supporting_table"}
    (C.OUT_RESULTS / "phase3_recommendation.json").write_text(json.dumps(json_rec, indent=2, default=str))
    (C.OUT_RESULTS / "phase3_management_recommendation.md").write_text(recommendation_markdown(rec))

    CH.payoff_heatmap(pay, p); CH.regret_heatmap(reg, p); CH.criteria_panels(pay, res); CH.emv_contributions(pay, p)
    CH.sensitivity_lines(p)
    if r["grid"] is not None:
        CH.probability_map(r["grid"], p)
    if "replay" in r:
        CH.replay_chart(r["replay"], rec["selected_quantity"])

    cr = r["critical"]; f = lambda x: f"{x:,.2f}"
    md = ["# Phase 3 Results - Decision Modeling and Decision Criteria", "",
          f"**{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} verification checks passed**", "",
          "## 1. Inputs: assumptions vs observed facts", "",
          "| Parameter | Value used | Nature |", "|---|---|---|",
          f"| Alternatives (meals/day) | {', '.join(map(str, p.alternatives))} | given by the brief |",
          *[f"| Demand condition: {n} | {d} meals/day | ASSUMPTION (calibrated on simulated daily demand in Phase 1) |" for n, d in p.scenarios.items()],
          *[f"| Probability: {n} | {p.probabilities[n]:.2f} | ASSUMPTION (subjective, sums to {sum(p.probabilities.values()):.2f}) |" for n in p.scenario_names],
          f"| Selling price / meal | {p.selling_price:g} EGP | ASSUMPTION |", f"| Preparation cost / meal | {p.preparation_cost:g} EGP | ASSUMPTION |",
          f"| Waste cost / unsold meal | {p.waste_cost:g} EGP | ASSUMPTION |", f"| Lost-sales penalty / unmet meal | {p.lost_sales_penalty:g} EGP | ASSUMPTION |", ""]
    if "observed_economics" in r:
        oe, ep, dly = r["observed_economics"], r["empirical_probs"], r["daily"]
        md += ["**Observed in the simulated database (for comparison; still simulated, not real-world facts):**", "",
               f"- Average realised selling price per meal sold: {oe['avg_selling_price']:.2f} EGP (assumed {p.selling_price:g}).",
               f"- Average standard preparation cost per meal prepared: {oe['avg_prep_cost']:.2f} EGP (assumed {p.preparation_cost:g}).",
               f"- Daily demand over {len(dly)} days: mean {dly.demand.mean():.1f}, median {dly.demand.median():.0f}, min {dly.demand.min()}, max {dly.demand.max()} meals.",
               "- Share of days nearest to each demand condition: " + ", ".join(f"{n} {v:.1%}" for n, v in ep.items())
               + " (assumed: " + ", ".join(f"{n} {p.probabilities[n]:.0%}" for n in ep.index) + ").", ""]
    md += ["## 2. Payoff formula", "",
           "`Payoff(Q, D) = price x min(Q, D) - preparation_cost x Q - waste_cost x max(Q - D, 0) - lost_sales_penalty x max(D - Q, 0)`", "",
           "Q = meals prepared, D = meals demanded. Revenue only comes from meals actually sold; every prepared meal costs money; each unsold "
           "meal adds a disposal cost; each unmet meal adds a goodwill penalty. The margin lost on unmet demand is not subtracted (it was never earned) but appears in the regret matrix.", "",
           "### How each cell is built", "", r["breakdown"].round(0).to_markdown(index=False), "",
           "## 3. Payoff matrix (EGP per day)", "", pay.round(0).to_markdown(), "",
           "## 4. Regret matrix (EGP per day)", "", reg.round(0).to_markdown(), "",
           "## 5. Decision criteria", ""]
    for x in res.values():
        md += [f"### {x.name}", f"- **Meaning:** {x.meaning}", f"- **Attitude:** {x.attitude}", f"- **Selected:** {x.selected} meals ({x.score_label}: {f(x.best_score)})",
               f"- **Why:** {x.explanation}", ""]
    md += ["### EMV table", "", pd.DataFrame({"probability": p.probability_series}).T.round(2).to_markdown(), "",
           pd.DataFrame({"EMV": res["EMV"].scores, "expected_regret": r["expected_regret"]}).round(2).to_markdown(), "",
           f"Expected value of perfect information (EVPI) = {f(r['evpi'])} EGP/day, equal to the smallest expected regret. "
           f"Newsvendor cross-check: underage cost {cr['underage_cost']:g}, overage cost {cr['overage_cost']:g}, critical ratio {cr['critical_ratio']:.3f} -> "
           f"smallest demand level reaching that cumulative probability = {r['newsvendor']} meals.", "",
           "## 6. Comparison of criteria", "", r["comparison"].to_markdown(index=False), "", r["differences"], ""]
    if "replay" in r:
        both = pd.DataFrame({"EMV (documented probabilities)": res["EMV"].scores, "EMV (observed day-frequencies)": r["empirical_emv"].scores}).round(0)
        md += ["## 7. Checks against the simulated history", "",
               "### 7a. EMV with documented vs observed probabilities", "",
               "Observed frequencies = share of simulated days whose total demand is nearest to each demand condition (a coarse mapping). "
               f"Documented probabilities select **{res['EMV'].selected}** meals; observed frequencies select **{r['empirical_emv'].selected}** meals.", "",
               both.to_markdown(), "", "### 7b. Historical replay", "",
               "Payoff if the same quantity had been prepared on every one of the simulated days, using each day's actual demand:", "",
               r["replay"].round(1).to_markdown(), ""]
    md += ["## 8. Sensitivity analysis", "", f"One-way: {r['sens']['one_way_same_choice']} of {r['sens']['one_way_cases']} changes of +/-10..30% keep the EMV choice "
           f"({r['sens']['one_way_stability']:.0%}).", "", "### EMV choice when one parameter changes", "",
           r["one_way"].pivot(index="parameter", columns="change_pct", values="EMV_choice").to_markdown(), "",
           "### Break-even (first % change that flips the EMV choice)", "", r["break_even"].to_markdown(index=False), ""]
    if r["grid"] is not None:
        md += ["### Probability combinations (step 0.05)", "", f"Share of {r['sens']['grid_points']} probability combinations won by each alternative: "
               + ", ".join(f"{q}: {v:.0%}" for q, v in r["sens"]["grid_share_by_alternative"].items()) + ".", ""]
    md += ["## 9. Management recommendation", "", recommendation_markdown(rec).split("\n", 2)[2], "",
           "## 10. Verification", "", "| # | Check | Status | Detail |", "|---|---|---|---|"]
    md += [f"| {i} | {c['check']} | {c['status']} | {c['detail']} |" for i, c in enumerate(checks, 1)]
    (C.OUT_RESULTS / "phase3_results.md").write_text("\n".join(md) + "\n")
    (C.OUT_RESULTS / "phase3_verification.json").write_text(json.dumps(checks, indent=2))


def main():
    conn = connect()
    try:
        r = compute(conn=conn)
    finally:
        conn.close()
    checks = verify(r)
    write_outputs(r, checks)
    print(r["payoff"].round(0).to_string()); print(); print(r["regret"].round(0).to_string()); print()
    print(r["comparison"][["criterion", "selected_meals", "score"]].to_string(index=False)); print()
    print(r["recommendation"]["explanation"]); print()
    for c in checks:
        print(f"[{c['status']}] {c['check']}")
    print(f"\n{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} checks passed")


if __name__ == "__main__":
    main()
