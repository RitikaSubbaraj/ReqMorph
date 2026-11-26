"""
make_paper_assets.py
====================
Builds EVERY figure, table and reported number in the IEEE paper directly
from the project's result files. Nothing is typed in by hand, so anyone who
re-runs the experiments and then this script gets the same paper.

Inputs (all in this folder):
    karnataka_tenders.csv          real tender data     -> failure statistics
    randomized_results.json        run_randomized_experiment.py -> Table II
    sensitivity_results.json       run_sensitivity.py   -> Fig. 2, seed stats
    llm_checkpoint_parallel.json   run_llm_parallel.py  -> Table III, Fig. 3,
                                                           McNemar, oracle check
    reqmorph_ranking.py            demo_inputs()        -> Table I

Outputs (written to ./paper/):
    fig_sensitivity.pdf / .png     Fig. 2  gain heatmap
    fig_dealrate.pdf / .png        Fig. 3  deal rate by scenario class
    tables/tab_rank.tex            Table I   Stage-2 ranking example
    tables/tab_det.tex             Table II  solver experiment
    tables/tab_llm.tex             Table III LLM experiment with Wilson CIs
    numbers.tex                    LaTeX macros for every number in the text
    assets_summary.txt             human-readable list of all values

Usage:
    pip install pandas matplotlib
    python make_paper_assets.py
    python make_paper_assets.py llm_checkpoint_parallel.json 50
"""

import json
import math
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9.5, "mathtext.fontset": "stix"})
import numpy as np

from reqmorph_ranking import bound_weights, demo_inputs, rank_negotiated
from reqmorph_real_data import failure_statistics, load_real_tenders
from reqmorph_scenario_gen import classify, generate_scenario_set

OUT = "paper"
TAB = os.path.join(OUT, "tables")
CLASSES = ["feasible_at_ideal", "spec_blocked", "spec_impossible",
           "price_blocked"]
LABELS = {"feasible_at_ideal": "Feasible at ideal",
          "spec_blocked": "Specification-blocked",
          "spec_impossible": "Specification-impossible",
          "price_blocked": "Price-blocked"}
SHORT = {"feasible_at_ideal": "Feasible at ideal",
         "spec_blocked": "Spec.-blocked",
         "spec_impossible": "Spec.-impossible",
         "price_blocked": "Price-blocked"}


# ── Statistics ─────────────────────────────────────────────────────────────

def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes in n trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(k, n, d=1):
    return f"{k / n * 100:.{d}f}" if n else "0"


def ci_str(k, n):
    lo, hi = wilson(k, n)
    return f"{k/n*100:.0f}\\% [{lo*100:.1f}, {hi*100:.1f}]"


def sci_tex(p):
    """1.907e-06 -> '1.9 \\times 10^{-6}'"""
    if p == 0:
        return "0"
    e = math.floor(math.log10(p))
    m = p / 10 ** e
    return f"{m:.1f} \\times 10^{{{e}}}"


# ── Loaders ────────────────────────────────────────────────────────────────

def need(path):
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Run the experiment that produces it first.")
    return path


def load_json(path):
    with open(need(path)) as f:
        return json.load(f)


# ── Main ───────────────────────────────────────────────────────────────────

def main(checkpoint="llm_checkpoint_parallel.json", n_planned=50, seed=42):
    os.makedirs(TAB, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 10, "mathtext.fontset": "stix"})
    M = {}           # every number that appears in the paper
    lines = []       # human-readable summary

    # ── 1. Real tender statistics ──────────────────────────────────────────
    df = load_real_tenders(need("karnataka_tenders.csv"))
    fs = failure_statistics(df)
    goods = df[df["Category"] == "GOODS"]
    goods_fail = goods["Status"].isin(
        ["NO_BIDS_RECIEVED", "RETENDERED", "RECALLED"]).mean() * 100
    M.update({
        "nTenders": f"{fs['total_tenders']:,}".replace(",", "{,}"),
        "noBidPct": f"{fs['no_bids_pct']:.2f}",
        "retenderPct": f"{fs['retendered_pct']:.2f}",
        "recallPct": f"{fs['recalled_pct']:.2f}",
        "failPct": f"{fs['total_failed_pct']:.2f}",
        "failPctShort": f"{fs['total_failed_pct']:.1f}",
        "goodsFailPct": f"{goods_fail:.2f}",
    })
    lines.append(f"Tenders: {fs['total_tenders']}, failed/retried "
                 f"{fs['total_failed_pct']}%, goods {goods_fail:.2f}%")

    # ── 2. Table II: solver experiment ─────────────────────────────────────
    det = load_json("randomized_results.json")
    by = det["by_type"]
    dn = det["n_scenarios"]
    drm = det["overall"]["reqmorph_deals"]
    dbl = det["overall"]["baseline_deals"]
    rows = []
    for k in CLASSES:
        d = by.get(k, {"n": 0, "rm": 0, "bl": 0})
        if d["n"]:
            rows.append(f"{LABELS[k]} & {d['n']} & {pct(d['rm'], d['n'], 0)}\\% "
                        f"& {pct(d['bl'], d['n'], 0)}\\% \\\\")
    tab_det = ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n"
               "Scenario class & $n$ & ReqMorph & Price-only \\\\\n\\midrule\n"
               + "\n".join(rows) +
               "\n\\midrule\n"
               f"Overall & {dn} & \\textbf{{{pct(drm, dn, 0)}\\%}} & "
               f"{pct(dbl, dn, 0)}\\% \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    open(os.path.join(TAB, "tab_det.tex"), "w").write(tab_det)
    sb = by.get("spec_blocked", {"n": 0})
    ctrl = by.get("spec_impossible", {"n": 0})["n"] + \
        by.get("price_blocked", {"n": 0})["n"]
    feas = by.get("feasible_at_ideal", {"n": 0, "rm": 0, "bl": 0})
    ctrl_rm_det = by.get("spec_impossible", {"rm": 0})["rm"] + \
        by.get("price_blocked", {"rm": 0})["rm"]
    M.update({"detSBrm": sb.get("rm", 0), "detFeasN": feas["n"],
              "detFeasBL": feas["bl"], "detCtrlRM": ctrl_rm_det})
    M.update({"detN": dn, "detRM": pct(drm, dn, 0), "detBL": pct(dbl, dn, 0),
              "detRMk": drm, "detBLk": dbl,
              "detGain": f"{(drm - dbl) / dn * 100:.0f}",
              "detSBn": sb["n"], "detCtrlN": ctrl})
    lines.append(f"Solver n={dn}: RM {drm}, BL {dbl}")

    # ── 3. Sensitivity: seed stats + Fig. 2 ───────────────────────────────
    sens = load_json("sensitivity_results.json")
    sv, ps = sens["seed_variance"], sens["parameter_sweep"]
    M.update({"seedCount": len(sv["seeds"]),
              "seedMean": f"{sv['mean_gain_pp']:.1f}",
              "seedSD": f"{sv['sd_gain_pp']:.1f}",
              "seedMin": f"{sv['min_gain_pp']:.0f}",
              "seedMax": f"{sv['max_gain_pp']:.0f}",
              "seedRM": f"{sv['mean_reqmorph_pct']:.1f}",
              "seedBL": f"{sv['mean_baseline_pct']:.1f}",
              "gridMin": f"{ps['min_gain_pp']:.1f}",
              "gridMax": f"{ps['max_gain_pp']:.1f}",
              "gridCells": len(ps["grid"])})
    all_pos = all(v > 0 for v in ps["grid"].values())
    lines.append(f"Seeds: {sv['mean_gain_pp']:.2f} +/- {sv['sd_gain_pp']:.2f}; "
                 f"grid {ps['min_gain_pp']}..{ps['max_gain_pp']}, "
                 f"all positive={all_pos}")

    ceil, floor = ps["ceilings"], ps["floors"]
    G = np.array([[ps["grid"][f"cap{c}_floor{f}"] for f in floor] for c in ceil])
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    im = ax.imshow(G, cmap="Blues", aspect="auto", vmin=0,
                   vmax=max(70, G.max()))
    ax.set_xticks(range(len(floor)))
    ax.set_xticklabels([f"{f:.2f}" for f in floor])
    ax.set_yticks(range(len(ceil)))
    ax.set_yticklabels([f"{c:.2f}" for c in ceil])
    ax.set_xlabel(r"Buyer relaxation floor $\phi$ (fraction of ideal)")
    ax.set_ylabel(r"Supplier ceiling mean $\mu_c$")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G[i, j]:.1f}", ha="center", va="center",
                    fontsize=7, color="white" if G[i, j] > 45 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(
        "Deal-rate gain (pp)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_sensitivity.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ── 4. LLM experiment: Table III, McNemar, oracle, exclusions ──────────
    done = load_json(checkpoint)["done"]
    res = list(done.values())
    n = len(res)
    lb = {k: {"n": 0, "rm": 0, "bl": 0} for k in CLASSES}
    for r in res:
        d = lb[r["kind"]]
        d["n"] += 1
        d["rm"] += int(r["reqmorph_deal"])
        d["bl"] += int(r["baseline_deal"])
    rm = sum(d["rm"] for d in lb.values())
    bl = sum(d["bl"] for d in lb.values())

    rows = []
    for k in CLASSES:
        d = lb[k]
        if d["n"]:
            rows.append(f"{SHORT[k]} & {d['n']} & {ci_str(d['rm'], d['n'])} "
                        f"& {ci_str(d['bl'], d['n'])} \\\\")
    lo_r, hi_r = wilson(rm, n)
    lo_b, hi_b = wilson(bl, n)
    tab_llm = ("\\begin{tabular}{@{}lrcc@{}}\n\\toprule\n"
               "Scenario class & $n$ & ReqMorph & Price-only \\\\\n\\midrule\n"
               + "\n".join(rows) +
               "\n\\midrule\n"
               f"Overall & {n} & \\textbf{{{rm/n*100:.1f}\\%}} "
               f"[{lo_r*100:.1f}, {hi_r*100:.1f}] & "
               f"{bl/n*100:.1f}\\% [{lo_b*100:.1f}, {hi_b*100:.1f}] \\\\\n"
               "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(TAB, "tab_llm.tex"), "w").write(tab_llm)

    # McNemar on paired outcomes
    b = sum(1 for r in res if r["reqmorph_deal"] and not r["baseline_deal"])
    c = sum(1 for r in res if not r["reqmorph_deal"] and r["baseline_deal"])
    p = mcnemar_exact(b, c)

    # Oracle agreement: the oracle says ReqMorph can deal iff the class is
    # feasible_at_ideal or spec_blocked, and price-only iff feasible_at_ideal.
    agree = 0
    for r in res:
        o_rm = r["kind"] in ("feasible_at_ideal", "spec_blocked")
        o_bl = r["kind"] == "feasible_at_ideal"
        agree += int(bool(r["reqmorph_deal"]) == o_rm)
        agree += int(bool(r["baseline_deal"]) == o_bl)
    total_neg = 2 * n
    scen_agree = sum(
        1 for r in res
        if bool(r["reqmorph_deal"]) == (r["kind"] in ("feasible_at_ideal",
                                                       "spec_blocked"))
        and bool(r["baseline_deal"]) == (r["kind"] == "feasible_at_ideal"))
    ag_lo, ag_hi = wilson(scen_agree, n)

    # Exclusions: planned scenarios that are missing from the checkpoint
    planned = generate_scenario_set(df, n=n_planned, seed=seed)
    pk = {nm: classify(s, e) for nm, s, e in planned}
    excluded = [nm for nm in pk if nm not in done]
    ex = Counter(pk[x] for x in excluded)
    plan = Counter(pk.values())
    sb_ex = ex.get("spec_blocked", 0)
    worst_k, worst_n = lb["spec_blocked"]["rm"], lb["spec_blocked"]["n"] + sb_ex

    ex_parts = [f"{v} {LABELS[k].lower()}" for k, v in ex.items() if v]
    M.update({
        "llmPlanned": n_planned, "llmN": n, "llmExcl": len(excluded),
        "llmRMk": rm, "llmBLk": bl,
        "llmRM": f"{rm/n*100:.1f}", "llmBL": f"{bl/n*100:.1f}",
        "llmGain": f"{(rm - bl) / n * 100:.1f}",
        "llmSBn": lb["spec_blocked"]["n"], "llmSBrm": lb["spec_blocked"]["rm"],
        "llmSBbl": lb["spec_blocked"]["bl"],
        "mcB": b, "mcC": c, "pval": sci_tex(p),
        "oracleAgree": agree, "oracleTotal": total_neg,
        "oracleScen": scen_agree,
        "oracleLo": f"{ag_lo*100:.1f}", "oracleHi": f"{ag_hi*100:.1f}",
        "worstK": worst_k, "worstN": worst_n,
        "worstPct": f"{worst_k / worst_n * 100:.0f}" if worst_n else "0",
        "exclList": (" and ".join(ex_parts) if len(ex_parts) <= 2 else
                     ", ".join(ex_parts[:-1]) + " and " + ex_parts[-1])
                    if ex_parts else "none",
    })
    # Exclusion sentence (data-dependent wording)
    rate_parts = [f"{ex[k]/plan[k]*100:.0f}\\% of planned "
                  f"{LABELS[k].lower()} scenarios"
                  for k in CLASSES if ex.get(k)]
    untouched = [LABELS[k].lower() for k in CLASSES
                 if plan.get(k) and not ex.get(k)]
    sent = (f"The {len(excluded)} excluded scenarios comprise "
            f"{M['exclList']} cases"
            + (f", equal to {' and '.join(rate_parts)}" if rate_parts else "")
            + (f"; no {' or '.join(untouched)} scenario was excluded"
               if untouched else "") + ".")
    M["exclSentence"] = sent

    # Extra counts used in the Discussion evidence
    ctrl_n = lb["spec_impossible"]["n"] + lb["price_blocked"]["n"]
    ctrl_rm = lb["spec_impossible"]["rm"] + lb["price_blocked"]["rm"]
    ctrl_bl = lb["spec_impossible"]["bl"] + lb["price_blocked"]["bl"]
    M.update({"llmCtrlN": ctrl_n, "llmCtrlRM": ctrl_rm, "llmCtrlBL": ctrl_bl,
              "llmFeasN": lb["feasible_at_ideal"]["n"],
              "llmFeasRM": lb["feasible_at_ideal"]["rm"],
              "llmFeasBL": lb["feasible_at_ideal"]["bl"],
              "llmSBci": f"{wilson(lb['spec_blocked']['rm'], lb['spec_blocked']['n'])[0]*100:.1f}"})

    # Natural-language forms so the text reads well for any result
    def all_or(k, n_):
        return f"all {n_}" if k == n_ and n_ > 0 else f"{k} of the {n_}"
    def none_or(k):
        return "none" if k == 0 else str(k)
    M["llmSBrmText"] = all_or(lb["spec_blocked"]["rm"], lb["spec_blocked"]["n"])
    M["llmSBblText"] = none_or(lb["spec_blocked"]["bl"])
    M["mcCText"] = none_or(c)
    M["mcCScen"] = ("no scenarios" if c == 0 else
                    "1 scenario" if c == 1 else f"{c} scenarios")
    M["oracleScenText"] = (f"all {n}" if scen_agree == n
                           else f"{scen_agree} of {n}")
    M["oracleNegText"] = (f"all {total_neg}" if agree == total_neg
                          else f"{agree} of {total_neg}")
    lines += [f"LLM n={n}/{n_planned}: RM {rm}, BL {bl}",
              f"McNemar b={b} c={c} p={p:.3e}",
              f"Oracle agreement {agree}/{total_neg} negotiations, "
              f"{scen_agree}/{n} scenarios",
              f"Excluded {len(excluded)}: {dict(ex)} (planned {dict(plan)})",
              f"Worst case spec_blocked: {worst_k}/{worst_n}"]

    # ── 5. Fig. 3: deal rate by class, both experiments ───────────────────
    def rates(src, key):
        return [src[k][key] / src[k]["n"] * 100 if src.get(k, {}).get("n")
                else 0 for k in CLASSES]
    x = np.arange(len(CLASSES))
    w = 0.2
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    ax.bar(x - 1.5 * w, rates(by, "rm"), w, color="#1f4e79",
           label=f"ReqMorph (solver, n={dn})")
    ax.bar(x - 0.5 * w, rates(by, "bl"), w, color="#9dc3e6",
           label=f"Price-only (solver, n={dn})")
    ax.bar(x + 0.5 * w, rates(lb, "rm"), w, color="#7f3f00", hatch="//",
           edgecolor="white", linewidth=0, label=f"ReqMorph (LLM, n={n})")
    ax.bar(x + 1.5 * w, rates(lb, "bl"), w, color="#f4b183", hatch="//",
           edgecolor="white", linewidth=0, label=f"Price-only (LLM, n={n})")
    ax.set_xticks(x)
    ax.set_xticklabels(["Feasible\nat ideal", "Spec-\nblocked",
                        "Spec-\nimpossible", "Price-\nblocked"])
    ax.set_ylabel("Deal rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=2, fontsize=6.3, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_dealrate.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ── 6. Table I: Stage-2 ranking example ───────────────────────────────
    schema, results, raw = demo_inputs()
    bw = bound_weights(raw, price_cap=0.40)
    ranked = rank_negotiated(results, schema, raw)
    rows = []
    for r in sorted(ranked, key=lambda z: (z.disqualified, z.rank)):
        orig = next(x for x in results if x.scenario_name == r.supplier_name)
        name = r.supplier_name.replace("Supplier", "")
        q = orig.final_requirement["quality_grade"]
        d = orig.final_requirement["delivery_days"]
        if r.disqualified:
            rows.append(f"{name} & {orig.final_price:.0f} & {q:.0f} & {d:.0f} "
                        f"& -- & excluded \\\\")
        else:
            rows.append(f"{name} & {orig.final_price:.0f} & {q:.0f} & {d:.0f} "
                        f"& {r.topsis_score:.3f} & {r.rank} \\\\")
    tab_rank = ("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
                "Supplier & Price & Quality & Delivery (d) & Score & Rank \\\\\n"
                "\\midrule\n" + "\n".join(rows) +
                "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(TAB, "tab_rank.tex"), "w").write(tab_rank)
    M.update({"rawPriceW": f"{raw['price']:.2f}",
              "capPriceW": f"{bw['price']:.2f}"})
    lines.append("Ranking: " + ", ".join(
        f"{r.supplier_name}={'DQ' if r.disqualified else r.topsis_score}"
        for r in ranked))

    # ── 7. numbers.tex + summary ──────────────────────────────────────────
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write("% Auto-generated by make_paper_assets.py - do not edit.\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    with open(os.path.join(OUT, "assets_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("=" * 70)
    print("  Paper assets generated from result files")
    print("=" * 70)
    for ln in lines:
        print("  " + ln)
    print(f"\n  Written to ./{OUT}/  (figures, tables/, numbers.tex)")
    print("=" * 70)


if __name__ == "__main__":
    ck = sys.argv[1] if len(sys.argv) > 1 else "llm_checkpoint_parallel.json"
    npl = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    main(ck, npl)
