"""
Paper tables, figures and numbers from the FINAL experiment set (round 2).

Only the runs of build_queue.final_jobs() (1914 of the frozen set + 18 of FSh) are read (via analyze_final.load),
so every number in the revised manuscript and Supplementary comes from one
protocol: specimen-disjoint client validation, frozen FedAgain (E*D on float
tensors + trust EMA 0.5; lambda = 0 and 0.5), 5 seeds on the clinical sets and
3 on the real federations / supplementary blocks. Nothing here selects anything;
the hypothesis tests are those of analyze_final.py (pre-specified).

  FEDAGAIN_RESULTS_DIR=results_v2 python analysis/paper_final.py
  -> <results>/analysis/final/paper/{numbers.json, *.tex}
  -> results_v2/analysis/final/paper/figures/*.png
"""
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_final as AF  # noqa: E402

# Name of the image-corruption model in table rows: the endoscopy-specific
# corruptions since 2026-12-09 (CORRUPTION_LIBRARY="endoscopy"); set
# FEDAGAIN_CORR_LABEL="ImageNet-C" to label the archived runs (results_v2_imagenetc).
CORR = os.environ.get("FEDAGAIN_CORR_LABEL", "Endoscopic corr.")
from _datasets import RESULTS, SRCPAPER_RESULTS, SRCPAPER_SUPP  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Outside the private development tree (e.g. the public reproduction package)
# the manuscript image folders do not exist: figures go next to the tables.
if not os.path.isdir(SRCPAPER_RESULTS):
    SRCPAPER_RESULTS = SRCPAPER_SUPP = os.path.join(RESULTS, "analysis", "final", "paper", "figures")
    os.makedirs(SRCPAPER_RESULTS, exist_ok=True)

FA, FA5, OR = AF.FA, AF.FA5, "FedAvgOracle"
BASE = AF.BASELINES
CLIN = AF.CLINICAL
OUT = os.path.join(RESULTS, "analysis", "final", "paper")
NAME = {"Scaffold": "SCAFFOLD", FA: "FedAgain", FA5: r"FedAgain$_{\lambda=0.5}$",
        OR: "Oracle (benign only)"}
DS = {"DAUDON_MIX": "Daudon-MIX (A)", "JONATHAN_MIX": "Jonathan-MIX (B)", "MYSTONE": "MyStone (C)",
      "KIDNEY_MULTISITE": "Three-site", "FED_ISIC2019": "Fed-ISIC2019"}
MAIN_PH = {"F1", "F2", "F3", "F4", "F5", "F6"}
NUM = {}


def nm(m):
    return NAME.get(m, m)


def ms(v, nd=1):
    v = list(v)
    if not v:
        return "--"
    sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
    return f"{np.mean(v):.{nd}f}\\,$\\pm$\\,{sd:.{nd}f}"


def pholm(t, cell, ref, n_exp):
    """Two-sided paired Wilcoxon of ref vs each baseline, Holm over the 10."""
    ps, names = [], []
    for b in BASE:
        if ref in t[cell] and b in t[cell]:
            _, x, y = AF.paired(t[cell][ref], t[cell][b])
            if len(x) == n_exp:
                d = x - y
                ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
                names.append(b)
    return dict(zip(names, AF.holm(ps))) if ps else {}


def write(name, text):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)


def bold_best(vals, methods, exclude=(OR,)):
    best = max((np.mean(vals[m]) for m in methods if m not in exclude and vals.get(m)), default=None)
    return {m: (vals.get(m) and m not in exclude and abs(np.mean(vals[m]) - best) < 1e-9) for m in methods}


# ------------------------------------------------------------------ tables
def tab_summary(t):
    rows = [("Clinical (A, B, C)", "clean", 0.0, "None"),
            ("Clinical (A, B, C)", "label_flip", 0.3, "Label flip, $\\rho=0.3$"),
            ("Clinical (A, B, C)", "label_flip", 0.5, "Label flip, $\\rho=0.5$"),
            ("Clinical (A, B, C)", "label_flip", 0.6, "Label flip, $\\rho=0.6$"),
            ("Clinical (A, B, C)", "sev3", 0.3, f"{CORR} s3, $\\rho=0.3$"),
            ("Clinical (A, B, C)", "sev3", 0.6, f"{CORR} s3, $\\rho=0.6$"),
            ("Clinical (A, B, C)", "sev5", 0.3, f"{CORR} s5, $\\rho=0.3$"),
            ("Clinical (A, B, C)", "sev5", 0.6, f"{CORR} s5, $\\rho=0.6$"),
            ("Three-site", "clean", 0.0, "None"),
            ("Three-site", "label_flip", 0.3, "Label flip, $\\rho=0.3$"),
            ("Three-site", "label_flip", 0.6, "Label flip, $\\rho=0.6$"),
            ("Fed-ISIC2019", "clean", 0.0, "None"),
            ("Fed-ISIC2019", "label_flip", 0.34, "Label flip, $\\rho=0.34$"),
            ("Fed-ISIC2019", "label_flip", 0.5, "Label flip, $\\rho=0.5$")]
    grp = {"Clinical (A, B, C)": "clinical", "Three-site": "KIDNEY_MULTISITE", "Fed-ISIC2019": "FED_ISIC2019"}
    L = []
    last = None
    for g, a, r, lab in rows:
        cell = (grp[g], a, r)
        c = t[cell]
        n_exp = AF.expected_units(cell[0])
        mean = {m: np.mean(list(c[m].values())) for m in c}
        best = max(BASE, key=lambda b: mean[b])
        rank = 1 + sum(mean[b] > mean[FA] for b in BASE)
        sig = ""
        if cell[0] == "clinical":
            p = pholm(t, cell, FA, n_exp).get(best)
            sig = "" if p is None else ("$^{*}$" if p < 0.05 else "")
            if mean[FA] > mean[best]:
                pb = {b: pholm(t, cell, FA, n_exp)[b] for b in BASE}
                sig = "$^{*}$" if pb[best] < 0.05 else ""
        orc = f"{mean[OR]:.1f}" if OR in mean else "--"
        if g != last:
            if last is not None:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{g}}}, {n_exp} units}}\\\\")
            last = g
        fa = f"\\textbf{{{mean[FA]:.1f}}}" if rank == 1 else f"{mean[FA]:.1f}"
        L.append(f"\\quad {lab} & {fa} & {rank}/11 & {mean[FA5]:.1f} & {nm(best)} {mean[best]:.1f}{sig} & "
                 f"{mean['FedAvg']:.1f} & {orc} \\\\")
        NUM[f"sum_{cell[0]}_{a}_{r}"] = dict(fa=mean[FA], fa5=mean[FA5], best=best, best_v=mean[best],
                                            fedavg=mean["FedAvg"], rank=rank,
                                            oracle=mean.get(OR))
    write("tab_summary.tex", "\n".join(L) + "\n")


def tab_labelflip(t):
    rhos = [0.0, 0.3, 0.5, 0.6]
    cells = [("clinical", "clean" if r == 0 else "label_flip", r) for r in rhos]
    n_exp = AF.expected_units("clinical")
    # H1 statistics (one-sided, Holm), exactly as pre-specified
    c6 = t[cells[-1]]
    res = []
    for b in BASE:
        _, x, y = AF.paired(c6[FA], c6[b])
        d = x - y
        res.append((b, d.mean(), int((d > 0).sum()), wilcoxon(d, alternative="greater").pvalue))
    adj = dict(zip(BASE, AF.holm([r[3] for r in res])))
    h1 = {b: dict(diff=mu, wins=w, p=p, p_holm=adj[b]) for b, mu, w, p in res}
    NUM["H1"] = h1
    methods = BASE + [FA, FA5, OR]
    best = [bold_best({m: list(t[c].get(m, {}).values()) for m in methods}, methods) for c in cells]
    L = []
    for m in methods:
        if m == FA:
            L.append("\\midrule")
        if m == OR:
            L.append("\\midrule")
        row = [nm(m)]
        for c, bb in zip(cells, best):
            v = list(t[c].get(m, {}).values())
            s = ms(v) if v else "--"
            row.append(f"\\textbf{{{s}}}" if bb.get(m) else s)
        if m in h1:
            row += [f"{h1[m]['diff']:+.1f}", f"{h1[m]['wins']}/{n_exp}",
                    f"{h1[m]['p_holm']:.3f}" if h1[m]['p_holm'] >= 0.001 else "$<$0.001"]
        else:
            row += ["", "", ""]
        L.append(" & ".join(row) + " \\\\")
    write("tab_labelflip.tex", "\n".join(L) + "\n")


def tab_image(t):
    cells = [("clinical", s, r) for s in ("sev3", "sev5") for r in (0.3, 0.6)]
    n_exp = AF.expected_units("clinical")
    methods = BASE + [FA, FA5, OR]
    adj = {c: pholm(t, c, FA, n_exp) for c in cells}
    best = [bold_best({m: list(t[c].get(m, {}).values()) for m in methods}, methods) for c in cells]
    L = []
    nsig = defaultdict(int)
    for m in methods:
        if m in (FA, OR):
            L.append("\\midrule")
        row = [nm(m)]
        for c, bb in zip(cells, best):
            v = list(t[c].get(m, {}).values())
            s = ms(v)
            if m in BASE and adj[c].get(m, 1) < 0.05:
                s += "$^{\\dagger}$"
                nsig[c] += 1
            row.append(f"\\textbf{{{s}}}" if bb.get(m) else s)
        L.append(" & ".join(row) + " \\\\")
    NUM["image_nsig_below_or_above"] = {f"{c[1]}_{c[2]}": nsig[c] for c in cells}
    NUM["image_sig_pairs"] = {f"{c[1]}_{c[2]}": {b: (adj[c][b], float(np.mean(list(t[c][FA].values())) -
                                                                       np.mean(list(t[c][b].values()))))
                                                  for b in adj[c] if adj[c][b] < 0.05} for c in cells}
    write("tab_image.tex", "\n".join(L) + "\n")


def tab_real(t):
    cells = [("KIDNEY_MULTISITE", "clean", 0.0), ("KIDNEY_MULTISITE", "label_flip", 0.3),
             ("KIDNEY_MULTISITE", "label_flip", 0.6), ("FED_ISIC2019", "clean", 0.0),
             ("FED_ISIC2019", "label_flip", 0.34), ("FED_ISIC2019", "label_flip", 0.5)]
    methods = BASE + [FA, FA5, OR]
    best = [bold_best({m: list(t[c].get(m, {}).values()) for m in methods}, methods) for c in cells]
    L = []
    for m in methods:
        if m in (FA, OR):
            L.append("\\midrule")
        row = [nm(m)]
        for c, bb in zip(cells, best):
            v = list(t[c].get(m, {}).values())
            s = ms(v) if v else "--"
            row.append(f"\\textbf{{{s}}}" if bb.get(m) else s)
        L.append(" & ".join(row) + " \\\\")
    write("tab_real.tex", "\n".join(L) + "\n")


def tab_detection(runs):
    g = defaultdict(list)
    for r in runs:
        if r["method"] == FA and r["phase"] in MAIN_PH and r["auroc"] is not None:
            g[(r["dataset"], r["attack"], r["rho"])].append(r["auroc"])
    cols = [("label_flip", 0.3), ("label_flip", 0.5), ("label_flip", 0.6), ("sev3", 0.3), ("sev3", 0.6),
            ("sev5", 0.3), ("sev5", 0.6)]
    L = []
    NUM["detection"] = {}
    for ds in CLIN + ["KIDNEY_MULTISITE", "FED_ISIC2019"]:
        row = [DS[ds]]
        for a, r in cols:
            rr = r
            if ds == "FED_ISIC2019" and a == "label_flip":
                rr = {0.3: 0.34, 0.5: 0.5}.get(r)
            v = g.get((ds, a, rr))
            if not v:
                row.append("--")
                continue
            row.append(f"{np.mean(v):.2f} ({sum(x == 1.0 for x in v)}/{len(v)})")
            NUM["detection"][f"{ds}_{a}_{rr}"] = (float(np.mean(v)), sum(x == 1.0 for x in v), len(v))
        L.append(" & ".join(row) + " \\\\")
    allc = [x for (ds, a, r), v in g.items() if ds in CLIN for x in v]
    NUM["detection_clin_perfect"] = (sum(x == 1.0 for x in allc), len(allc))
    lf = [x for (ds, a, r), v in g.items() if ds in CLIN and a == "label_flip" for x in v]
    NUM["detection_clin_lf_perfect"] = (sum(x == 1.0 for x in lf), len(lf))
    write("tab_detection.tex", "\n".join(L) + "\n")


def clinical_metrics(jobs):
    """balanced acc / macro-F1 / mean specificity / hardest-subtype sensitivity."""
    recs = []
    for key, (ph, o) in jobs.items():
        if ph not in MAIN_PH or o["DATASET"] not in CLIN:
            continue
        m = json.load(open(os.path.join(RESULTS, "runs", key + ".json")))["final_metrics"]
        ds, a, rho, rounds = AF.scenario(o)
        recs.append(dict(method=AF.label(o), ds=ds, attack=a, rho=rho, seed=o["SEED"],
                         bacc=100 * m["balanced_accuracy"], f1=100 * m["f1"],
                         spec=100 * np.mean(m["per_class_specificity"]),
                         sens=[100 * s for s in m["per_class_sensitivity"]],
                         specs=[100 * s for s in m["per_class_specificity"]], names=m["class_names"]))
    # hardest subtype per dataset: lowest mean sensitivity over every clean run
    hard = {}
    for ds in CLIN:
        S = np.array([r["sens"] for r in recs if r["ds"] == ds and r["attack"] == "clean"])
        hard[ds] = int(np.argmin(S.mean(0)))
        NUM.setdefault("hardest", {})[ds] = recs[[r["ds"] for r in recs].index(ds)]["names"][hard[ds]]
    return recs, hard


def tab_clinical(recs, hard):
    methods = BASE + [FA, FA5, OR]
    L = []
    for scen in (("clean", 0.0), ("label_flip", 0.6)):
        cols = defaultdict(lambda: defaultdict(list))
        for r in recs:
            m = r["method"]
            ok = (r["attack"], r["rho"]) == scen or (m == OR and scen[0] == "label_flip" and r["rho"] == scen[1])
            if ok:
                cols[m]["bacc"].append(r["bacc"])
                cols[m]["f1"].append(r["f1"])
                cols[m]["spec"].append(r["spec"])
                cols[m]["hard"].append(r["sens"][hard[r["ds"]]])
        NUM.setdefault("clinical_metrics", {})[f"{scen[0]}_{scen[1]}"] = {
            m: {k: float(np.mean(v)) for k, v in cols[m].items()} for m in cols}
    for m in methods:
        if m in (FA, OR):
            L.append("\\midrule")
        row = [nm(m)]
        for scen in ("clean_0.0", "label_flip_0.6"):
            d = NUM["clinical_metrics"][scen].get(m)
            if not d:
                row += ["--"] * 4
                continue
            row += [f"{d['bacc']:.1f}", f"{d['f1']:.1f}", f"{d['spec']:.1f}", f"{d['hard']:.1f}"]
        L.append(" & ".join(row) + " \\\\")
    write("tab_clinical.tex", "\n".join(L) + "\n")


def supp_subtypes(recs):
    """Per-subtype sensitivity (Se) and specificity (Sp), without corruption and
    with label flipping at rho = 0.6, one table per dataset (Supplementary S7)."""
    methods = BASE + [FA, FA5, OR]

    def short(n):
        return n.split("_")[-1] if "Subtype_" in n else n

    out = []
    for ds in CLIN:
        names = [r for r in recs if r["ds"] == ds][0]["names"]
        C = len(names)
        L = [r"\begin{table}[H]\centering\scriptsize",
             r"\caption{\rii{" + DS[ds] + r": sensitivity (Se) and specificity (Sp) per subtype (\%, mean over $5$ seeds). Top: no corruption; bottom: $60\%$ label-flipping clients (Oracle: benign clients only).}}",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}l" + "cc" * C + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{short(n)}}}" for n in names) + r" \\",
             "Method & " + " & ".join(["Se & Sp"] * C) + r" \\", r"\midrule"]
        for scen in (("clean", 0.0), ("label_flip", 0.6)):
            for m in methods:
                rs = [r for r in recs if r["ds"] == ds and r["method"] == m and
                      ((r["attack"], r["rho"]) == scen or (m == OR and scen[1] > 0 and r["rho"] == scen[1]))]
                if not rs:
                    continue
                se = np.mean([r["sens"] for r in rs], 0)
                spc = np.mean([r["specs"] for r in rs], 0)
                L.append(nm(m) + " & " + " & ".join(f"{a:.0f} & {b:.0f}" for a, b in zip(se, spc)) + r" \\")
            L.append(r"\midrule")
        L[-1] = r"\bottomrule"
        L += [r"\end{tabular}", r"\end{table}", ""]
        out += L
    write("supp_subtypes.tex", "\n".join(out) + "\n")
    NUM["subtype_names"] = {ds: [r for r in recs if r["ds"] == ds][0]["names"] for ds in CLIN}


def supp_blocks(runs, t_all):
    """FSa-FSg next to the matching default runs (same 9 units, seeds 42-44)."""
    seeds = set(AF.BQ.FINAL_SEEDS)

    def vals(method, attack, rho, rounds=10, ds=CLIN, phases=None):
        return {(r["dataset"], r["seed"]): r["bacc"] for r in runs
                if r["method"] == method and r["attack"] == attack and r["rho"] == rho and
                r["rounds"] == rounds and r["dataset"] in ds and r["seed"] in seeds and
                (phases is None or r["phase"] in phases)}

    def line(label, v, ref=None):
        s = f"{label} & {ms(v.values())}"
        if ref is not None and v and ref:
            _, x, y = AF.paired(v, ref)
            d = x - y
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            s += f" & {d.mean():+.1f} & {p:.3f}"
        else:
            s += " & -- & --"
        return s + " \\\\"

    S = {}
    # FSa ablation
    L = []
    for rho in (0.3, 0.6):
        ref = vals(FA, "label_flip", rho, phases=MAIN_PH)
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{Label flip, $\\rho={rho}$}}}}\\\\")
        L.append(line("$E\\cdot D$ (FedAgain)", ref))
        for tag, lab in (("additive", "$E+D$ (additive)"), ("benchmark_only", "$E$ only"),
                         ("divergence_only", "$D$ only")):
            v = vals(f"{FA}[{tag}]", "label_flip", rho)
            L.append(line(lab, v, ref))
            S[f"FSa_{tag}_{rho}"] = (np.mean(list(v.values())), np.mean(list(ref.values())))
    write("supp_ablation.tex", "\n".join(L) + "\n")
    # FSb normalization + FSc epsilon
    ref = vals(FA, "label_flip", 0.6, phases=MAIN_PH)
    L = [line("Sum-to-one (FedAgain)", ref)]
    for tag, lab in (("softmax(tau=0.5)", "Softmax, $\\tau=0.5$"), ("rank(tau=1.0)", "Rank")):
        v = vals(f"{FA}[{tag}]", "label_flip", 0.6)
        L.append(line(lab, v, ref))
        S[f"FSb_{tag}"] = np.mean(list(v.values()))
    write("supp_norm.tex", "\n".join(L) + "\n")
    L = [line("$\\varepsilon=10^{-6}$ (FedAgain)", ref)]
    for e, lab in (("1e-08", "10^{-8}"), ("0.0001", "10^{-4}"), ("0.01", "10^{-2}")):
        v = vals(f"{FA}[eps={e}]", "label_flip", 0.6)
        L.append(line(f"$\\varepsilon={lab}$", v, ref))
        S[f"FSc_{e}"] = np.mean(list(v.values()))
    S["FSc_ref"] = np.mean(list(ref.values()))
    write("supp_eps.tex", "\n".join(L) + "\n")
    # FSe / FSf: server root set and the number of attackers (main-text table)
    L = []
    fa3 = vals(FA, "label_flip", 0.3, phases=MAIN_PH)
    fa6 = vals(FA, "label_flip", 0.6, phases=MAIN_PH)
    for b in ("RFLPA", "BOBA"):
        d3 = vals(b, "label_flip", 0.3, phases=MAIN_PH)
        r2 = vals(f"{b}[root2]", "label_flip", 0.3)
        rc = vals(f"{b}[rootcorr]", "label_flip", 0.3)
        S[f"{b}_default"], S[f"{b}_root2"], S[f"{b}_rootcorr"] = (np.mean(list(d3.values())),
                                                                 np.mean(list(r2.values())),
                                                                 np.mean(list(rc.values())))
        for v, lab in ((r2, "root 2/class"), (rc, "corrupted root")):
            _, x, y = AF.paired(v, d3)
            S[f"{b}_{lab}_p"] = float(wilcoxon(x - y).pvalue)
            _, x, y = AF.paired(fa3, v)
            S[f"{b}_{lab}_pFA"] = float(wilcoxon(x - y).pvalue)
        L.append(f"{b}, clean root (20/class) & {ms(d3.values())} & -- \\\\")
        L.append(f"{b}, root 2/class & {ms(r2.values())} & {np.mean(list(r2.values())) - np.mean(list(d3.values())):+.1f} \\\\")
        L.append(f"{b}, corrupted root & {ms(rc.values())} & {np.mean(list(rc.values())) - np.mean(list(d3.values())):+.1f} \\\\")
        L.append("\\midrule")
    L.append(f"FedAgain (no root, no $f$) & {ms(fa3.values())} & -- \\\\")
    S["FA_lf03_9"], S["FA_lf06_9"] = np.mean(list(fa3.values())), np.mean(list(fa6.values()))
    write("tab_root.tex", "\n".join(L) + "\n")
    L = []
    for rho, f in ((0.3, 3), (0.6, 4)):
        d = vals("BOBA", "label_flip", rho, phases=MAIN_PH)
        v = vals(f"BOBA[f={f}]", "label_flip", rho)
        S[f"BOBA_f{f}"], S[f"BOBA_f2_{rho}"] = np.mean(list(v.values())), np.mean(list(d.values()))
        fa = vals(FA, "label_flip", rho, phases=MAIN_PH)
        L.append(f"$\\rho={rho}$ & {ms(d.values())} & {ms(v.values())} & {ms(fa.values())} \\\\")
    write("tab_bobaf.tex", "\n".join(L) + "\n")
    # FSg 30 rounds
    L = []
    for m in ("FedAvg", "FedMedian", "FedBN", FA):
        v30 = vals(m, "label_flip", 0.6, rounds=30)
        v10 = vals(m, "label_flip", 0.6, phases=MAIN_PH)
        S[f"FSg_{m}_30"], S[f"FSg_{m}_10"] = np.mean(list(v30.values())), np.mean(list(v10.values()))
        L.append(f"{nm(m)} & {ms(v10.values())} & {ms(v30.values())} \\\\")
    write("supp_rounds.tex", "\n".join(L) + "\n")
    # FSd lambda curve (numbers; the figure is made below)
    NUM["supp"] = {k: (list(map(float, v)) if isinstance(v, tuple) else float(v)) for k, v in S.items()}


def fig_labelflip(t_ds):
    rhos = [0.0, 0.3, 0.5, 0.6]
    style = {FA: dict(c="#d62728", lw=2.6, marker="o", z=10),
             FA5: dict(c="#67001f", lw=1.8, marker="s", ls="--", z=9),
             "FedMedian": dict(c="#1f77b4", lw=1.6, marker="^", z=8),
             "RFLPA": dict(c="#2ca02c", lw=1.6, marker="D", z=8),
             "BOBA": dict(c="#ff7f0e", lw=1.6, marker="v", z=8),
             OR: dict(c="black", lw=1.4, ls=":", marker=None, z=7)}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
    for ax, ds in zip(axes, CLIN):
        for m in BASE + [FA5, FA, OR]:
            xs, ys, es = [], [], []
            for r in rhos:
                a = "clean" if r == 0 else "label_flip"
                key = (ds, a if m != OR else "label_flip", r)
                v = t_ds.get(key, {}).get(m)
                if m == OR and r == 0:
                    v = t_ds.get((ds, "clean", 0.0), {}).get("FedAvg")
                if v:
                    xs.append(r), ys.append(np.mean(v)), es.append(np.std(v, ddof=1))
            st = style.get(m, dict(c="#b0b0b0", lw=1.0, marker=".", z=2))
            ax.errorbar(xs, ys, yerr=es if m in style and m != OR else None, color=st["c"], lw=st["lw"],
                        marker=st.get("marker"), ls=st.get("ls", "-"), zorder=st["z"], capsize=2,
                        label=nm(m).replace("$_{\\lambda=0.5}$", " ($\\lambda$=0.5)") if m in style else None)
        ax.axvline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_title(DS[ds])
        ax.set_xlabel("fraction of label-flipping clients $\\rho$")
        ax.set_xticks(rhos)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("balanced accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#b0b0b0", lw=1.0, marker="."))
    lab.append("other 7 baselines")
    fig.legend(h, lab, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for d in (SRCPAPER_RESULTS,):
        fig.savefig(os.path.join(d, "label_flip_final.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_lambda(runs):
    seeds = set(AF.BQ.FINAL_SEEDS)
    lams = [0, 0.25, 0.5, 0.75, 1.0]

    def mname(l):
        return {0: FA, 0.5: FA5, 1.0: "FedAvg"}.get(l, f"FedAgain-l{l}")
    cells = [("FED_ISIC2019", "clean", 0.0, "Fed-ISIC2019, no corruption", "#7f3c8d"),
             ("KIDNEY_MULTISITE", "clean", 0.0, "Three-site, no corruption", "#11a579"),
             ("clinical", "label_flip", 0.6, "Clinical A/B/C, label flip $\\rho=0.6$", "#d62728")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    NUM["lambda_curve"] = {}
    for g, a, r, lab, col in cells:
        ys, es = [], []
        for l in lams:
            v = [x["bacc"] for x in runs if x["method"] == mname(l) and x["attack"] == a and x["rho"] == r and
                 x["rounds"] == 10 and x["seed"] in seeds and
                 (x["dataset"] in CLIN if g == "clinical" else x["dataset"] == g)]
            ys.append(np.mean(v)), es.append(np.std(v, ddof=1))
        NUM["lambda_curve"][g] = ys
        ax.errorbar(lams, ys, yerr=es, color=col, marker="o", lw=2, capsize=3, label=lab)
    ax.set_xticks(lams)
    ax.set_xticklabels(["0\n(FedAgain)", "0.25", "0.5", "0.75", "1\n(FedAvg)"])
    ax.set_xlabel("mixing weight $\\lambda$ (trust $\\to$ data size)")
    ax.set_ylabel("balanced accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="lower center")
    fig.tight_layout()
    fig.savefig(os.path.join(SRCPAPER_RESULTS, "lambda_tradeoff.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rounds(jobs):
    """Round-by-round test accuracy, label flip rho = 0.6, 30 rounds (FSg)."""
    curves = defaultdict(list)
    for key, (ph, o) in jobs.items():
        if ph != "FSg":
            continue
        p = os.path.join(RESULTS, "rounds", key + ".csv")
        acc = [100 * float(r["accuracy"]) for r in csv.DictReader(open(p))]
        curves[AF.label(o)].append(acc)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    col = {FA: "#d62728", "FedMedian": "#1f77b4", "FedBN": "#9467bd", "FedAvg": "#7f7f7f"}
    for m in ("FedAvg", "FedBN", "FedMedian", FA):
        A = np.array(curves[m])
        mu, sd = A.mean(0), A.std(0, ddof=1)
        x = np.arange(1, A.shape[1] + 1)
        ax.plot(x, mu, color=col[m], lw=2.4 if m == FA else 1.6, label=nm(m))
        ax.fill_between(x, mu - sd, mu + sd, color=col[m], alpha=0.12)
    ax.axvline(10, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("round")
    ax.set_ylabel("test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(SRCPAPER_RESULTS, "rounds_final.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def trust_magnitudes(jobs):
    """E*D, trust-score ratio per round (gamma) and weight range, FedAgain lambda=0, main phases."""
    ed, gam, w = [], [], []
    for key, (ph, o) in jobs.items():
        if ph not in MAIN_PH or AF.label(o) != FA:
            continue
        p = os.path.join(RESULTS, "trust_scores", "by_run", key + ".csv")
        rows = list(csv.DictReader(open(p)))
        by = defaultdict(list)
        for r in rows:
            E, D = float(r["benchmark_error"]), float(r["divergence"])
            ed.append(E * D)
            by[r["round"]].append(float(r["trust_raw"]))
            w.append(float(r["weight"]))
        gam += [max(v) / min(v) for v in by.values()]
    NUM["magnitudes"] = dict(ed_min=float(np.min(ed)), ed_max=float(np.max(ed)),
                             ed_p01=float(np.percentile(ed, 1)), ed_p99=float(np.percentile(ed, 99)),
                             gamma_median=float(np.median(gam)), gamma_max=float(np.max(gam)),
                             w_min=float(np.min(w)), w_max=float(np.max(w)))


def overhead(jobs):
    """Wall-clock of FedAgain vs FedAvg on the same machine (same block), main phases."""
    dur = {}
    for key, (ph, o) in jobs.items():
        if ph not in MAIN_PH:
            continue
        m = json.load(open(os.path.join(RESULTS, "runs", key + ".json")))
        t0 = datetime.fromisoformat(m["started_at"])
        t1 = datetime.fromisoformat(m["updated_at"])
        dur[(AF.label(o),) + AF.scenario(o) + (o["SEED"],)] = ((t1 - t0).total_seconds(), m.get("host"))
    ratios = defaultdict(list)
    for k, (d, h) in dur.items():
        if k[0] != "FedAvg":
            continue
        for m in (FA, "FedMedian", "MOON", "Bulyan", "RFLPA", "BOBA", "FedBN", "Scaffold", "FedDyn", "FedProx"):
            k2 = (m,) + k[1:]
            if k2 in dur and dur[k2][1] == h and d > 0:
                ratios[m].append(dur[k2][0] / d)
    NUM["overhead_median_ratio"] = {m: float(np.median(v)) for m, v in ratios.items()}
    NUM["overhead_n"] = {m: len(v) for m, v in ratios.items()}


def neff(runs):
    g = defaultdict(list)
    for r in runs:
        if r["method"] in (FA, FA5) and r["phase"] in MAIN_PH and r["neff"]:
            grp = "clinical" if r["dataset"] in CLIN else r["dataset"]
            g[(r["method"], grp, r["attack"], r["rho"])].append(r["neff"])
    NUM["neff"] = {"|".join(map(str, k)): float(np.mean(v)) for k, v in g.items()}


def h2h3(t):
    c = ("clinical", "clean", 0.0)
    _, x, y = AF.paired(t[c][FA], t[c]["FedAvg"])
    lo, hi = AF.boot_ci(x - y)
    NUM["H2"] = dict(diff=float((x - y).mean()), lo=lo, hi=hi)
    NUM["H3"] = {}
    for cell in (("FED_ISIC2019", "clean", 0.0), ("KIDNEY_MULTISITE", "clean", 0.0),
                 ("clinical", "label_flip", 0.6)):
        _, x, y = AF.paired(t[cell][FA5], t[cell][FA])
        lo, hi = AF.boot_ci(x - y)
        NUM["H3"]["_".join(map(str, cell))] = dict(diff=float((x - y).mean()), lo=lo, hi=hi)


def fig_trust_rounds(jobs):
    """Per-round FedAgain weights of benign vs corrupted clients (lambda = 0),
    label flip and image corruption (severity 3) at rho = 0.6, 5 seeds (Supplementary S4)."""
    scen = [("label_flip", 0.6, "label flipping"), ("sev3", 0.6, f"{CORR}, severity 3")]
    data = defaultdict(lambda: defaultdict(lambda: ([], [])))
    mass = defaultdict(list)
    for key, (ph, o) in jobs.items():
        if ph not in MAIN_PH or AF.label(o) != FA or o["DATASET"] not in CLIN:
            continue
        ds, a, rho, _ = AF.scenario(o)
        if rho == 0:
            continue
        corr = AF.corrupted_ids(o["SEED"], rho, o["NUM_CLIENTS"])
        rows = list(csv.DictReader(open(os.path.join(RESULTS, "trust_scores", "by_run", key + ".csv"))))
        last = max(int(r["round"]) for r in rows)
        mass[(ds, a, rho)].append(sum(float(r["weight"]) for r in rows
                                      if int(r["round"]) == last and int(r["client"]) in corr))
        if (a, rho) not in [(x[0], x[1]) for x in scen]:
            continue
        for r in rows:
            data[(ds, a)][int(r["round"])][int(r["client"]) in corr].append(float(r["weight"]))
    NUM["corrupted_mass_final"] = {f"{k[0]}_{k[1]}_{k[2]}": float(np.mean(v)) for k, v in mass.items()}
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), sharey=True)
    for i, (a, rho, lab) in enumerate(scen):
        for j, ds in enumerate(CLIN):
            ax = axes[i, j]
            d = data[(ds, a)]
            rounds = sorted(d)
            for c, col, off in ((False, "#1f77b4", -0.18), (True, "#d62728", 0.18)):
                bp = ax.boxplot([d[t][c] for t in rounds], positions=np.array(rounds) + off, widths=0.32,
                                patch_artist=True, showfliers=False)
                for b in bp["boxes"]:
                    b.set(facecolor=col, alpha=0.45, edgecolor=col)
                for k in ("whiskers", "caps", "medians"):
                    for x in bp[k]:
                        x.set(color=col)
            ax.axhline(0.1, color="grey", ls="--", lw=0.8)
            ax.set_yscale("log")
            ax.set_xticks(rounds, labels=[str(t) for t in rounds])
            ax.set_title(f"{DS[ds]}, {lab}, $\\rho={rho}$", fontsize=10)
            if j == 0:
                ax.set_ylabel("aggregation weight $p_k$")
            if i == 1:
                ax.set_xlabel("round")
    h = [plt.Rectangle((0, 0), 1, 1, color="#1f77b4", alpha=0.45), plt.Rectangle((0, 0), 1, 1, color="#d62728", alpha=0.45)]
    fig.legend(h, ["benign clients", "corrupted clients"], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(SRCPAPER_SUPP, exist_ok=True)
    fig.savefig(os.path.join(SRCPAPER_SUPP, "trust_rounds_final.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def supp_lambda_neff():
    lc = NUM["lambda_curve"]
    names = {"FED_ISIC2019": "Fed-ISIC2019, no corruption", "KIDNEY_MULTISITE": "Three-site, no corruption",
             "clinical": "Kidney-stone A/B/C, label flipping $\\rho=0.6$"}
    L = [f"{names[g]} & " + " & ".join(f"{v:.1f}" for v in lc[g]) + " \\\\" for g in ("FED_ISIC2019", "KIDNEY_MULTISITE", "clinical")]
    write("supp_lambda.tex", "\n".join(L) + "\n")
    ne = NUM["neff"]
    rows = [("clinical", "clean", 0.0, "Kidney-stone A/B/C, no corruption", 10),
            ("clinical", "label_flip", 0.6, "Kidney-stone A/B/C, label flipping $\\rho=0.6$", 10),
            ("clinical", "sev3", 0.6, f"Kidney-stone A/B/C, {CORR} s3 $\\rho=0.6$", 10),
            ("KIDNEY_MULTISITE", "clean", 0.0, "Three-site, no corruption", 10),
            ("KIDNEY_MULTISITE", "label_flip", 0.6, "Three-site, label flipping $\\rho=0.6$", 10),
            ("FED_ISIC2019", "clean", 0.0, "Fed-ISIC2019, no corruption", 6),
            ("FED_ISIC2019", "label_flip", 0.5, "Fed-ISIC2019, label flipping $\\rho=0.5$", 6)]
    L = []
    for g, a, r, lab, k in rows:
        L.append(f"{lab} & {k} & {ne[f'{FA}|{g}|{a}|{r}']:.1f} & {ne[f'{FA5}|{g}|{a}|{r}']:.1f} \\\\")
    write("supp_neff.tex", "\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs, runs, missing = AF.load()
    assert not missing, f"incomplete final set: {dict(missing)}"
    t = AF.table(runs, phase=MAIN_PH)
    # per-dataset table for the figure
    t_ds = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["phase"] in MAIN_PH and r["rounds"] == 10:
            # the oracle drops the corrupted clients: one run serves every attack
            for a in (("label_flip", "sev3", "sev5") if r["method"] == OR else (r["attack"],)):
                t_ds[(r["dataset"], a, r["rho"])][r["method"]].append(r["bacc"])
    NUM["per_dataset_lf06"] = {ds: {m: float(np.mean(v)) for m, v in t_ds[(ds, "label_flip", 0.6)].items()}
                               for ds in CLIN}
    NUM["n_runs"] = len(runs)
    NUM["n_runs_by_phase"] = {p: sum(r["phase"] == p for r in runs) for p in sorted({r["phase"] for r in runs})}
    tab_summary(t)
    tab_labelflip(t)
    tab_image(t)
    tab_real(t)
    tab_detection(runs)
    recs, hard = clinical_metrics(jobs)
    tab_clinical(recs, hard)
    supp_subtypes(recs)
    supp_blocks(runs, t)
    h2h3(t)
    neff(runs)
    trust_magnitudes(jobs)
    overhead(jobs)
    fig_labelflip(t_ds)
    fig_lambda(runs)
    fig_rounds(jobs)
    fig_trust_rounds(jobs)
    supp_lambda_neff()
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(NUM, f, indent=1, default=float)
    print("->", OUT)


if __name__ == "__main__":
    main()
