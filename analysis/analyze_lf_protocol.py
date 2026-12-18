"""FSi: label-flip protocol study (2026-12-17). Written BEFORE any FSi run.

Question: does FedAgain's advantage under label flipping depend on (i) every
label of a poisoned client being flipped, and (ii) the flip also reaching the
client's validation split, on which E_k is measured?

Runs: scripts/round2/build_queue.lfp_jobs() (150) + the reference runs of the
final set (phase F2: every label flipped, validation flipped too).
Unit of analysis = (dataset, seed): 3 kidney-stone datasets x seeds 42-46 = 15.
Metric = balanced accuracy on the test set (%), as in the paper.

Pre-specified report (every number is reported, whatever it shows):
  A. rho = 0.6, flip rate 25% / 50% / 100% (validation flipped at the same
     rate): mean +- sd of FedAgain, FedAvg, FedMedian, RFLPA (+ the benign-only
     oracle as a ceiling); for each rate, FedAgain minus each baseline: mean
     paired difference, units won, one-sided Wilcoxon (FedAgain > baseline),
     Holm over the 3 baselines of that rate. AUROC of FedAgain's final-round
     weights as a detector of the poisoned clients (mean; runs with AUROC = 1).
  B. 100% of the training labels flipped, validation labels clean
     (rho = 0.3 and 0.6): FedAgain clean-val vs FedAgain poisoned-val (paired
     difference, two-sided Wilcoxon), AUROC; and FedAgain clean-val minus each
     baseline (whose runs do not use the client validation split, so the final
     set's 100% runs are their reference): mean difference, units won,
     one-sided Wilcoxon, Holm over the 3 baselines of that rho.
No method choice depends on this study; it only characterises FedAgain.

    FEDAGAIN_RESULTS_DIR=results_v2 python analysis/analyze_lf_protocol.py
    -> results_v2/analysis/lf_protocol/lf_protocol.md + lf_protocol_runs.csv
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts", "round2"))
import build_queue as BQ  # noqa: E402
from _datasets import RESULTS  # noqa: E402
from analyze_final import holm, trust_stats  # noqa: E402

BASE = ("FedAvg", "FedMedian", "RFLPA")
METHODS = ("FedAgain",) + BASE


def cond(o):
    return (o["CORRUPT_CLIENT_RATIO"], o.get("LABEL_FLIP_RATIO", 1.0),
            o.get("LABEL_FLIP_VAL", "poisoned"))


def load():
    jobs = dict(BQ.lfp_jobs())
    for k, (ph, o) in BQ.final_jobs().items():
        if (ph == "F2" and o["POISON_MODE"] == "label_flip" and o["CORRUPT_CLIENT_RATIO"] in (0.3, 0.6)
                and (o["STRATEGY"] in BASE + ("FedAvgOracle",)
                     or (o["STRATEGY"] == "FedAgain" and o["FEDAGAIN_MIX_LAMBDA"] == 0))):
            jobs[k] = (ph, o)
        elif ph == "F2" and o["STRATEGY"] == "FedAvgOracle" and o["CORRUPT_CLIENT_RATIO"] in (0.3, 0.6):
            jobs[k] = (ph, o)
    rows, missing = [], 0
    for k, (ph, o) in jobs.items():
        p = os.path.join(RESULTS, "runs", f"{k}.json")
        m = json.load(open(p)) if os.path.exists(p) else {}
        if m.get("status") != "completed":
            missing += 1
            continue
        au = trust_stats(k, o)[0] if o["STRATEGY"] == "FedAgain" else None
        rho, lfr, lfv = cond(o)
        rows.append(dict(key=k, phase=ph, method=o["STRATEGY"], dataset=o["DATASET"], seed=o["SEED"],
                         rho=rho, flip=lfr, val=lfv,
                         bacc=100 * m["final_metrics"]["balanced_accuracy"], auroc=au))
    return rows, missing


def cell(rows, method, rho, flip, val):
    """{(dataset, seed): row} for one method/condition. The oracle drops the
    poisoned clients, so its rows serve every flip rate and validation mode."""
    out = {}
    for r in rows:
        if r["method"] != method or r["rho"] != rho:
            continue
        if method != "FedAvgOracle" and (r["flip"] != flip or r["val"] != val):
            continue
        out[(r["dataset"], r["seed"])] = r
    return out


def ms(c):
    v = [r["bacc"] for r in c.values()]
    return f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f} (n={len(v)})" if v else "—"


def au_txt(c):
    a = [r["auroc"] for r in c.values() if r["auroc"] is not None]
    return f"{np.mean(a):.2f} ({sum(x == 1.0 for x in a)}/{len(a)} = 1)" if a else "—"


def compare(fa, others, alt="greater"):
    """[(name, mean diff, wins, n, p, p_holm)] of FedAgain minus each other cell."""
    res = []
    for name, c in others:
        u = sorted(set(fa) & set(c))
        d = np.array([fa[x]["bacc"] - c[x]["bacc"] for x in u])
        p = wilcoxon(d, alternative=alt).pvalue if len(d) and np.any(d != 0) else 1.0
        res.append([name, d.mean() if len(d) else np.nan, int((d > 0).sum()), len(d), p])
    for r, ph in zip(res, holm([r[4] for r in res])):
        r.append(ph)
    return res


def per_dataset(c):
    by = defaultdict(list)
    for (ds, _), r in c.items():
        by[ds].append(r["bacc"])
    return ", ".join(f"{ds} {np.mean(v):.1f}" for ds, v in sorted(by.items()))


def main():
    rows, missing = load()
    out = os.path.join(RESULTS, "analysis", "lf_protocol")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "lf_protocol_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["key"]))
    L = ["# FSi: label-flip protocol study", "",
         f"Runs loaded: {len(rows)}; missing: {missing}. Balanced accuracy (%), "
         "mean ± sd over 3 datasets × 5 seeds.", ""]

    L += ["## A. Fraction of flipped labels (rho = 0.6, validation flipped at the same rate)", "",
          "| flip | " + " | ".join(METHODS) + " | Oracle | FedAgain AUROC |",
          "|---" * (len(METHODS) + 3) + "|"]
    for flip in (0.25, 0.5, 1.0):
        cs = [cell(rows, m, 0.6, flip, "poisoned") for m in METHODS]
        L.append(f"| {flip:.0%} | " + " | ".join(ms(c) for c in cs)
                 + f" | {ms(cell(rows, 'FedAvgOracle', 0.6, flip, 'poisoned'))} | {au_txt(cs[0])} |")
    L += ["", "FedAgain minus baseline (one-sided Wilcoxon, Holm over the 3 baselines of each rate):", "",
          "| flip | baseline | mean diff | wins | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for flip in (0.25, 0.5, 1.0):
        fa = cell(rows, "FedAgain", 0.6, flip, "poisoned")
        for name, d, wn, n, p, ph in compare(fa, [(b, cell(rows, b, 0.6, flip, "poisoned")) for b in BASE]):
            L.append(f"| {flip:.0%} | {name} | {d:+.1f} | {wn}/{n} | {p:.3g} | {ph:.3g} |")
    L += ["", "Per dataset (FedAgain):", ""]
    for flip in (0.25, 0.5, 1.0):
        L.append(f"- {flip:.0%}: {per_dataset(cell(rows, 'FedAgain', 0.6, flip, 'poisoned'))}")

    L += ["", "## B. Every training label flipped, validation labels clean", "",
          "| rho | FedAgain, val. flipped | FedAgain, val. clean | AUROC flipped | AUROC clean "
          "| clean − flipped (p, two-sided) |", "|---|---|---|---|---|---|"]
    for rho in (0.3, 0.6):
        pois = cell(rows, "FedAgain", rho, 1.0, "poisoned")
        clean = cell(rows, "FedAgain", rho, 1.0, "clean")
        (_, d, wn, n, p, _), = compare(clean, [("flipped", pois)], alt="two-sided")
        L.append(f"| {rho} | {ms(pois)} | {ms(clean)} | {au_txt(pois)} | {au_txt(clean)} "
                 f"| {d:+.1f}, {wn}/{n} higher, p={p:.3g} |")
    L += ["", "FedAgain (clean validation) minus baseline at 100% flip (one-sided Wilcoxon, Holm over 3):", "",
          "| rho | baseline | baseline bacc | mean diff | wins | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for rho in (0.3, 0.6):
        clean = cell(rows, "FedAgain", rho, 1.0, "clean")
        bl = [(b, cell(rows, b, rho, 1.0, "poisoned")) for b in BASE]
        for (name, d, wn, n, p, ph), (_, c) in zip(compare(clean, bl), bl):
            L.append(f"| {rho} | {name} | {ms(c)} | {d:+.1f} | {wn}/{n} | {p:.3g} | {ph:.3g} |")
    L += ["", "Per dataset (FedAgain, clean validation):", ""]
    for rho in (0.3, 0.6):
        L.append(f"- rho={rho}: {per_dataset(cell(rows, 'FedAgain', rho, 1.0, 'clean'))}")
    open(os.path.join(out, "lf_protocol.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
