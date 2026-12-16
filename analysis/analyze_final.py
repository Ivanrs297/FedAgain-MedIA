"""
Pre-registered analysis of the FINAL experiment set (round 2, frozen 2026-12-07).

Written and committed BEFORE the first final-set job ran (only the 42 runs
reused from the P22 diagnostic existed, and none of their numbers enter the
hypotheses below except as part of the F3/F5 cells they belong to). The run
list is scripts/round2/build_queue.final_jobs(); the plan is
jcr-fedagain/round2/PLAN_final_2026-12-07.md.

Frozen method: FedAgain = E_k * D_k (D on float tensors) + trust EMA 0.5,
sum-to-one, eps 1e-6, reported with lambda = 0 ("FedAgain") and lambda = 0.5
("FedAgain-l0.5"). Every client uses a specimen-disjoint train/validation
split. Nothing below selects a method or a hyper-parameter.

Metric: balanced accuracy of the final global model on the held-out test set
(round 10; round 30 in FSg). Unit of analysis: (dataset, seed); the
clinical cells have 3 datasets x 5 seeds = 15 units, the real federations
3 seeds each.

Hypotheses (fixed now; reported as they come out, whatever the outcome):
  H1 (thesis). Label flip at rho = 0.6 on the three clinical datasets:
     FedAgain (lambda = 0) has a higher balanced accuracy than each of the 10
     baselines. One-sided paired Wilcoxon signed-rank test per baseline
     (n = 15), Holm correction over the 10 comparisons, alpha = 0.05.
     H1 holds for baseline b iff its Holm-adjusted p < 0.05.
  H2 (no cost when nothing is corrupted). Clinical rho = 0: the mean paired
     difference FedAgain - FedAvg with a 95% percentile bootstrap CI (10,000
     resamples of the 15 units, RNG seed 0). "No measurable cost" is claimed
     only if the whole CI lies within [-2, +2] points; if the CI lies below
     -2 the cost is reported as such; otherwise "inconclusive".
  H3 (the lambda trade-off). lambda = 0.5 minus lambda = 0, paired:
     (a) Fed-ISIC2019 rho = 0 and (b) KIDNEY_MULTISITE rho = 0, predicted
     > 0; (c) clinical label flip rho = 0.6, predicted < 0. Mean difference
     with a 95% bootstrap CI per cell (descriptive: 3 seeds in (a), (b)).
     The lambda curve {0, 0.25, 0.5, 0.75, 1 (= FedAvg)} of FSd is plotted
     on the same cells.
Secondary (descriptive, two-sided Wilcoxon + Holm per scenario, no claims
beyond them): every scenario of F1-F6 for FedAgain and FedAgain-l0.5 vs
each baseline; gap to FedAvgOracle; AUROC of the final-round FedAgain weight
as a detector of the corrupted clients and the effective number of clients
1 / sum w^2; per-subtype sensitivity/specificity; Supplementary blocks FSa-FSg
as tables of means.

Incomplete cells are printed as such and no hypothesis is evaluated on them.

  FEDAGAIN_RESULTS_DIR=results_v2 python analysis/analyze_final.py
  -> <results>/analysis/final/{final.md, final_runs.csv}
"""

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "round2"))
sys.path.insert(0, HERE)
import build_queue as BQ  # noqa: E402
from _datasets import RESULTS  # noqa: E402

CLINICAL = list(BQ.CLINICAL)
BASELINES = list(BQ.FINAL_BASELINES)
FA, FA5 = "FedAgain", "FedAgain-l0.5"
MAIN = BASELINES + [FA, FA5]
ALPHA = 0.05
H2_MARGIN = 2.0
N_BOOT = 10_000


# ---------------------------------------------------------------- loading
def label(o):
    """Method label of a final-set job from its overrides."""
    s = o["STRATEGY"]
    if s != "FedAgain":
        tags = []
        if o.get("SERVER_ROOT_PER_CLASS", 20) != 20:
            tags.append(f"root{o['SERVER_ROOT_PER_CLASS']}")
        if o.get("SERVER_ROOT_MODE", "clean") != "clean":
            tags.append("rootcorr")
        if "BOBA_NUM_BYZ" in o:
            tags.append(f"f={o['BOBA_NUM_BYZ']}")
        return s + ("[" + ",".join(tags) + "]" if tags else "")
    lam = o["FEDAGAIN_MIX_LAMBDA"]
    name = FA if lam == 0 else (FA5 if lam == 0.5 else f"FedAgain-l{lam}")
    extra = []
    if o["FEDAGAIN_TRUST_MODE"] != "combined_mult":
        extra.append(o["FEDAGAIN_TRUST_MODE"])
    if o["FEDAGAIN_NORM_MODE"] != "sum_to_one":
        extra.append(f"{o['FEDAGAIN_NORM_MODE']}(tau={o['FEDAGAIN_NORM_TEMPERATURE']})")
    if o["FEDAGAIN_EPSILON"] != 1e-6:
        extra.append(f"eps={o['FEDAGAIN_EPSILON']:g}")
    return name + ("[" + ",".join(extra) + "]" if extra else "")


def scenario(o):
    rho = o["CORRUPT_CLIENT_RATIO"]
    if rho == 0:
        attack = "clean"
    elif o["POISON_MODE"] == "label_flip":
        attack = "label_flip"
    else:
        attack = f"sev{o['CORRUPTION_SEVERITY']}"
    return o["DATASET"], attack, rho, o["NUM_ROUNDS"]


def corrupted_ids(seed, rho, k):
    np.random.seed(seed)
    return set(np.random.choice(k, int(k * rho), replace=False).tolist())


def auroc(weights, corr):
    pos = [w for i, w in enumerate(weights) if i in corr]
    neg = [w for i, w in enumerate(weights) if i not in corr]
    if not pos or not neg:
        return None
    # lower weight = more suspicious
    return float(np.mean([(p < n) + 0.5 * (p == n) for p in pos for n in neg]))


def trust_stats(key, o):
    path = os.path.join(RESULTS, "trust_scores", "by_run", f"{key}.csv")
    if not os.path.exists(path):
        return None, None
    rows = list(csv.DictReader(open(path)))
    last = max(int(r["round"]) for r in rows)
    w = {int(r["client"]): float(r["weight"]) for r in rows if int(r["round"]) == last}
    ws = [w[i] for i in sorted(w)]
    neff = 1.0 / sum(x * x for x in ws)
    rho = o["CORRUPT_CLIENT_RATIO"]
    au = auroc(ws, corrupted_ids(o["SEED"], rho, o["NUM_CLIENTS"])) if rho > 0 else None
    return au, neff


def load():
    jobs = BQ.final_jobs()
    runs, missing = [], defaultdict(int)
    for key, (phase, o) in jobs.items():
        path = os.path.join(RESULTS, "runs", f"{key}.json")
        m = json.load(open(path)) if os.path.exists(path) else {}
        ds, attack, rho, rounds = scenario(o)
        if m.get("status") != "completed":
            missing[(phase, ds, attack, rho)] += 1
            continue
        fm = m["final_metrics"]
        au, neff = trust_stats(key, o) if o["STRATEGY"] == "FedAgain" else (None, None)
        runs.append(dict(key=key, phase=phase, method=label(o), dataset=ds, attack=attack,
                         rho=rho, rounds=rounds, seed=o["SEED"],
                         bacc=100 * fm["balanced_accuracy"], acc=100 * fm["accuracy"],
                         auroc=au, neff=neff,
                         sens=fm.get("per_class_sensitivity"),
                         spec=fm.get("per_class_specificity")))
    return jobs, runs, missing


# ---------------------------------------------------------------- statistics
def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def boot_ci(d, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def table(runs, phase=None, rounds=10):
    """{(datasets-group, attack, rho): {method: {(ds, seed): bacc}}}"""
    t = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        if phase and r["phase"] not in phase or r["rounds"] != rounds:
            continue
        grp = "clinical" if r["dataset"] in CLINICAL else r["dataset"]
        # The oracle drops the corrupted clients, so one run serves every attack.
        attacks = (("label_flip", "sev3", "sev5") if r["method"] == "FedAvgOracle"
                   else (r["attack"],))
        for a in attacks:
            t[(grp, a, r["rho"])][r["method"]][(r["dataset"], r["seed"])] = r["bacc"]
    return t


def paired(a, b):
    units = sorted(set(a) & set(b))
    return units, np.array([a[u] for u in units]), np.array([b[u] for u in units])


def expected_units(grp):
    if grp == "clinical":
        return len(CLINICAL) * len(BQ.FINAL_SEEDS_CLINICAL)
    return len(BQ.FINAL_SEEDS)


# ---------------------------------------------------------------- report
def fmt(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    jobs, runs, missing = load()
    out_dir = os.path.join(RESULTS, "analysis", "final")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "final_runs.csv"), "w", newline="") as f:
        cols = ["key", "phase", "method", "dataset", "attack", "rho", "rounds", "seed",
                "bacc", "acc", "auroc", "neff"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    L = ["# Final set: pre-registered analysis", "",
         f"Completed {len(runs)} / {len(jobs)} final-set runs. Metric: balanced accuracy (%), "
         "test set, last round. Unit: (dataset, seed).", ""]
    if missing:
        L += ["## Incomplete cells", "", "| phase | dataset | attack | rho | missing |",
              "|---|---|---|---|---|"]
        L += [f"| {p} | {d} | {a} | {r} | {n} |" for (p, d, a, r), n in sorted(missing.items())]
        L.append("")

    t = table(runs, phase={"F1", "F2", "F3", "F4", "F5", "F6"})

    def complete(cell, methods):
        n = expected_units(cell[0])
        return all(len(t[cell].get(m, {})) == n for m in methods)

    # ---- H1
    cell = ("clinical", "label_flip", 0.6)
    L += ["## H1: label flip rho = 0.6, clinical (FedAgain > each baseline, one-sided, Holm)", ""]
    if not complete(cell, MAIN):
        L += ["INCOMPLETE: H1 not evaluated.", ""]
    else:
        res = []
        for b in BASELINES:
            _, x, y = paired(t[cell][FA], t[cell][b])
            d = x - y
            p = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else 1.0
            res.append((b, d.mean(), np.median(d), int((d > 0).sum()), len(d), p))
        adj = holm([r[5] for r in res])
        L += ["| baseline | mean diff | median diff | wins | p | p Holm | H1 |",
              "|---|---|---|---|---|---|---|"]
        for (b, mu, med, wins, n, p), pa in zip(res, adj):
            L.append(f"| {b} | {mu:+.2f} | {med:+.2f} | {wins}/{n} | {p:.4f} | {pa:.4f} | "
                     f"{'holds' if pa < ALPHA else 'not shown'} |")
        L.append("")

    # ---- H2
    cell = ("clinical", "clean", 0.0)
    L += [f"## H2: clinical rho = 0, FedAgain - FedAvg (margin +-{H2_MARGIN})", ""]
    if not complete(cell, [FA, "FedAvg"]):
        L += ["INCOMPLETE: H2 not evaluated.", ""]
    else:
        _, x, y = paired(t[cell][FA], t[cell]["FedAvg"])
        lo, hi = boot_ci(x - y)
        verdict = ("no measurable cost" if lo >= -H2_MARGIN and hi <= H2_MARGIN else
                   "cost" if hi < -H2_MARGIN else "inconclusive")
        L += [f"mean diff {np.mean(x - y):+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}] -> **{verdict}**", ""]

    # ---- H3
    L += ["## H3: lambda = 0.5 minus lambda = 0", "",
          "| cell | predicted | n | mean diff | 95% CI | sign as predicted |", "|---|---|---|---|---|---|"]
    for cell, pred in ((("FED_ISIC2019", "clean", 0.0), ">0"), (("KIDNEY_MULTISITE", "clean", 0.0), ">0"),
                       (("clinical", "label_flip", 0.6), "<0")):
        if not complete(cell, [FA, FA5]):
            L.append(f"| {cell} | {pred} | INCOMPLETE | | | |")
            continue
        _, x, y = paired(t[cell][FA5], t[cell][FA])
        d = x - y
        lo, hi = boot_ci(d)
        ok = (d.mean() > 0) if pred == ">0" else (d.mean() < 0)
        L.append(f"| {cell[0]} {cell[1]} rho={cell[2]} | {pred} | {len(d)} | {d.mean():+.2f} | "
                 f"[{lo:+.2f}, {hi:+.2f}] | {'yes' if ok else 'no'} |")
    L.append("")

    # ---- secondary: every scenario
    L += ["## Secondary: all main scenarios (mean ± sd over units; Wilcoxon two-sided, Holm "
          "over the 10 baselines, vs FedAgain and vs FedAgain-l0.5)", ""]
    for cell in sorted(t, key=lambda c: (c[0] != "clinical", c[0], c[1], c[2])):
        n_exp = expected_units(cell[0])
        L += [f"### {cell[0]} / {cell[1]} / rho = {cell[2]}", "",
              "| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |",
              "|---|---|---|---|---|---|"]
        adj = {}
        for ref in (FA, FA5):
            ps, names = [], []
            for b in BASELINES:
                if ref in t[cell] and b in t[cell]:
                    _, x, y = paired(t[cell][ref], t[cell][b])
                    if len(x) == n_exp and len(x) > 0:
                        d = x - y
                        ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
                        names.append(b)
            for b, pa in zip(names, holm(ps) if ps else []):
                adj[(ref, b)] = pa
        oracle = t[cell].get("FedAvgOracle")
        for m in MAIN + (["FedAvgOracle"] if oracle else []):
            v = list(t[cell].get(m, {}).values())
            if not v:
                continue
            a1, a2 = adj.get((FA, m)), adj.get((FA5, m))
            L.append(f"| {m} | {len(v)}/{n_exp} | {np.mean(v):.1f} | {np.std(v, ddof=1) if len(v) > 1 else 0:.1f} | "
                     f"{fmt(a1, 3)} | {fmt(a2, 3)} |")
        L.append("")

    # ---- detection and concentration
    L += ["## FedAgain weights: detection AUROC (final round) and n_eff = 1/sum w^2", "",
          "| method | dataset | attack | rho | n | AUROC mean | perfect (=1) | n_eff mean |",
          "|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in runs:
        if r["method"] in (FA, FA5) and r["phase"] in ("F1", "F2", "F3", "F4", "F5", "F6") and r["neff"]:
            g[(r["method"], r["dataset"], r["attack"], r["rho"])].append(r)
    for k in sorted(g):
        rs = g[k]
        au = [r["auroc"] for r in rs if r["auroc"] is not None]
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(rs)} | {fmt(np.mean(au) if au else None, 2)} | "
                 f"{sum(a == 1.0 for a in au)}/{len(au)} | {np.mean([r['neff'] for r in rs]):.1f} |")
    L.append("")

    # ---- supplementary blocks
    L += ["## Supplementary blocks (means over units)", ""]
    for ph in ("FSa", "FSb", "FSc", "FSd", "FSe", "FSf", "FSg"):
        rounds = BQ.P20_ROUNDS if ph == "FSg" else 10
        ts = table(runs, phase={ph}, rounds=rounds)
        if not ts:
            L += [f"### {ph}: no runs yet", ""]
            continue
        L += [f"### {ph}", "", "| cell | method | n | mean | sd |", "|---|---|---|---|---|"]
        for cell in sorted(ts):
            for m, v in sorted(ts[cell].items()):
                v = list(v.values())
                L.append(f"| {cell[0]} {cell[1]} rho={cell[2]} | {m} | {len(v)} | {np.mean(v):.1f} | "
                         f"{np.std(v, ddof=1) if len(v) > 1 else 0:.1f} |")
        L.append("")

    with open(os.path.join(out_dir, "final.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print(f"... -> {os.path.join(out_dir, 'final.md')}")


if __name__ == "__main__":
    main()
