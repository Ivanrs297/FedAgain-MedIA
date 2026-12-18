"""Job list of the experiment set (2,082 runs: final_jobs 1,932 + lfp_jobs 150). Writes results_v2/queue.json.

Protocol: specimen-disjoint data and client validation splits, 10 rounds. Methods: ten
baselines, FedAgain with lambda = 0 and 0.5, and FedAvgOracle (FedAvg on the benign clients).
Seeds 42-46 on the kidney-stone datasets, 42-44 on the real federations and in blocks FS*.
  F1 clinical clean rho=0                                             (180)
  F2 clinical label flip rho {0.3,0.5,0.6} + oracle                   (585)
  F3 clinical endoscopic corr. severity 3, rho {0.3,0.6}                    (360)
  F4 clinical endoscopic corr. severity 5, rho {0.3,0.6}                    (360)
  F5 KIDNEY_MULTISITE, label flip rho {0,0.3,0.6} + oracle            (114)
  F6 Fed-ISIC2019, label flip rho {0,0.34,0.5} + oracle               (114)
  FSa trust ablation (E only / D only), label flip rho {0.3,0.6}       (36)
  FSb normalization (softmax tau=0.5 / rank), label flip rho=0.6       (18)
  FSc epsilon {1e-8,1e-4,1e-2}, label flip rho=0.6                     (27)
  FSd lambda {0.25,0.75}: clinical label flip 0.6, multi-site/ISIC rho=0 (30)
  FSe RFLPA/BOBA root 2/class and corrupted root, label flip rho=0.3   (36)
  FSf BOBA with the true f (3 / 4), label flip rho {0.3,0.6}           (18)
  FSg 30 rounds, FedAvg/FedBN/FedMedian/FedAgain, label flip rho=0.6   (36)
  FSh additive trust score 1/(E+D+eps), label flip rho {0.3,0.6}       (18, added after the analysis)
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.tracking import make_run_key  # noqa: E402

CLINICAL = ("DAUDON_MIX", "JONATHAN_MIX", "MYSTONE")
ROOT_STRATEGIES = ("RFLPA", "BOBA")   # they need a clean server-side root set
P13_CLIENTS = 6    # Fed-ISIC2019: one client per centre
P16_SEVERITY = 5
P19_MAX_F = 4      # BOBA: n - f > c - 1 with n = 10 clients, c = 6 classes
P20_ROUNDS = 30
FINAL_BASELINES = ("FedAvg", "FedProx", "FedMedian", "Bulyan", "FedBN", "Scaffold",
                   "MOON", "FedDyn", "RFLPA", "BOBA")
FINAL_FA = (dict(trust_ema=0.5), dict(trust_ema=0.5, mix=0.5))
FINAL_METHODS = [(s, {}) for s in FINAL_BASELINES] + [("FedAgain", v) for v in FINAL_FA]
FINAL_SEEDS_CLINICAL = (42, 43, 44, 45, 46)
FINAL_SEEDS = (42, 43, 44)
FINAL_LF_RHOS = (0.3, 0.5, 0.6)
FINAL_IMG_RHOS = (0.3, 0.6)
FINAL_MS_RHOS = (0.0, 0.3, 0.6)
FINAL_ISIC_RHOS = (0.0, 0.34, 0.5)

# FSi: label-flip protocol study (added after the final set had been analysed).
# NOT part of final_jobs(), so analyze_final.py is unaffected.
# Question: does FedAgain's advantage under label flipping depend on (i) every
# label of a poisoned client being flipped and (ii) the flip also reaching the
# client's validation split, where E_k is measured?
# Design, fixed before any of these runs: the 3 kidney-stone datasets x seeds
# 42-46, specimen-disjoint client validation, as the final set.
#   (a) flip 25% and 50% of the labels (validation flipped at the same rate),
#       rho = 0.6, for FedAgain (final), FedAvg, FedMedian and RFLPA (the
#       strongest baseline at rho = 0.6 with every label flipped);
#   (b) flip 100% of the training labels with clean validation labels,
#       FedAgain only (no baseline uses the client validation split, so their
#       100% runs of the final set are the reference), rho = 0.3 and 0.6.
# The 100%-flip runs of the final set (phase F2) are the reference row.
# Analysis: analysis/analyze_lf_protocol.py; every number is reported.
LFP_STRATEGIES = ("FedAgain", "FedAvg", "FedMedian", "RFLPA")
LFP_RATIOS = (0.25, 0.5)
LFP_RHO = 0.6
LFP_CLEAN_RHOS = (0.3, 0.6)


def tracker_config(o):
    """Mirror of main.py's tracker_config for a set of config overrides."""
    fa = o["STRATEGY"] == "FedAgain"
    root = o["STRATEGY"] in ROOT_STRATEGIES
    return {
        "strategy": o["STRATEGY"], "dataset": o["DATASET"],
        "data_distribution": o["DATA_DISTRIBUTION"], "num_clients": o["NUM_CLIENTS"],
        "num_rounds": o["NUM_ROUNDS"], "local_epochs": o["LOCAL_EPOCHS"],
        "corrupt_clients": o["CORRUPT_CLIENTS"], "corrupt_ratio": o["CORRUPT_CLIENT_RATIO"],
        "corruption_severity": o["CORRUPTION_SEVERITY"], "poison_mode": o["POISON_MODE"],
        "label_flip_ratio": o.get("LABEL_FLIP_RATIO", 1.0),
        "label_flip_val": o.get("LABEL_FLIP_VAL", "poisoned"),
        "trust_mode": o["FEDAGAIN_TRUST_MODE"] if fa else "",
        "trust_alpha": o["FEDAGAIN_ALPHA"] if fa else "",
        "trust_beta": o["FEDAGAIN_BETA"] if fa else "",
        "epsilon": o["FEDAGAIN_EPSILON"] if fa else "",
        "norm_mode": o["FEDAGAIN_NORM_MODE"] if fa else "",
        "norm_temperature": o["FEDAGAIN_NORM_TEMPERATURE"] if fa else "",
        "mix_lambda": o["FEDAGAIN_MIX_LAMBDA"] if fa else "",
        "local_bn": o.get("FEDAGAIN_LOCAL_BN", False) if fa else "",
        "trust_ema": o.get("FEDAGAIN_TRUST_EMA", 0.0) if fa else "",
        "e_mode": o.get("FEDAGAIN_E_MODE", "loss") if fa else "",
        "d_mode": o.get("FEDAGAIN_D_MODE", "float") if fa else "",
        "weight_cap": o.get("FEDAGAIN_WEIGHT_CAP", 0.0) if fa else "",
        "boba_f": o.get("BOBA_NUM_BYZ", 2) if o["STRATEGY"] == "BOBA" else "",
        "val_split": o.get("VAL_SPLIT_MODE", "random"),
        "root_per_class": o["SERVER_ROOT_PER_CLASS"] if root else "",
        "root_mode": o["SERVER_ROOT_MODE"] if root else "",
        "root_site": o["SERVER_ROOT_SITE"] if root else "",
        "seed": o["SEED"],
    }


def overrides(strategy, dataset, distribution, rho, seed, poison="image",
              trust_mode="combined_mult", alpha=1.0, beta=1.0, eps=1e-6,
              norm="sum_to_one", tau=1.0, mix=0.0, clients=10, rounds=10, epochs=1,
              severity=3, root_per_class=20, root_mode="clean", root_site="",
              local_bn=False, trust_ema=0.0, e_mode="loss", d_mode="float",
              weight_cap=0.0, boba_f=2, val_split="random", lf_ratio=1.0,
              lf_val="poisoned"):
    """Complete config override set: every key a run depends on is explicit, so
    nothing leaks from whatever state config.py is in."""
    return {
        "STRATEGY": strategy, "DATASET": dataset, "DATA_DISTRIBUTION": distribution,
        "NUM_CLIENTS": clients, "NUM_ROUNDS": rounds, "LOCAL_EPOCHS": epochs,
        "CORRUPT_CLIENTS": rho > 0, "CORRUPT_CLIENT_RATIO": rho,
        "CORRUPTION_SEVERITY": severity, "POISON_MODE": poison, "LABEL_FLIP_RATIO": lf_ratio,
        "FEDAGAIN_TRUST_MODE": trust_mode, "FEDAGAIN_ALPHA": alpha, "FEDAGAIN_BETA": beta,
        "FEDAGAIN_EPSILON": eps, "FEDAGAIN_NORM_MODE": norm,
        "FEDAGAIN_NORM_TEMPERATURE": tau, "FEDAGAIN_MIX_LAMBDA": mix,
        "FEDAGAIN_LOG_TRUST": strategy == "FedAgain",
        "SERVER_ROOT_PER_CLASS": root_per_class, "SERVER_ROOT_MODE": root_mode,
        "SERVER_ROOT_SITE": root_site,
        "SEED": seed,
        # Only sent when not the default.
        **({"FEDAGAIN_LOCAL_BN": True} if local_bn else {}),
        **({"FEDAGAIN_TRUST_EMA": trust_ema} if trust_ema else {}),
        **({"FEDAGAIN_E_MODE": e_mode} if e_mode != "loss" else {}),
        **({"FEDAGAIN_WEIGHT_CAP": weight_cap} if weight_cap else {}),
        **({"BOBA_NUM_BYZ": boba_f} if boba_f != 2 else {}),
        **({"VAL_SPLIT_MODE": val_split} if val_split != "random" else {}),
        **({"LABEL_FLIP_VAL": lf_val} if lf_val != "poisoned" else {}),
        # D_k mode: always explicit for FedAgain (default changed 2026-11-29).
        **({"FEDAGAIN_D_MODE": d_mode} if strategy == "FedAgain" else {}),
    }


def final_jobs():
    """{run key: (block, overrides)}."""
    out = {}

    def add(phase, s, ds, rho, seed, **kw):
        dist = "non-iid-label" if ds in CLINICAL else "natural"
        if ds == "FED_ISIC2019":
            kw.setdefault("clients", P13_CLIENTS)
        o = overrides(s, ds, dist, rho, seed, val_split="group", **kw)
        k = make_run_key(tracker_config(o))
        out.setdefault(k, (phase, o))      # first phase wins (shared oracle runs)

    lf = dict(poison="label_flip")
    for seed in FINAL_SEEDS_CLINICAL:
        for ds in CLINICAL:
            for s, v in FINAL_METHODS:
                for rho in FINAL_LF_RHOS:
                    add("F2", s, ds, rho, seed, **lf, **v)
                add("F1", s, ds, 0.0, seed, **v)
                for rho in FINAL_IMG_RHOS:
                    add("F3", s, ds, rho, seed, **v)
                    add("F4", s, ds, rho, seed, severity=P16_SEVERITY, **v)
            # Oracle: benign clients only, so one run per rho serves every attack.
            for rho in sorted(set(FINAL_LF_RHOS + FINAL_IMG_RHOS)):
                add("F2", "FedAvgOracle", ds, rho, seed)
    for seed in FINAL_SEEDS:
        for ds, rhos, ph in (("FED_ISIC2019", FINAL_ISIC_RHOS, "F6"),
                             ("KIDNEY_MULTISITE", FINAL_MS_RHOS, "F5")):
            for s, v in FINAL_METHODS:
                for rho in rhos:
                    add(ph, s, ds, rho, seed, **lf, **v)
            for rho in rhos[1:]:
                add(ph, "FedAvgOracle", ds, rho, seed)
            for lam in (0.25, 0.75):
                add("FSd", "FedAgain", ds, 0.0, seed, trust_ema=0.5, mix=lam, **lf)
        for ds in CLINICAL:
            fa = FINAL_FA[0]
            for tm in ("benchmark_only", "divergence_only"):
                for rho in (0.3, 0.6):
                    add("FSa", "FedAgain", ds, rho, seed, trust_mode=tm, **lf, **fa)
            # FSh, added after the analysis of the other blocks.
            for rho in (0.3, 0.6):
                add("FSh", "FedAgain", ds, rho, seed, trust_mode="additive", **lf, **fa)
            for norm, tau in (("softmax", 0.5), ("rank", 1.0)):
                add("FSb", "FedAgain", ds, 0.6, seed, norm=norm, tau=tau, **lf, **fa)
            for eps in (1e-8, 1e-4, 1e-2):
                add("FSc", "FedAgain", ds, 0.6, seed, eps=eps, **lf, **fa)
            for lam in (0.25, 0.75):
                add("FSd", "FedAgain", ds, 0.6, seed, trust_ema=0.5, mix=lam, **lf)
            for s in ROOT_STRATEGIES:
                for v in (dict(root_per_class=2), dict(root_mode="corrupted")):
                    add("FSe", s, ds, 0.3, seed, **lf, **v)
            for rho in (0.3, 0.6):
                add("FSf", "BOBA", ds, rho, seed, boba_f=min(int(round(rho * 10)), P19_MAX_F), **lf)
            for s, v in (("FedAvg", {}), ("FedBN", {}), ("FedMedian", {}), ("FedAgain", fa)):
                add("FSg", s, ds, 0.6, seed, rounds=P20_ROUNDS, **lf, **v)
    return out


def lfp_jobs():
    """The FSi label-flip protocol study: {key: ("FSi", overrides)}."""
    out = {}

    def add(s, ds, rho, seed, **kw):
        v = dict(FINAL_FA[0]) if s == "FedAgain" else {}
        o = overrides(s, ds, "non-iid-label", rho, seed, poison="label_flip",
                      val_split="group", **v, **kw)
        out[make_run_key(tracker_config(o))] = ("FSi", o)

    for seed in FINAL_SEEDS_CLINICAL:
        for ds in CLINICAL:
            for r in LFP_RATIOS:
                for s in LFP_STRATEGIES:
                    add(s, ds, LFP_RHO, seed, lf_ratio=r)
            for rho in LFP_CLEAN_RHOS:
                add("FedAgain", ds, rho, seed, lf_val="clean")
    return out


def main():
    out = os.path.join(ROOT, "results_v2", "queue.json")
    jobs = [{"key": k, "phase": p, "overrides": o} for k, (p, o) in {**final_jobs(), **lfp_jobs()}.items()]
    with open(out, "w") as f:
        json.dump(jobs, f, indent=1)
    print(f"{len(jobs)} jobs -> {out}")


if __name__ == "__main__":
    main()
