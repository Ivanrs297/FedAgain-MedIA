# FedAgain

Code, run logs and analysis scripts for the manuscript

> *FedAgain: Trust-Aware Federated Learning Robust to Corrupted Clients in
> Endoscopic Kidney Stone Recognition*

Every result of the manuscript and of its Supplementary Material comes from **one
experiment set of 2,082 runs**: 1,914 runs of a frozen protocol, with an analysis
specified before it was run, and 168 runs added afterwards (18 of an additive
trust rule and 150 that vary the label-flipping protocol, block FSi). All the run logs are shipped here.

**The tables and figures of results regenerate offline from these logs (Section 5).** No
data, no GPU and no re-training are needed to check the reported numbers.
Re-running the experiments themselves needs the datasets (Section 2) and a GPU.

The package is self-contained: run every command **from this folder**.

```
.
├── README.md                    # this guide
├── requirements.txt
├── main.py, config.py           # federated loop (all strategies) + configuration
├── src/                         # model, data, corruption / label flipping, clients, strategies, tracker
├── scripts/
│   ├── build_specimen_splits.py # rebuilds the specimen-disjoint splits (Section 2.1)
│   ├── build_fed_isic2019.py    # preprocesses Fed-ISIC2019 (Section 2.2)
│   └── round2/                  # job list, resumable runner, analysis entry point
├── analysis/
│   ├── analyze_final.py         # pre-specified analysis (H1-H3 + secondary), Section 5
│   ├── paper_final.py           # every table / figure / number of the manuscript
│   └── _datasets.py             # shared paths and labels
├── tests/                       # unit tests (no data needed)
├── results_v2/                  # logs of the 2,082 runs + the analysis outputs
└── data_splits_checksums/       # SHA-256 of the split files (no file names published)
```

---

## 1. Environment

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install --no-deps "git+https://github.com/Ivanrs297/endoscopycorruptions@eaff1c4a79d69e26498943659bca79db663b5fb4"
python tests/test_trust.py        # trust formulations and normalizations
python tests/test_tracking.py     # resilient experiment tracker
python tests/test_corruption.py   # image-corruption pipeline (regression test)
```

Tested with Python 3.13. A CUDA GPU is used automatically when present.
Everything also runs on CPU, only slower. Each experiment is a short federated
run (ResNet-18, 10 clients, 6 on Fed-ISIC2019, 10 rounds, a few minutes on one GPU).

---

## 2. Data

| Dataset | Role | Availability |
|---|---|---|
| A, Michel Daudon | kidney stones | **Private.** Not redistributable; available from the data owners under a data-sharing agreement. |
| B, Jonathan El-Beze | kidney stones | **Private**, as above. |
| C, MyStone | kidney stones | Public; obtain it from its original publication. |
| Fed-ISIC2019 | real six-centre federation | Public (ISIC 2019 challenge, FLamby split); see Section 2.2. |

Command-line dataset names are `DAUDON_MIX`, `JONATHAN_MIX`, `MYSTONE`,
`KIDNEY_MULTISITE` (the three kidney-stone collections as three sites) and
`FED_ISIC2019`.

### 2.1 Specimen-disjoint splits

The manuscript evaluates on train/test splits in which **no stone specimen
appears on both sides**. The partitions released with the private datasets are
patch-disjoint but not specimen-disjoint. Because the split files list the file
names and specimen identifiers of the private datasets, **they are not
published**. Instead, they are rebuilt deterministically from the data:

```bash
python scripts/build_specimen_splits.py          # writes data/splits/*_v2.csv
(cd data/splits && sha256sum -c ../../data_splits_checksums/SHA256SUMS_v2.txt)
```

All files must report `OK`; the rebuilt splits are then byte-identical to the
ones used in the manuscript. For MyStone, the released split is kept,
restricted to its 256x256 patches. The release also contains full frames and
segmentation masks, which are not used.

Inside each client, the validation split on which FedAgain computes its
benchmark error is also specimen-disjoint (lesion-disjoint on Fed-ISIC2019).
It is drawn by `src/dataset.py:_group_val_split` (`VAL_SPLIT_MODE="group"`,
run-key tag `_vgrp`).

### 2.2 Fed-ISIC2019

Download the ISIC 2019 training images, ground truth and metadata from the ISIC
archive, and the FLamby centre/split file (`fed_isic2019_split.csv`, from the
FLamby repository). Then preprocess them as FLamby does, shorter side resized to
224 px:

```bash
python scripts/build_fed_isic2019.py   # see its docstring for the expected layout
```

Each of the six centres is one client. The test split is FLamby's. The ISIC
`lesion_id` (from the metadata file) groups the images of one lesion, which
keeps each client's validation split lesion-disjoint.

---

## 3. How a single experiment works

Every run is fully specified by a JSON set of configuration overrides, so
`config.py` is never edited. For example, FedAgain with 60% label-flipping
clients:

```bash
FEDAGAIN_DATA_VERSION=v2 FEDAGAIN_CONFIG_OVERRIDES='{"STRATEGY": "FedAgain",
  "DATASET": "DAUDON_MIX", "DATA_DISTRIBUTION": "non-iid-label",
  "NUM_CLIENTS": 10, "NUM_ROUNDS": 10, "CORRUPT_CLIENTS": true,
  "CORRUPT_CLIENT_RATIO": 0.6, "POISON_MODE": "label_flip",
  "FEDAGAIN_TRUST_EMA": 0.5, "VAL_SPLIT_MODE": "group", "SEED": 42}' python main.py
```

The exact overrides of all 2,082 runs are in `results_v2/queue.json`.

Strategy names (`STRATEGY`): `FedAgain`; the ten baselines `FedAvg`, `FedProx`,
`FedMedian`, `Bulyan`, `FedBN`, `Scaffold`, `MOON`, `FedDyn`, `RFLPA` and `BOBA`;
and the reference `FedAvgOracle` (`FedAvg` on the benign clients only).

The tracker (`src/tracking.py`) derives a run key from the configuration and
writes, incrementally:

- `results_v2/runs/<key>.json`: configuration and final metrics, including
  per-subtype sensitivity and specificity, balanced accuracy, the confusion
  matrix and per-site accuracy;
- `results_v2/rounds/<key>.csv`: per-round accuracy;
- for FedAgain, `results_v2/trust_scores/by_run/<key>.csv`: per-round E_k, D_k
  and aggregation weights.

Completed runs are skipped on re-launch.

**The method.** FedAgain (`src/strategies/fedagain.py`) works as follows:

- trust score T_k = 1 / (E_k * D_k + eps), with D_k over the floating-point
  model entries;
- sum-to-one normalization;
- moving average of the weights over rounds (`FEDAGAIN_TRUST_EMA=0.5`);
- optional mixing with the data-size weight (`FEDAGAIN_MIX_LAMBDA`; the
  manuscript reports 0 and 0.5).

The benign-only reference is the strategy `FedAvgOracle`.

## 4. Re-running the whole study

`results_v2/queue.json` is the complete job list of the final set. It is
organized in blocks: F1 to F6 for the main protocol and FSa to FSi for the
supplementary studies, inventoried in Supplementary Table S8. To re-run it
from scratch:

```bash
mv results_v2 results_v2_shipped && mkdir results_v2
cp results_v2_shipped/queue.json results_v2/
PYTHON=python3 scripts/round2/launch.sh       # resumable; status in results_v2/QUEUE_STATUS.md
```

The runner retries failed jobs and can be paused with
`touch results_v2/PAUSE`. At the end it runs `scripts/round2/run_analysis.sh`.

Training on a GPU is not bit-wise reproducible, so re-run numbers differ
slightly from the shipped ones; the conclusions should not.

---

## 5. Regenerating the tables and figures (offline)

```bash
bash scripts/round2/run_analysis.sh
```

It takes well under a minute on a CPU and runs three analyses:

1. **`analysis/analyze_final.py`, the pre-specified analysis.** It writes
   `results_v2/analysis/final/final.md`, which contains:
   - hypothesis H1 (label flipping with 60% poisoned clients: FedAgain versus
     each baseline, one-sided paired Wilcoxon with Holm correction);
   - H2 (cost without corruption, bootstrap CI);
   - H3 (the mixing trade-off);
   - every secondary comparison, the detection AUROC and the effective number
     of clients.

   This script was written and committed to version control before the final
   set was run, and has not been changed since (its header still says
   "pre-registered"; the record is internal, not a public registry, so the manuscript
   says "pre-specified"). Its SHA-256 is
   `9d629b5099f6bc76f2e11ad21679660bd8df86770756356d85bfcdf800dd39a4`, and it
   was committed in the development repository on 2026-12-07 at 16:19 (UTC-6).
2. **`analysis/paper_final.py`.** It writes `results_v2/analysis/final/paper/`:
   the LaTeX rows of every table, `numbers.json` (every number quoted in the
   text), and `figures/`.
3. **`analysis/analyze_lf_protocol.py`, block FSi.** Flip rate (25%, 50%, 100%)
   and clean client validation labels under label flipping; its analysis was
   fixed in the script before the runs. It writes
   `results_v2/analysis/lf_protocol/lf_protocol.md` (Supplementary Section S4.8).

| Manuscript | Output |
|---|---|
| Tables 1-5, Figs. 1-3 (method, datasets, corruption set) | descriptive, no results; the corruption functions of Table 5 are set in `src/dataset.py` |
| Table 6 (image corruption) | `paper/tab_image.tex` |
| Table 7 (summary of findings) | `paper/tab_summary.tex` |
| Table 8 (server root set, BOBA's f) | `paper/tab_root.tex`, `paper/tab_bobaf.tex` |
| Table 9 (label flipping, H1) | `paper/tab_labelflip.tex` (+ `final.md`, H1) |
| Table 10 (trust-score ablation) | `paper/supp_ablation.tex` |
| Table 11 (real federations) | `paper/tab_real.tex` |
| Table 12 (clinical metrics) | `paper/tab_clinical.tex` |
| Table 13 (detection AUROC) | `paper/tab_detection.tex` |
| Fig. 4 and Fig. S3 (data samples, corruption examples; need the public data) | `python analysis/fig_data_examples.py` |
| Fig. 5 (label-flipping curves) | `paper/figures/label_flip_final.png` |
| Fig. 6 (30 rounds) | `paper/figures/rounds_final.png` |
| Fig. 7 (mixing weight) | `paper/figures/lambda_tradeoff.png` |
| Fig. S2 (trust-weight dynamics) | `paper/figures/trust_rounds_final.png` |
| Tables S1-S5 (supplementary studies) | `paper/supp_{norm,eps,lambda,rounds,neff}.tex` |
| Tables S6-S7 (flip rate, clean validation labels) | `results_v2/analysis/lf_protocol/lf_protocol.md` |
| Table S8 (inventory of the runs) | `results_v2/queue.json` (blocks F1-F6, FSa-FSi) |
| Tables S9-S11 (per-subtype metrics) | `paper/supp_subtypes.tex` |
| Table S12 (hyper-parameters) | `config.py` + the overrides in `results_v2/queue.json` |
| H2, H3 and the numbers in the text | `final.md`, `paper/numbers.json` |

The shipped outputs are exactly what these commands produce from the
shipped logs: after `bash scripts/round2/run_analysis.sh` in a fresh clone,
`git status` shows no change.

---

## 6. Development history

The method was developed on earlier versions of these data and of the
protocol, before it was frozen. Supplementary Section S9 lists every decision
of that phase. Its runs are not used for any reported number and are not
shipped.

## 7. Method entry points (for code review)

| What | Where |
|---|---|
| FedAgain aggregation (trust, normalization, moving average, mixing) | `src/strategies/fedagain.py`, `src/strategies/trust.py` |
| Benchmark error E_k (client side) | `main.py` |
| Divergence D_k on floating-point entries | `main.py` (FedAgain set-up), `src/strategies/trust.py` |
| Label flipping / image corruption of a client | `src/dataset.py` (`LabelFlipDataset`, `CorruptedDataset`) |
| Specimen-disjoint client validation split | `src/dataset.py` (`_group_val_split`) |
| Baselines | `main.py` (aggregation of every baseline, incl. FedMedian, Bulyan, FedBN, RFLPA, BOBA, Oracle), `src/client.py` (local training of FedProx, SCAFFOLD, MOON, FedDyn) |

## 8. Citation

See `CITATION.cff`. Code: MIT license (`LICENSE`). The datasets keep their own
licenses: Fed-ISIC2019 is CC BY-NC, and the original publications of HAM10000,
BCN20000 and the MSK collection, and FLamby, should be cited.
