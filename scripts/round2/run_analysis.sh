#!/usr/bin/env bash
# Analysis of the experiment set: the pre-specified tests and the tables, figures
# and numbers of the manuscript.
set -e
cd "$(dirname "$0")/../.."
export FEDAGAIN_RESULTS_DIR=results_v2 FEDAGAIN_DATA_VERSION=v2
python3 analysis/analyze_final.py   # -> results_v2/analysis/final/{final.md, final_runs.csv}
python3 analysis/paper_final.py     # -> results_v2/analysis/final/paper/{*.tex, numbers.json, figures/}
python3 analysis/analyze_lf_protocol.py   # block FSi -> results_v2/analysis/lf_protocol/lf_protocol.md
