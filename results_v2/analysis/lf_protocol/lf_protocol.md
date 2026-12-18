# FSi: label-flip protocol study

Runs loaded: 300; missing: 0. Balanced accuracy (%), mean ± sd over 3 datasets × 5 seeds.

## A. Fraction of flipped labels (rho = 0.6, validation flipped at the same rate)

| flip | FedAgain | FedAvg | FedMedian | RFLPA | Oracle | FedAgain AUROC |
|---|---|---|---|---|---|---|
| 25% | 67.5 ± 8.8 (n=15) | 64.1 ± 10.3 (n=15) | 66.0 ± 7.4 (n=15) | 56.9 ± 10.8 (n=15) | 67.2 ± 10.2 (n=15) | 0.93 (10/15 = 1) |
| 50% | 67.0 ± 7.6 (n=15) | 60.9 ± 7.3 (n=15) | 62.5 ± 7.9 (n=15) | 56.2 ± 10.4 (n=15) | 67.2 ± 10.2 (n=15) | 0.97 (12/15 = 1) |
| 100% | 58.4 ± 13.6 (n=15) | 35.5 ± 9.8 (n=15) | 41.5 ± 10.7 (n=15) | 49.3 ± 6.8 (n=15) | 67.2 ± 10.2 (n=15) | 0.97 (14/15 = 1) |

FedAgain minus baseline (one-sided Wilcoxon, Holm over the 3 baselines of each rate):

| flip | baseline | mean diff | wins | p | p (Holm) |
|---|---|---|---|---|---|
| 25% | FedAvg | +3.5 | 9/15 | 0.0603 | 0.121 |
| 25% | FedMedian | +1.5 | 10/15 | 0.227 | 0.227 |
| 25% | RFLPA | +10.7 | 13/15 | 0.000305 | 0.000916 |
| 50% | FedAvg | +6.1 | 13/15 | 0.000153 | 0.000305 |
| 50% | FedMedian | +4.5 | 14/15 | 0.000214 | 0.000305 |
| 50% | RFLPA | +10.7 | 15/15 | 3.05e-05 | 9.16e-05 |
| 100% | FedAvg | +22.9 | 13/15 | 0.000305 | 0.00061 |
| 100% | FedMedian | +16.9 | 14/15 | 0.000153 | 0.000458 |
| 100% | RFLPA | +9.1 | 11/15 | 0.00903 | 0.00903 |

Per dataset (FedAgain):

- 25%: DAUDON_MIX 71.5, JONATHAN_MIX 74.9, MYSTONE 56.2
- 50%: DAUDON_MIX 70.1, JONATHAN_MIX 73.2, MYSTONE 57.5
- 100%: DAUDON_MIX 62.9, JONATHAN_MIX 69.4, MYSTONE 42.9

## B. Every training label flipped, validation labels clean

| rho | FedAgain, val. flipped | FedAgain, val. clean | AUROC flipped | AUROC clean | clean − flipped (p, two-sided) |
|---|---|---|---|---|---|
| 0.3 | 67.1 ± 7.9 (n=15) | 64.2 ± 7.2 (n=15) | 1.00 (15/15 = 1) | 0.90 (6/15 = 1) | -2.9, 3/15 higher, p=0.0302 |
| 0.6 | 58.4 ± 13.6 (n=15) | 39.1 ± 14.3 (n=15) | 0.97 (14/15 = 1) | 0.59 (0/15 = 1) | -19.3, 1/15 higher, p=0.00201 |

FedAgain (clean validation) minus baseline at 100% flip (one-sided Wilcoxon, Holm over 3):

| rho | baseline | baseline bacc | mean diff | wins | p | p (Holm) |
|---|---|---|---|---|---|---|
| 0.3 | FedAvg | 56.3 ± 10.5 (n=15) | +7.9 | 9/15 | 0.0128 | 0.0256 |
| 0.3 | FedMedian | 66.2 ± 8.7 (n=15) | -2.0 | 6/15 | 0.924 | 0.924 |
| 0.3 | RFLPA | 57.1 ± 10.0 (n=15) | +7.2 | 13/15 | 0.000153 | 0.000458 |
| 0.6 | FedAvg | 35.5 ± 9.8 (n=15) | +3.6 | 9/15 | 0.3 | 0.899 |
| 0.6 | FedMedian | 41.5 ± 10.7 (n=15) | -2.4 | 6/15 | 0.738 | 1 |
| 0.6 | RFLPA | 49.3 ± 6.8 (n=15) | -10.2 | 4/15 | 0.985 | 1 |

Per dataset (FedAgain, clean validation):

- rho=0.3: DAUDON_MIX 66.1, JONATHAN_MIX 70.1, MYSTONE 56.5
- rho=0.6: DAUDON_MIX 36.8, JONATHAN_MIX 42.2, MYSTONE 38.3
