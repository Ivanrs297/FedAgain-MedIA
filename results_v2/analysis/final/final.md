# Final set: pre-registered analysis

Completed 1932 / 1932 final-set runs. Metric: balanced accuracy (%), test set, last round. Unit: (dataset, seed).

## H1: label flip rho = 0.6, clinical (FedAgain > each baseline, one-sided, Holm)

| baseline | mean diff | median diff | wins | p | p Holm | H1 |
|---|---|---|---|---|---|---|
| FedAvg | +22.86 | +20.00 | 13/15 | 0.0003 | 0.0015 | holds |
| FedProx | +20.09 | +24.16 | 13/15 | 0.0008 | 0.0015 | holds |
| FedMedian | +16.90 | +17.74 | 14/15 | 0.0002 | 0.0012 | holds |
| Bulyan | +13.98 | +14.42 | 13/15 | 0.0002 | 0.0015 | holds |
| FedBN | +17.04 | +21.17 | 14/15 | 0.0002 | 0.0015 | holds |
| Scaffold | +13.38 | +12.49 | 13/15 | 0.0003 | 0.0015 | holds |
| MOON | +20.14 | +16.26 | 13/15 | 0.0004 | 0.0015 | holds |
| FedDyn | +34.04 | +36.58 | 15/15 | 0.0000 | 0.0003 | holds |
| RFLPA | +9.10 | +8.30 | 11/15 | 0.0090 | 0.0090 | holds |
| BOBA | +14.48 | +13.25 | 15/15 | 0.0000 | 0.0003 | holds |

## H2: clinical rho = 0, FedAgain - FedAvg (margin +-2.0)

mean diff +0.22, 95% CI [-2.51, +2.95] -> **inconclusive**

## H3: lambda = 0.5 minus lambda = 0

| cell | predicted | n | mean diff | 95% CI | sign as predicted |
|---|---|---|---|---|---|
| FED_ISIC2019 clean rho=0.0 | >0 | 3 | +17.45 | [+15.70, +18.36] | yes |
| KIDNEY_MULTISITE clean rho=0.0 | >0 | 3 | -1.14 | [-8.15, +3.85] | no |
| clinical label_flip rho=0.6 | <0 | 15 | -10.91 | [-18.29, -4.46] | yes |

## Secondary: all main scenarios (mean ± sd over units; Wilcoxon two-sided, Holm over the 10 baselines, vs FedAgain and vs FedAgain-l0.5)

### clinical / clean / rho = 0.0

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 68.4 | 7.5 | 1.000 | 1.000 |
| FedProx | 15/15 | 67.0 | 7.7 | 1.000 | 0.723 |
| FedMedian | 15/15 | 68.1 | 8.3 | 1.000 | 1.000 |
| Bulyan | 15/15 | 66.1 | 9.3 | 1.000 | 0.289 |
| FedBN | 15/15 | 69.0 | 7.0 | 1.000 | 1.000 |
| Scaffold | 15/15 | 65.9 | 7.7 | 1.000 | 0.092 |
| MOON | 15/15 | 69.9 | 6.2 | 1.000 | 1.000 |
| FedDyn | 15/15 | 56.6 | 18.4 | 0.034 | 0.001 |
| RFLPA | 15/15 | 64.9 | 11.1 | 0.963 | 0.241 |
| BOBA | 15/15 | 66.9 | 11.8 | 1.000 | 1.000 |
| FedAgain | 15/15 | 68.6 | 5.5 | — | — |
| FedAgain-l0.5 | 15/15 | 68.6 | 7.7 | — | — |

### clinical / label_flip / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 56.3 | 10.5 | 0.002 | 0.075 |
| FedProx | 15/15 | 55.2 | 9.8 | 0.001 | 0.050 |
| FedMedian | 15/15 | 66.2 | 8.7 | 0.169 | 0.831 |
| Bulyan | 15/15 | 58.2 | 8.9 | 0.002 | 0.542 |
| FedBN | 15/15 | 63.7 | 8.3 | 0.008 | 0.831 |
| Scaffold | 15/15 | 60.8 | 6.4 | 0.001 | 0.024 |
| MOON | 15/15 | 56.7 | 10.1 | 0.001 | 0.047 |
| FedDyn | 15/15 | 41.1 | 9.5 | 0.001 | 0.001 |
| RFLPA | 15/15 | 57.1 | 10.0 | 0.001 | 0.034 |
| BOBA | 15/15 | 64.1 | 10.3 | 0.036 | 0.831 |
| FedAgain | 15/15 | 67.1 | 7.9 | — | — |
| FedAgain-l0.5 | 15/15 | 64.4 | 7.7 | — | — |
| FedAvgOracle | 15/15 | 68.5 | 7.9 | — | — |

### clinical / label_flip / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 47.6 | 14.0 | 0.004 | 1.000 |
| FedProx | 15/15 | 46.5 | 15.2 | 0.001 | 1.000 |
| FedMedian | 15/15 | 55.2 | 10.8 | 0.002 | 0.851 |
| Bulyan | 15/15 | 49.3 | 14.8 | 0.003 | 1.000 |
| FedBN | 15/15 | 51.1 | 7.8 | 0.001 | 1.000 |
| Scaffold | 15/15 | 53.9 | 6.9 | 0.001 | 0.856 |
| MOON | 15/15 | 46.5 | 11.2 | 0.001 | 1.000 |
| FedDyn | 15/15 | 25.7 | 5.4 | 0.001 | 0.001 |
| RFLPA | 15/15 | 52.4 | 7.8 | 0.003 | 1.000 |
| BOBA | 15/15 | 48.8 | 14.7 | 0.002 | 1.000 |
| FedAgain | 15/15 | 63.2 | 10.8 | — | — |
| FedAgain-l0.5 | 15/15 | 48.8 | 7.6 | — | — |
| FedAvgOracle | 15/15 | 67.8 | 8.3 | — | — |

### clinical / label_flip / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 35.5 | 9.8 | 0.003 | 0.757 |
| FedProx | 15/15 | 38.3 | 10.8 | 0.003 | 0.657 |
| FedMedian | 15/15 | 41.5 | 10.7 | 0.002 | 0.844 |
| Bulyan | 15/15 | 44.4 | 10.8 | 0.003 | 1.000 |
| FedBN | 15/15 | 41.3 | 4.9 | 0.003 | 0.844 |
| Scaffold | 15/15 | 45.0 | 6.3 | 0.003 | 1.000 |
| MOON | 15/15 | 38.2 | 11.1 | 0.003 | 0.844 |
| FedDyn | 15/15 | 24.4 | 7.3 | 0.001 | 0.001 |
| RFLPA | 15/15 | 49.3 | 6.8 | 0.018 | 1.000 |
| BOBA | 15/15 | 43.9 | 13.4 | 0.001 | 0.917 |
| FedAgain | 15/15 | 58.4 | 13.6 | — | — |
| FedAgain-l0.5 | 15/15 | 47.5 | 14.9 | — | — |
| FedAvgOracle | 15/15 | 67.2 | 10.2 | — | — |

### clinical / sev3 / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 67.9 | 7.5 | 1.000 | 0.482 |
| FedProx | 15/15 | 67.7 | 6.7 | 1.000 | 0.319 |
| FedMedian | 15/15 | 68.0 | 7.4 | 1.000 | 0.482 |
| Bulyan | 15/15 | 66.1 | 10.2 | 0.087 | 0.129 |
| FedBN | 15/15 | 66.9 | 8.1 | 0.382 | 0.126 |
| Scaffold | 15/15 | 64.0 | 8.0 | 0.001 | 0.001 |
| MOON | 15/15 | 68.4 | 7.4 | 1.000 | 0.482 |
| FedDyn | 15/15 | 55.1 | 16.5 | 0.001 | 0.001 |
| RFLPA | 15/15 | 61.6 | 11.1 | 0.002 | 0.005 |
| BOBA | 15/15 | 67.6 | 7.2 | 1.000 | 0.482 |
| FedAgain | 15/15 | 69.6 | 7.9 | — | — |
| FedAgain-l0.5 | 15/15 | 69.9 | 6.6 | — | — |
| FedAvgOracle | 15/15 | 68.5 | 7.9 | — | — |

### clinical / sev3 / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 15/15 | 67.8 | 8.3 | — | — |

### clinical / sev3 / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 66.5 | 8.4 | 0.606 | 1.000 |
| FedProx | 15/15 | 65.6 | 7.6 | 0.606 | 1.000 |
| FedMedian | 15/15 | 65.1 | 8.4 | 0.333 | 1.000 |
| Bulyan | 15/15 | 64.6 | 7.6 | 0.082 | 1.000 |
| FedBN | 15/15 | 65.2 | 8.2 | 0.248 | 1.000 |
| Scaffold | 15/15 | 62.2 | 8.3 | 0.005 | 0.371 |
| MOON | 15/15 | 66.0 | 7.1 | 0.563 | 1.000 |
| FedDyn | 15/15 | 57.0 | 13.7 | 0.001 | 0.001 |
| RFLPA | 15/15 | 62.9 | 11.4 | 0.151 | 0.443 |
| BOBA | 15/15 | 64.3 | 7.7 | 0.277 | 1.000 |
| FedAgain | 15/15 | 67.0 | 8.6 | — | — |
| FedAgain-l0.5 | 15/15 | 65.7 | 10.4 | — | — |
| FedAvgOracle | 15/15 | 67.2 | 10.2 | — | — |

### clinical / sev5 / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 66.3 | 6.4 | 0.388 | 0.535 |
| FedProx | 15/15 | 65.9 | 6.7 | 0.388 | 0.438 |
| FedMedian | 15/15 | 67.7 | 8.1 | 0.599 | 0.934 |
| Bulyan | 15/15 | 66.2 | 9.2 | 0.506 | 0.831 |
| FedBN | 15/15 | 65.6 | 6.2 | 0.388 | 0.335 |
| Scaffold | 15/15 | 61.1 | 8.3 | 0.001 | 0.001 |
| MOON | 15/15 | 66.6 | 7.2 | 0.506 | 0.831 |
| FedDyn | 15/15 | 57.2 | 14.8 | 0.001 | 0.010 |
| RFLPA | 15/15 | 60.7 | 9.8 | 0.001 | 0.034 |
| BOBA | 15/15 | 66.3 | 6.9 | 0.388 | 0.542 |
| FedAgain | 15/15 | 68.6 | 8.2 | — | — |
| FedAgain-l0.5 | 15/15 | 67.8 | 6.4 | — | — |
| FedAvgOracle | 15/15 | 68.5 | 7.9 | — | — |

### clinical / sev5 / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 15/15 | 67.8 | 8.3 | — | — |

### clinical / sev5 / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 15/15 | 61.7 | 10.5 | 0.255 | 1.000 |
| FedProx | 15/15 | 61.0 | 9.1 | 0.255 | 1.000 |
| FedMedian | 15/15 | 60.7 | 5.4 | 0.014 | 0.446 |
| Bulyan | 15/15 | 60.3 | 9.2 | 0.032 | 1.000 |
| FedBN | 15/15 | 61.7 | 7.3 | 0.177 | 1.000 |
| Scaffold | 15/15 | 57.2 | 8.3 | 0.001 | 0.007 |
| MOON | 15/15 | 62.7 | 5.6 | 0.271 | 1.000 |
| FedDyn | 15/15 | 53.9 | 12.5 | 0.001 | 0.003 |
| RFLPA | 15/15 | 51.8 | 7.9 | 0.002 | 0.001 |
| BOBA | 15/15 | 62.4 | 9.4 | 0.271 | 1.000 |
| FedAgain | 15/15 | 64.8 | 7.8 | — | — |
| FedAgain-l0.5 | 15/15 | 63.6 | 5.6 | — | — |
| FedAvgOracle | 15/15 | 67.2 | 10.2 | — | — |

### FED_ISIC2019 / clean / rho = 0.0

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 53.7 | 2.5 | 1.000 | 1.000 |
| FedProx | 3/3 | 50.4 | 1.2 | 1.000 | 1.000 |
| FedMedian | 3/3 | 34.4 | 1.5 | 1.000 | 1.000 |
| Bulyan | 3/3 | 30.8 | 1.4 | 1.000 | 1.000 |
| FedBN | 3/3 | 51.6 | 1.4 | 1.000 | 1.000 |
| Scaffold | 3/3 | 47.0 | 2.1 | 1.000 | 1.000 |
| MOON | 3/3 | 49.5 | 1.3 | 1.000 | 1.000 |
| FedDyn | 3/3 | 28.3 | 9.7 | 1.000 | 1.000 |
| RFLPA | 3/3 | 40.6 | 8.1 | 1.000 | 1.000 |
| BOBA | 3/3 | 13.3 | 1.4 | 1.000 | 1.000 |
| FedAgain | 3/3 | 28.6 | 0.4 | — | — |
| FedAgain-l0.5 | 3/3 | 46.1 | 1.4 | — | — |

### FED_ISIC2019 / label_flip / rho = 0.34

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 24.7 | 26.0 | 1.000 | 1.000 |
| FedProx | 3/3 | 22.3 | 21.9 | 1.000 | 1.000 |
| FedMedian | 3/3 | 21.3 | 8.2 | 1.000 | 1.000 |
| Bulyan | 3/3 | 19.2 | 7.4 | 1.000 | 1.000 |
| FedBN | 3/3 | 24.3 | 23.0 | 1.000 | 1.000 |
| Scaffold | 3/3 | 21.9 | 14.1 | 1.000 | 1.000 |
| MOON | 3/3 | 11.8 | 4.6 | 1.000 | 1.000 |
| FedDyn | 3/3 | 18.9 | 4.9 | 1.000 | 1.000 |
| RFLPA | 3/3 | 12.6 | 0.0 | 1.000 | 1.000 |
| BOBA | 3/3 | 13.0 | 0.9 | 1.000 | 1.000 |
| FedAgain | 3/3 | 24.9 | 0.7 | — | — |
| FedAgain-l0.5 | 3/3 | 22.6 | 12.9 | — | — |
| FedAvgOracle | 3/3 | 34.5 | 11.4 | — | — |

### FED_ISIC2019 / label_flip / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 14.9 | 8.7 | 1.000 | 1.000 |
| FedProx | 3/3 | 19.8 | 12.6 | 1.000 | 1.000 |
| FedMedian | 3/3 | 17.1 | 2.1 | 1.000 | 1.000 |
| Bulyan | 3/3 | 11.7 | 1.8 | 1.000 | 1.000 |
| FedBN | 3/3 | 19.4 | 11.8 | 1.000 | 1.000 |
| Scaffold | 3/3 | 19.2 | 11.0 | 1.000 | 1.000 |
| MOON | 3/3 | 20.0 | 15.0 | 1.000 | 1.000 |
| FedDyn | 3/3 | 15.8 | 3.0 | 1.000 | 1.000 |
| RFLPA | 3/3 | 16.8 | 6.7 | 1.000 | 1.000 |
| BOBA | 3/3 | 13.0 | 0.8 | 1.000 | 1.000 |
| FedAgain | 3/3 | 23.5 | 3.5 | — | — |
| FedAgain-l0.5 | 3/3 | 21.8 | 16.0 | — | — |
| FedAvgOracle | 3/3 | 37.6 | 15.3 | — | — |

### FED_ISIC2019 / sev3 / rho = 0.34

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 34.5 | 11.4 | — | — |

### FED_ISIC2019 / sev3 / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 37.6 | 15.3 | — | — |

### FED_ISIC2019 / sev5 / rho = 0.34

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 34.5 | 11.4 | — | — |

### FED_ISIC2019 / sev5 / rho = 0.5

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 37.6 | 15.3 | — | — |

### KIDNEY_MULTISITE / clean / rho = 0.0

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 45.4 | 0.4 | 1.000 | 1.000 |
| FedProx | 3/3 | 46.5 | 2.5 | 1.000 | 1.000 |
| FedMedian | 3/3 | 42.0 | 3.1 | 1.000 | 1.000 |
| Bulyan | 3/3 | 41.2 | 4.7 | 1.000 | 1.000 |
| FedBN | 3/3 | 39.4 | 2.7 | 1.000 | 1.000 |
| Scaffold | 3/3 | 49.8 | 3.1 | 1.000 | 1.000 |
| MOON | 3/3 | 35.0 | 8.4 | 1.000 | 1.000 |
| FedDyn | 3/3 | 39.9 | 3.8 | 1.000 | 1.000 |
| RFLPA | 3/3 | 27.7 | 4.9 | 1.000 | 1.000 |
| BOBA | 3/3 | 44.7 | 1.9 | 1.000 | 1.000 |
| FedAgain | 3/3 | 43.7 | 3.9 | — | — |
| FedAgain-l0.5 | 3/3 | 42.6 | 3.2 | — | — |

### KIDNEY_MULTISITE / label_flip / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 29.3 | 8.3 | 1.000 | 1.000 |
| FedProx | 3/3 | 31.1 | 4.5 | 1.000 | 1.000 |
| FedMedian | 3/3 | 28.8 | 4.8 | 1.000 | 1.000 |
| Bulyan | 3/3 | 25.2 | 2.8 | 1.000 | 1.000 |
| FedBN | 3/3 | 31.8 | 4.3 | 1.000 | 1.000 |
| Scaffold | 3/3 | 43.9 | 1.9 | 1.000 | 1.000 |
| MOON | 3/3 | 24.3 | 4.7 | 1.000 | 1.000 |
| FedDyn | 3/3 | 25.8 | 3.5 | 1.000 | 1.000 |
| RFLPA | 3/3 | 20.0 | 3.0 | 1.000 | 1.000 |
| BOBA | 3/3 | 30.3 | 12.4 | 1.000 | 1.000 |
| FedAgain | 3/3 | 38.5 | 4.1 | — | — |
| FedAgain-l0.5 | 3/3 | 31.9 | 3.9 | — | — |
| FedAvgOracle | 3/3 | 40.9 | 2.1 | — | — |

### KIDNEY_MULTISITE / label_flip / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvg | 3/3 | 12.2 | 3.0 | 1.000 | 1.000 |
| FedProx | 3/3 | 13.1 | 0.5 | 1.000 | 1.000 |
| FedMedian | 3/3 | 8.9 | 3.5 | 1.000 | 1.000 |
| Bulyan | 3/3 | 11.1 | 0.0 | 1.000 | 1.000 |
| FedBN | 3/3 | 17.6 | 1.3 | 1.000 | 1.000 |
| Scaffold | 3/3 | 33.6 | 2.9 | 1.000 | 1.000 |
| MOON | 3/3 | 19.6 | 5.6 | 1.000 | 1.000 |
| FedDyn | 3/3 | 12.6 | 3.7 | 1.000 | 1.000 |
| RFLPA | 3/3 | 13.3 | 1.4 | 1.000 | 1.000 |
| BOBA | 3/3 | 16.7 | 5.3 | 1.000 | 1.000 |
| FedAgain | 3/3 | 12.2 | 0.5 | — | — |
| FedAgain-l0.5 | 3/3 | 16.1 | 4.4 | — | — |
| FedAvgOracle | 3/3 | 43.7 | 1.4 | — | — |

### KIDNEY_MULTISITE / sev3 / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 40.9 | 2.1 | — | — |

### KIDNEY_MULTISITE / sev3 / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 43.7 | 1.4 | — | — |

### KIDNEY_MULTISITE / sev5 / rho = 0.3

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 40.9 | 2.1 | — | — |

### KIDNEY_MULTISITE / sev5 / rho = 0.6

| method | n | mean | sd | vs FedAgain (p Holm) | vs FedAgain-l0.5 (p Holm) |
|---|---|---|---|---|---|
| FedAvgOracle | 3/3 | 43.7 | 1.4 | — | — |

## FedAgain weights: detection AUROC (final round) and n_eff = 1/sum w^2

| method | dataset | attack | rho | n | AUROC mean | perfect (=1) | n_eff mean |
|---|---|---|---|---|---|---|---|
| FedAgain | DAUDON_MIX | clean | 0.0 | 5 | — | 0/0 | 5.8 |
| FedAgain | DAUDON_MIX | label_flip | 0.3 | 5 | 1.00 | 5/5 | 4.3 |
| FedAgain | DAUDON_MIX | label_flip | 0.5 | 5 | 1.00 | 5/5 | 4.5 |
| FedAgain | DAUDON_MIX | label_flip | 0.6 | 5 | 1.00 | 5/5 | 4.9 |
| FedAgain | DAUDON_MIX | sev3 | 0.3 | 5 | 1.00 | 5/5 | 4.3 |
| FedAgain | DAUDON_MIX | sev3 | 0.6 | 5 | 1.00 | 5/5 | 4.2 |
| FedAgain | DAUDON_MIX | sev5 | 0.3 | 5 | 1.00 | 5/5 | 4.0 |
| FedAgain | DAUDON_MIX | sev5 | 0.6 | 5 | 0.99 | 4/5 | 5.0 |
| FedAgain | FED_ISIC2019 | clean | 0.0 | 3 | — | 0/0 | 1.1 |
| FedAgain | FED_ISIC2019 | label_flip | 0.34 | 3 | 0.96 | 2/3 | 1.7 |
| FedAgain | FED_ISIC2019 | label_flip | 0.5 | 3 | 0.81 | 1/3 | 3.5 |
| FedAgain | JONATHAN_MIX | clean | 0.0 | 5 | — | 0/0 | 3.7 |
| FedAgain | JONATHAN_MIX | label_flip | 0.3 | 5 | 1.00 | 5/5 | 4.0 |
| FedAgain | JONATHAN_MIX | label_flip | 0.5 | 5 | 1.00 | 5/5 | 3.6 |
| FedAgain | JONATHAN_MIX | label_flip | 0.6 | 5 | 1.00 | 5/5 | 4.0 |
| FedAgain | JONATHAN_MIX | sev3 | 0.3 | 5 | 1.00 | 5/5 | 3.7 |
| FedAgain | JONATHAN_MIX | sev3 | 0.6 | 5 | 0.81 | 2/5 | 6.2 |
| FedAgain | JONATHAN_MIX | sev5 | 0.3 | 5 | 1.00 | 5/5 | 3.8 |
| FedAgain | JONATHAN_MIX | sev5 | 0.6 | 5 | 0.88 | 2/5 | 6.5 |
| FedAgain | KIDNEY_MULTISITE | clean | 0.0 | 3 | — | 0/0 | 6.2 |
| FedAgain | KIDNEY_MULTISITE | label_flip | 0.3 | 3 | 1.00 | 3/3 | 5.0 |
| FedAgain | KIDNEY_MULTISITE | label_flip | 0.6 | 3 | 0.74 | 0/3 | 9.7 |
| FedAgain | MYSTONE | clean | 0.0 | 5 | — | 0/0 | 9.1 |
| FedAgain | MYSTONE | label_flip | 0.3 | 5 | 1.00 | 5/5 | 7.8 |
| FedAgain | MYSTONE | label_flip | 0.5 | 5 | 1.00 | 5/5 | 8.5 |
| FedAgain | MYSTONE | label_flip | 0.6 | 5 | 0.92 | 4/5 | 9.3 |
| FedAgain | MYSTONE | sev3 | 0.3 | 5 | 1.00 | 5/5 | 7.8 |
| FedAgain | MYSTONE | sev3 | 0.6 | 5 | 0.33 | 0/5 | 9.6 |
| FedAgain | MYSTONE | sev5 | 0.3 | 5 | 1.00 | 5/5 | 7.3 |
| FedAgain | MYSTONE | sev5 | 0.6 | 5 | 0.15 | 0/5 | 9.2 |
| FedAgain-l0.5 | DAUDON_MIX | clean | 0.0 | 5 | — | 0/0 | 8.3 |
| FedAgain-l0.5 | DAUDON_MIX | label_flip | 0.3 | 5 | 1.00 | 5/5 | 8.8 |
| FedAgain-l0.5 | DAUDON_MIX | label_flip | 0.5 | 5 | 1.00 | 5/5 | 8.7 |
| FedAgain-l0.5 | DAUDON_MIX | label_flip | 0.6 | 5 | 1.00 | 5/5 | 9.4 |
| FedAgain-l0.5 | DAUDON_MIX | sev3 | 0.3 | 5 | 1.00 | 5/5 | 7.7 |
| FedAgain-l0.5 | DAUDON_MIX | sev3 | 0.6 | 5 | 1.00 | 5/5 | 8.1 |
| FedAgain-l0.5 | DAUDON_MIX | sev5 | 0.3 | 5 | 1.00 | 5/5 | 8.2 |
| FedAgain-l0.5 | DAUDON_MIX | sev5 | 0.6 | 5 | 0.97 | 3/5 | 8.9 |
| FedAgain-l0.5 | FED_ISIC2019 | clean | 0.0 | 3 | — | 0/0 | 3.1 |
| FedAgain-l0.5 | FED_ISIC2019 | label_flip | 0.34 | 3 | 0.54 | 0/3 | 4.5 |
| FedAgain-l0.5 | FED_ISIC2019 | label_flip | 0.5 | 3 | 0.48 | 1/3 | 4.9 |
| FedAgain-l0.5 | JONATHAN_MIX | clean | 0.0 | 5 | — | 0/0 | 7.2 |
| FedAgain-l0.5 | JONATHAN_MIX | label_flip | 0.3 | 5 | 1.00 | 5/5 | 8.3 |
| FedAgain-l0.5 | JONATHAN_MIX | label_flip | 0.5 | 5 | 1.00 | 5/5 | 8.5 |
| FedAgain-l0.5 | JONATHAN_MIX | label_flip | 0.6 | 5 | 0.97 | 4/5 | 9.2 |
| FedAgain-l0.5 | JONATHAN_MIX | sev3 | 0.3 | 5 | 1.00 | 5/5 | 7.4 |
| FedAgain-l0.5 | JONATHAN_MIX | sev3 | 0.6 | 5 | 0.78 | 1/5 | 8.3 |
| FedAgain-l0.5 | JONATHAN_MIX | sev5 | 0.3 | 5 | 1.00 | 5/5 | 7.8 |
| FedAgain-l0.5 | JONATHAN_MIX | sev5 | 0.6 | 5 | 0.90 | 2/5 | 8.7 |
| FedAgain-l0.5 | KIDNEY_MULTISITE | clean | 0.0 | 3 | — | 0/0 | 8.9 |
| FedAgain-l0.5 | KIDNEY_MULTISITE | label_flip | 0.3 | 3 | 1.00 | 3/3 | 9.1 |
| FedAgain-l0.5 | KIDNEY_MULTISITE | label_flip | 0.6 | 3 | 0.90 | 1/3 | 9.8 |
| FedAgain-l0.5 | MYSTONE | clean | 0.0 | 5 | — | 0/0 | 9.8 |
| FedAgain-l0.5 | MYSTONE | label_flip | 0.3 | 5 | 1.00 | 5/5 | 9.5 |
| FedAgain-l0.5 | MYSTONE | label_flip | 0.5 | 5 | 0.99 | 4/5 | 9.7 |
| FedAgain-l0.5 | MYSTONE | label_flip | 0.6 | 5 | 0.97 | 3/5 | 9.8 |
| FedAgain-l0.5 | MYSTONE | sev3 | 0.3 | 5 | 1.00 | 5/5 | 9.5 |
| FedAgain-l0.5 | MYSTONE | sev3 | 0.6 | 5 | 0.51 | 0/5 | 9.9 |
| FedAgain-l0.5 | MYSTONE | sev5 | 0.3 | 5 | 1.00 | 5/5 | 9.4 |
| FedAgain-l0.5 | MYSTONE | sev5 | 0.6 | 5 | 0.33 | 0/5 | 9.9 |

## Supplementary blocks (means over units)

### FSa

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.3 | FedAgain[benchmark_only] | 9 | 68.0 | 10.3 |
| clinical label_flip rho=0.3 | FedAgain[divergence_only] | 9 | 65.5 | 7.7 |
| clinical label_flip rho=0.6 | FedAgain[benchmark_only] | 9 | 46.8 | 14.2 |
| clinical label_flip rho=0.6 | FedAgain[divergence_only] | 9 | 38.9 | 15.2 |

### FSb

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.6 | FedAgain[rank(tau=1.0)] | 9 | 49.4 | 15.7 |
| clinical label_flip rho=0.6 | FedAgain[softmax(tau=0.5)] | 9 | 60.3 | 12.2 |

### FSc

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.6 | FedAgain[eps=0.0001] | 9 | 55.7 | 16.2 |
| clinical label_flip rho=0.6 | FedAgain[eps=0.01] | 9 | 57.4 | 14.1 |
| clinical label_flip rho=0.6 | FedAgain[eps=1e-08] | 9 | 57.7 | 16.9 |

### FSd

| cell | method | n | mean | sd |
|---|---|---|---|---|
| FED_ISIC2019 clean rho=0.0 | FedAgain-l0.25 | 3 | 37.3 | 1.2 |
| FED_ISIC2019 clean rho=0.0 | FedAgain-l0.75 | 3 | 50.0 | 0.8 |
| KIDNEY_MULTISITE clean rho=0.0 | FedAgain-l0.25 | 3 | 43.1 | 2.1 |
| KIDNEY_MULTISITE clean rho=0.0 | FedAgain-l0.75 | 3 | 44.6 | 3.9 |
| clinical label_flip rho=0.6 | FedAgain-l0.25 | 9 | 48.1 | 11.2 |
| clinical label_flip rho=0.6 | FedAgain-l0.75 | 9 | 39.1 | 16.7 |

### FSe

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.3 | BOBA[root2] | 9 | 64.0 | 8.2 |
| clinical label_flip rho=0.3 | BOBA[rootcorr] | 9 | 60.8 | 10.1 |
| clinical label_flip rho=0.3 | RFLPA[root2] | 9 | 58.5 | 10.0 |
| clinical label_flip rho=0.3 | RFLPA[rootcorr] | 9 | 43.1 | 7.4 |

### FSf

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.3 | BOBA[f=3] | 9 | 62.7 | 12.7 |
| clinical label_flip rho=0.6 | BOBA[f=4] | 9 | 30.4 | 23.8 |

### FSg

| cell | method | n | mean | sd |
|---|---|---|---|---|
| clinical label_flip rho=0.6 | FedAgain | 9 | 64.9 | 13.9 |
| clinical label_flip rho=0.6 | FedAvg | 9 | 32.8 | 12.8 |
| clinical label_flip rho=0.6 | FedBN | 9 | 39.9 | 4.7 |
| clinical label_flip rho=0.6 | FedMedian | 9 | 41.3 | 11.2 |

