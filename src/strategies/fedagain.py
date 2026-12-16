"""
FedAgain: Trust-based Federated Learning Strategy.

Weights clients by combining a benchmark-error signal (E_k) and a parameter
divergence signal (D_k) into a per-round trust weight T_k. The exact trust
formulation is delegated to :mod:`src.strategies.trust`, which supports the
ablation (#2) and multiplicative-vs-additive (#3) experiments.
"""

import csv
import numpy as np
from typing import List, Tuple

from . import trust as trust_fns


class FedAgainStrategy:
    """FedAgain trust-weighted aggregation.

    Trust weight (default): ``T_k = 1 / (E_k * D_k + epsilon)`` where
        E_k = benchmark error of client k,
        D_k = L2 divergence of the client update from the global model.

    The ``mode`` argument selects the trust formulation (see
    :data:`src.strategies.trust.TRUST_MODES`), enabling the ablation and
    sensitivity studies without changing the aggregation loop.
    """

    def __init__(self, epsilon: float = 1e-6, mode: str = "combined_mult",
                 alpha: float = 1.0, beta: float = 1.0,
                 log_trust: bool = False, norm_mode: str = "sum_to_one",
                 norm_temperature: float = 1.0, mix_lambda: float = 0.0,
                 trust_ema: float = 0.0, e_mode: str = "loss",
                 divergence_exclude=None, weight_cap: float = 0.0):
        if mode not in trust_fns.TRUST_MODES:
            raise ValueError(
                f"Unknown trust mode '{mode}'. "
                f"Expected one of {trust_fns.TRUST_MODES}."
            )
        if not 0.0 <= mix_lambda <= 1.0:
            raise ValueError(f"mix_lambda must be in [0, 1], got {mix_lambda}.")
        if norm_mode not in trust_fns.NORM_MODES:
            raise ValueError(
                f"Unknown normalization mode '{norm_mode}'. "
                f"Expected one of {trust_fns.NORM_MODES}."
            )
        self.epsilon = epsilon
        self.mode = mode
        self.alpha = alpha
        self.beta = beta
        self.log_trust = log_trust
        self.norm_mode = norm_mode
        self.norm_temperature = norm_temperature
        self.mix_lambda = mix_lambda
        if not 0.0 <= trust_ema < 1.0:
            raise ValueError(f"trust_ema must be in [0, 1), got {trust_ema}.")
        if e_mode not in ("loss", "class_relative", "self_ref"):
            raise ValueError(f"Unknown e_mode '{e_mode}'.")
        # Round-2 variants (see config.py): EMA of the normalized trust over
        # rounds, class-relative benchmark error, and parameter indices left
        # out of D_k (the local BatchNorm tensors under FEDAGAIN_LOCAL_BN).
        self.trust_ema = trust_ema
        if weight_cap and weight_cap < 1.0:
            raise ValueError(f"weight_cap must be 0 (off) or >= 1, got {weight_cap}.")
        # Cap on any single client's weight, as a multiple of the uniform 1/K.
        self.weight_cap = float(weight_cap or 0.0)
        self.e_mode = e_mode
        self.divergence_exclude = set(divergence_exclude or ())
        self._ema_state = None
        self.global_params = None
        # Per-round trust records, populated when log_trust is True.
        # Each entry: (round, client, E_k, D_k, T_raw, T_norm, w_final, val_loss,
        # global_val_loss).
        self.trust_history: List[tuple] = []
        self._round = 0

    def aggregate(self, results: List[Tuple],
                  global_params: List[np.ndarray]) -> List[np.ndarray]:
        """Aggregate client updates using trust-based weighting.

        Args:
            results: list of ``(client_params, num_examples, metrics)``.
            global_params: current global model parameters.

        Returns:
            Aggregated parameters (falls back to ``global_params`` if empty).
        """
        if len(results) == 0:
            return global_params

        self._round += 1

        client_params_list = [r[0] for r in results]
        client_metrics = [r[2] for r in results]

        # Benchmark errors E_k (neutral 1.0 if a client did not report one).
        benchmark_errors = [
            m.get("benchmark_error", 1.0) for m in client_metrics
        ]
        raw_benchmark_errors = list(benchmark_errors)
        # Validation loss of the global model as deployed (differs from E_k
        # only under local BN); logged for variant selection.
        global_val = [m.get("global_val_loss", e)
                      for m, e in zip(client_metrics, raw_benchmark_errors)]
        if self.e_mode == "class_relative":
            benchmark_errors = class_relative_errors(
                [m.get("class_loss", {}) for m in client_metrics],
                fallback=benchmark_errors)
        elif self.e_mode == "self_ref":
            benchmark_errors = self_referenced_errors(
                raw_benchmark_errors,
                [m.get("local_val_loss") for m in client_metrics])

        # Divergences D_k (optionally on the shared, non-local tensors only).
        if self.divergence_exclude:
            keep = [i for i in range(len(global_params))
                    if i not in self.divergence_exclude]
            divergences = [
                trust_fns.compute_divergence([cp[i] for i in keep],
                                             [global_params[i] for i in keep])
                for cp in client_params_list
            ]
        else:
            divergences = [
                trust_fns.compute_divergence(cp, global_params)
                for cp in client_params_list
            ]

        # Raw + normalized trust weights via the selected formulation.
        raw = trust_fns.raw_trust_scores(
            benchmark_errors, divergences,
            mode=self.mode, alpha=self.alpha, beta=self.beta,
            epsilon=self.epsilon,
        )
        trust_weights = trust_fns.normalize(
            raw, mode=self.norm_mode, temperature=self.norm_temperature)

        # Optional temporal smoothing: w_t = b * w_{t-1} + (1 - b) * w_t,
        # renormalized (a convex combination of simplex points stays on it).
        if self.trust_ema > 0.0:
            tw = np.asarray(trust_weights, dtype=np.float64)
            if self._ema_state is not None and len(self._ema_state) == len(tw):
                tw = self.trust_ema * self._ema_state + (1.0 - self.trust_ema) * tw
            tw = tw / tw.sum()
            self._ema_state = tw
            trust_weights = tw

        # Optional floor against benign distortion under real domain shift:
        # blend the trust weights with the data-size (FedAvg) weights,
        # w = (1 - lambda) * trust + lambda * n_k / n. lambda = 0 is FedAgain
        # unchanged; every client keeps at least lambda * n_k / n.
        if self.mix_lambda > 0.0:
            sizes = np.asarray([r[1] for r in results], dtype=np.float64)
            weights = ((1.0 - self.mix_lambda) * trust_weights
                       + self.mix_lambda * sizes / sizes.sum())
        else:
            weights = trust_weights

        # Optional cap against rich-get-richer collapse under benign domain
        # shift: no client may exceed c/K; the excess is redistributed in
        # proportion to the remaining clients' weights (capped-simplex
        # water-filling). The result stays on the simplex, so Prop. 1 and the
        # convergence theorem are unchanged; a client can still go to ~0, and
        # c >= 1/(1 - rho) keeps full suppression possible up to rho.
        if self.weight_cap > 0.0:
            weights = cap_weights(np.asarray(weights, dtype=np.float64),
                                  self.weight_cap / len(weights))

        if self.log_trust:
            for k, (E_k, D_k, t_raw, t_norm, w, E_raw, g_val) in enumerate(
                zip(benchmark_errors, divergences, raw, trust_weights, weights,
                    raw_benchmark_errors, global_val)
            ):
                self.trust_history.append(
                    (self._round, k, float(E_k), float(D_k),
                     float(t_raw), float(t_norm), float(w), float(E_raw),
                     float(g_val))
                )

        # Trust-weighted average of the client parameters.
        num_params = len(client_params_list[0])
        aggregated = []
        for i in range(num_params):
            weighted_sum = None
            for client_params, w in zip(client_params_list, weights):
                contribution = client_params[i] * w
                weighted_sum = (contribution if weighted_sum is None
                                else weighted_sum + contribution)
            aggregated.append(weighted_sum)

        return aggregated

    def save_trust_log(self, path: str) -> None:
        """Write the per-round trust records to a CSV file (if any)."""
        if not self.trust_history:
            return
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["round", "client", "benchmark_error", "divergence",
                 "trust_raw", "trust_normalized", "weight",
                 # validation loss of the incoming global model; equals
                 # benchmark_error unless E_k is transformed (class_relative)
                 "validation_loss",
                 # same, but of the global model as deployed (aggregated BN)
                 "validation_loss_global"]
            )
            writer.writerows(self.trust_history)

    # Backwards-compatible alias for the old private method name.
    def _compute_divergence(self, client_params, global_params) -> float:
        return trust_fns.compute_divergence(client_params, global_params)


def cap_weights(w, cap):
    """Project simplex weights onto {w : sum w = 1, 0 <= w_k <= cap} by
    water-filling: clip the largest weights at ``cap`` and rescale the rest
    proportionally, repeating until no weight exceeds the cap."""
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    k = len(w)
    if cap * k < 1.0 - 1e-12:
        raise ValueError(f"cap {cap} infeasible for {k} clients")
    fixed = np.zeros(k, dtype=bool)
    for _ in range(k):
        free = ~fixed
        mass = 1.0 - cap * fixed.sum()
        fw = w[free]
        w[free] = fw / fw.sum() * mass if fw.sum() > 0 else mass / free.sum()
        over = free & (w > cap + 1e-12)
        if not over.any():
            break
        fixed |= over
        w[fixed] = cap
    return w


def self_referenced_errors(global_losses, local_losses, floor=1e-6):
    """Self-referenced benchmark error (round 2, pilot P23, 2026-12-02).

    E_k = L_k(global) / L_k(local): the validation loss of the incoming global
    model on client k divided by the validation loss, on the same split, of
    the model client k obtains after its local training. The intrinsic
    difficulty of the client's task (its label mix, its domain) scales both
    losses and cancels; what remains is how far the global model is from what
    the client's own data supports. Motivation: on Fed-ISIC2019 the absolute
    E_k spans 10-30x across benign centres (one centre is almost only nevi),
    while a corruption moves it by 10-20%, so the easiest centre took 89-95%
    of the weight and the corrupted centres were not detected (AUROC <= 0.5).
    A client that did not report a local loss keeps a neutral ratio of 1.
    """
    out = []
    for g, l in zip(global_losses, local_losses):
        out.append(float(g) / max(float(l), floor) if l is not None else 1.0)
    return out


def class_relative_errors(class_losses, fallback):
    """Class-relative benchmark error.

    ``class_losses[k]`` maps class -> (mean loss, count) of client k on its own
    validation split. Each per-class loss is divided by the median loss of that
    class over all clients that hold it, and the ratios are averaged with the
    client's class counts as weights. A client holding intrinsically hard
    classes is thus compared with the other clients holding the same classes,
    while a corrupted (or label-flipped) client stays far above 1.
    Clients that reported nothing keep their ``fallback`` error.
    """
    per_class = {}
    for cl in class_losses:
        for c, (loss, n) in cl.items():
            if n > 0:
                per_class.setdefault(c, []).append(loss)
    med = {c: float(np.median(v)) for c, v in per_class.items()}
    out = []
    for cl, fb in zip(class_losses, fallback):
        num = den = 0.0
        for c, (loss, n) in cl.items():
            if n > 0 and med.get(c, 0.0) > 0:
                num += n * loss / med[c]
                den += n
        out.append(num / den if den > 0 else float(fb))
    return out


def compute_per_class_loss(model, loader, device):
    """Per-class mean cross-entropy of ``model`` on ``loader``:
    {class: (mean loss, count)}."""
    import torch
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss(reduction="none")
    model.eval()
    sums, counts = {}, {}
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            losses = criterion(model(images), labels)
            for c in labels.unique().tolist():
                mask = labels == c
                sums[c] = sums.get(c, 0.0) + float(losses[mask].sum())
                counts[c] = counts.get(c, 0) + int(mask.sum())
    return {c: (sums[c] / counts[c], counts[c]) for c in sums}


def compute_benchmark_error(model, benchmark_loader, device):
    """Average cross-entropy loss of ``model`` on ``benchmark_loader``.

    This is the benchmark error E_k each client computes on the incoming global
    model before local training. Cross-entropy (rather than accuracy) gives a
    continuous, calibration-sensitive reliability signal. Trust weights are
    normalized later, so no extra normalization is needed here.
    """
    import torch
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, labels in benchmark_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

    return total_loss / total_samples if total_samples > 0 else 0.0
