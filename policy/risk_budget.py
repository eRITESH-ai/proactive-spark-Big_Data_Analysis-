"""Conformal risk-controlled cloning and online adaptive waste-budget controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


def split_conformal_quantile(scores: np.ndarray, q: float) -> float:
    """Finite-sample split conformal quantile ceil((n + 1) * q) / n."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return 1.0
    level = min(1.0, max(0.0, math.ceil((n + 1) * q) / n))
    return float(np.quantile(arr, level, method="higher" if hasattr(np, "quantile") else "linear"))


@dataclass
class ConformalCalibrationArtifact:
    """Split-conformal calibration thresholds fitted strictly on validation split."""

    alpha_fp: float
    alpha_dur: float
    q_neg_prob: float
    prob_margin: float
    clone_upper_mult: float
    strag_lower_mult: float
    n_val_neg: int
    n_val_all: int
    n_val_strag: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_fp": self.alpha_fp,
            "alpha_dur": self.alpha_dur,
            "q_neg_prob": round(self.q_neg_prob, 5),
            "prob_margin": round(self.prob_margin, 5),
            "clone_upper_mult": round(self.clone_upper_mult, 4),
            "strag_lower_mult": round(self.strag_lower_mult, 4),
            "n_val_neg": self.n_val_neg,
            "n_val_all": self.n_val_all,
            "n_val_strag": self.n_val_strag,
        }


class ConformalRiskCalibrator:
    """Calibrates straggler scores and duration bounds with finite-sample conformal guarantees."""

    def __init__(self, artifact: ConformalCalibrationArtifact | None = None) -> None:
        self.artifact = artifact

    @classmethod
    def fit(
        cls,
        p_val: np.ndarray,
        y_val: np.ndarray,
        actual_dur_ms: np.ndarray,
        pred_dur_ms: np.ndarray,
        pred_strag_ms: np.ndarray,
        alpha_fp: float = 0.05,
        alpha_dur: float = 0.20,
    ) -> "ConformalRiskCalibrator":
        """Fit Mondrian false-positive gate and multiplicative duration bounds on val split."""
        p_arr = np.asarray(p_val, dtype=float)
        y_arr = np.asarray(y_val, dtype=int)
        act_ms = np.maximum(1.0, np.asarray(actual_dur_ms, dtype=float))
        pr_ms = np.maximum(1.0, np.asarray(pred_dur_ms, dtype=float))
        pr_strag = np.maximum(1.0, np.asarray(pred_strag_ms, dtype=float))

        # 1. Mondrian split conformal quantile on non-stragglers (y == 0)
        # Controls false-positive alert rate on clean/non-straggler tasks at <= alpha_fp.
        neg_scores = p_arr[y_arr == 0]
        q_neg = split_conformal_quantile(neg_scores, 1.0 - alpha_fp)

        # Conservative calibration margin for probabilities above q_neg (upper bin uncertainty)
        hi_mask = p_arr >= q_neg
        if int(hi_mask.sum()) >= 20:
            emp_pos = float(y_arr[hi_mask].mean())
            mean_p = float(p_arr[hi_mask].mean())
            prob_margin = max(0.0, mean_p - emp_pos)
        else:
            prob_margin = 0.05

        # 2. Split conformal upper multiplier for healthy/clone duration: D_actual <= D_pred * mult
        # Evaluated on general predictions across val split
        clone_ratios = act_ms / pr_ms
        clone_upper_mult = float(np.clip(split_conformal_quantile(clone_ratios, 1.0 - alpha_dur), 1.0, 3.0))

        # 3. Split conformal lower multiplier for straggler duration: D_actual >= D_strag_pred * mult
        strag_mask = y_arr == 1
        if int(strag_mask.sum()) >= 10:
            inv_strag_ratios = act_ms[strag_mask] / pr_strag[strag_mask]
            # Lower alpha_dur quantile of actual / predicted
            strag_lower_mult = float(
                np.clip(split_conformal_quantile(inv_strag_ratios, alpha_dur), 0.35, 1.0)
            )
        else:
            strag_lower_mult = 0.85

        art = ConformalCalibrationArtifact(
            alpha_fp=alpha_fp,
            alpha_dur=alpha_dur,
            q_neg_prob=q_neg,
            prob_margin=prob_margin,
            clone_upper_mult=clone_upper_mult,
            strag_lower_mult=strag_lower_mult,
            n_val_neg=int((y_arr == 0).sum()),
            n_val_all=int(len(y_arr)),
            n_val_strag=int(strag_mask.sum()),
        )
        return cls(art)

    def score_batch(
        self,
        p_self: np.ndarray,
        d_other_s: np.ndarray,
        d_strag_s: np.ndarray,
        clean_norm_base_s: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute conformal lower-confidence savings and upper-confidence costs."""
        assert self.artifact is not None, "Calibrator must be fitted first."
        art = self.artifact
        p = np.asarray(p_self, dtype=float)
        d_other = np.asarray(d_other_s, dtype=float)
        d_strag = np.asarray(d_strag_s, dtype=float)
        base_s = np.asarray(clean_norm_base_s, dtype=float)

        gate = (p > art.q_neg_prob).astype(float)
        p_low = gate * np.clip(p - art.prob_margin, 0.0, 1.0)
        d_clone_upper = d_other * art.clone_upper_mult
        d_strag_lower = np.maximum(1.5 * base_s, d_strag * art.strag_lower_mult)

        saving_lcb = p_low * np.maximum(0.0, d_strag_lower - d_clone_upper)
        cost_ucb = np.minimum(d_strag_lower, d_clone_upper)
        return {
            "conformal_gate": gate,
            "p_lower": p_low,
            "d_clone_upper_s": d_clone_upper,
            "d_strag_lower_s": d_strag_lower,
            "conformal_saving_s": saving_lcb,
            "conformal_cost_s": cost_ucb,
        }


class WasteBudgetController:
    """Online adaptive lambda controller keeping wasted task-seconds within operator budget."""

    def __init__(
        self,
        budget_ratio: float = 0.05,
        lam_init: float = 1.50,
        lam_min: float = 0.25,
        lam_max: float = 8.00,
        eta: float = 1.50,
        warmup_task_s: float = 5.0,
    ) -> None:
        self.budget_ratio = float(budget_ratio)
        self.lam = float(lam_init)
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.eta = float(eta)
        self.warmup_task_s = float(warmup_task_s)

        self.cum_good_task_s = 0.0
        self.cum_wasted_s = 0.0
        self.committed_clone_s = 0.0

    @property
    def current_waste_ratio(self) -> float:
        denom = max(self.cum_good_task_s + self.cum_wasted_s, self.warmup_task_s)
        return self.cum_wasted_s / denom

    def approve_clone(self, saving_s: float, cost_s: float) -> bool:
        """Check cost rule under adaptive lambda and hard waste-budget headroom."""
        if saving_s <= self.lam * max(cost_s, 1e-6):
            return False
        denom = max(self.cum_good_task_s + self.cum_wasted_s + cost_s, self.warmup_task_s)
        projected_waste = (self.cum_wasted_s + self.committed_clone_s + cost_s) / denom
        # Allow budget headroom during cold-start warmup, enforce cap once active compute accumulates
        if (self.cum_good_task_s + self.cum_wasted_s) >= self.warmup_task_s and projected_waste > self.budget_ratio * 1.15:
            return False
        self.committed_clone_s += cost_s
        return True

    def observe_completion(self, task_dur_s: float, wasted_s: float, was_clone_decision: bool = False) -> float:
        """Update cumulative compute/waste counters and adapt lambda via dual feedback."""
        self.cum_good_task_s += max(0.0, float(task_dur_s))
        self.cum_wasted_s += max(0.0, float(wasted_s))
        if was_clone_decision:
            self.committed_clone_s = max(0.0, self.committed_clone_s - max(0.0, float(wasted_s)))

        denom = max(self.cum_good_task_s + self.cum_wasted_s, self.warmup_task_s)
        ratio = self.cum_wasted_s / denom
        rel_err = (ratio - self.budget_ratio) / max(self.budget_ratio, 1e-4)
        self.lam = float(np.clip(self.lam * math.exp(self.eta * np.clip(rel_err, -1.0, 2.0) * 0.1), self.lam_min, self.lam_max))
        return self.lam
