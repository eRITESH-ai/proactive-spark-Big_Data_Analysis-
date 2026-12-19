"""Phase 8 frozen-model evaluation across repeated held-out runs + statistical significance tests."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.build_dataset import (  # noqa: E402
    _load_webui_map,
    join_prelaunch_telemetry,
    load_telemetry_df,
    parse_event_log,
)
from model.features import build_feature_matrix  # noqa: E402
from policy.duration_model import compute_norm_factors, make_other_node_df  # noqa: E402
from policy.replay_sim import simulate_run  # noqa: E402
from policy.risk_budget import WasteBudgetController  # noqa: E402
from telemetry.config import load_cluster_config  # noqa: E402


def label_with_frozen_baselines(df: pd.DataFrame, baselines_path: Path, alpha: float = 1.5) -> pd.DataFrame:
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))
    norm_durs, ratios, labels, base_durs, nfs = [], [], [], [], []
    for row in df.to_dict(orient="records"):
        key = f"{row['workload']}|{row['size']}|stage_{int(row['stage_idx'])}"
        binfo = baselines[key]
        base_ms = float(binfo["clean_baseline_ms"])
        base_bytes = float(binfo["clean_median_bytes"])
        bt = float(row["bytes_total"])
        nf = (bt / base_bytes) if (base_bytes > 0 and bt > 0) else 1.0
        nd = float(row["duration_ms"]) / nf
        ratio = nd / base_ms
        base_durs.append(round(base_ms, 2))
        nfs.append(round(nf, 4))
        norm_durs.append(round(nd, 2))
        ratios.append(round(ratio, 4))
        labels.append(1 if ratio > alpha else 0)
    out = df.copy()
    out["clean_baseline_ms"] = base_durs
    out["norm_factor"] = nfs
    out["norm_duration_ms"] = norm_durs
    out["slowdown_ratio"] = ratios
    out["is_straggler"] = labels
    return out


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down procedure."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj


def paired_tests(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    diff = a - b
    mean_diff = float(np.mean(diff))
    mean_b = float(np.mean(b))
    pct_diff = (mean_diff / mean_b * 100.0) if abs(mean_b) > 1e-9 else 0.0
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0

    # Paired bootstrap 95% CI on mean(a - b)
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n > 1 and not np.allclose(diff, 0):
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = diff[idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    else:
        ci_low, ci_high = mean_diff, mean_diff

    if np.allclose(diff, 0):
        return {
            "mean_diff": 0.0,
            "pct_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "std_diff": 0.0,
            "rank_biserial_r": 0.0,
            "ttest_p": 1.0,
            "wilcoxon_p": 1.0,
        }
    _, t_p = ttest_rel(a, b)
    try:
        _, w_p = wilcoxon(a, b, zero_method="wilcox")
    except ValueError:
        w_p = 1.0

    # Matched-pairs rank-biserial correlation r = (W+ - W-) / (W+ + W-)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) > 0:
        from scipy.stats import rankdata

        ranks = rankdata(np.abs(nz))
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        rank_biserial = (w_pos - w_neg) / max(w_pos + w_neg, 1e-9)
    else:
        rank_biserial = 0.0

    return {
        "mean_diff": round(mean_diff, 4),
        "pct_diff": round(pct_diff, 2),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "std_diff": round(std_diff, 4),
        "rank_biserial_r": round(float(rank_biserial), 4),
        "ttest_p": round(float(t_p), 6),
        "wilcoxon_p": round(float(w_p), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 frozen evaluation across repeated runs.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--run-suffix", default="_p8")
    parser.add_argument("--telemetry-source", default="hdfs", choices=["hdfs", "local"])
    parser.add_argument("--from-parquet", action="store_true", help="Re-evaluate cached data/phase8/phase8_tasks.parquet without HDFS.")
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    baselines_path = repo_dir / "data" / "dataset" / "clean_baselines.json"
    if args.from_parquet:
        df = pd.read_parquet(repo_dir / "data" / "phase8" / "phase8_tasks.parquet")
        run_tags = sorted(df["run_tag"].astype(str).unique().tolist())
    else:
        cluster_env = repo_dir / "cluster" / "cluster.env"
        cfg = load_cluster_config(cluster_env)
        webui_map = _load_webui_map(cluster_env)
        host_map = {n.host: nid for nid, n in cfg.nodes.items()}

        # Ensure zero overlap with Phase 4 train/val runs
        train_ds = pd.read_parquet(repo_dir / "data" / "dataset" / "tasks_dataset.parquet")
        used_train_val_runs = set(train_ds.loc[train_ds["split"].isin(["train", "val"]), "run_tag"].unique())

        telem_df = load_telemetry_df(args.telemetry_source, repo_dir, cluster_env)
        avail_telem = set(telem_df["run_tag"].astype(str).unique())

        run_files = sorted((repo_dir / "data" / "runs").glob(f"*{args.run_suffix}.json"))
        all_tasks: list[dict[str, Any]] = []
        run_tags = []
        for rf in run_files:
            meta = json.loads(rf.read_text(encoding="utf-8"))
            if int(meta.get("exit_code", 1)) != 0:
                continue
            rt = meta["run_tag"]
            assert rt not in used_train_val_runs, f"Run {rt} overlaps train/val!"
            if rt not in avail_telem:
                raise RuntimeError(f"Missing telemetry for {rt}")
            all_tasks.extend(parse_event_log(meta, webui_map, host_map))
            run_tags.append(rt)

        tasks_df = pd.DataFrame(all_tasks)
        joined_df = join_prelaunch_telemetry(
            tasks_df,
            telem_df,
            window_s=15,
            short_window_s=5,
            node_ids=tuple(cfg.nodes.keys())[:2],  # type: ignore[arg-type]
        )
        assert int((joined_df["w15_sample_count"] == 0).sum()) == 0, "Missing pre-launch telemetry in Phase 8 runs!"
        assert int((joined_df["w15_max_telem_ts_ms"] - joined_df["launch_time_ms"]).max()) <= 0, "Telemetry leakage!"

        df = label_with_frozen_baselines(joined_df, baselines_path, alpha=1.5)

    # Load FROZEN Phase 5 classifier and Phase 6 duration models
    pred_art = joblib.load(repo_dir / "data" / "models" / "best_predictor.joblib")
    dur_art = joblib.load(repo_dir / "data" / "models" / "duration_models.joblib")
    clf = pred_art["model"]
    feat_cols: list[str] = pred_art["feature_columns"]
    thr = float(pred_art["threshold"])
    gen_reg = dur_art["general_reg"]
    strag_reg = dur_art["straggler_reg"]

    X_self, _ = build_feature_matrix(df, include_task_features=True, fit_columns=feat_cols)
    other_df = make_other_node_df(df)
    X_other, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=feat_cols)

    df["pred_prob_straggler"] = clf.predict_proba(X_self)[:, 1]
    df["pred_prob_other"] = clf.predict_proba(X_other)[:, 1]
    df["baseline_prob_cpu_busy"] = np.clip(df["w15_cpu_busy_mean"].to_numpy() / 100.0, 0.0, 1.0)
    df["baseline_prob_non_spark"] = np.clip(df["w15_non_spark_cpu_proxy"].to_numpy() / 100.0, 0.0, 1.0)

    lgbm_path = repo_dir / "data" / "models" / "lgbm_predictor.joblib"
    lgbm_art = None
    if lgbm_path.exists():
        lgbm_art = joblib.load(lgbm_path)
        lgb_clf = lgbm_art["model"]
        lgb_cols = lgbm_art["feature_columns"]
        X_self_lgb, _ = build_feature_matrix(df, include_task_features=True, fit_columns=lgb_cols)
        X_other_lgb, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=lgb_cols)
        df["pred_prob_lgbm"] = lgb_clf.predict_proba(X_self_lgb)[:, 1]
        df["pred_prob_lgbm_other"] = lgb_clf.predict_proba(X_other_lgb)[:, 1]

    nf = compute_norm_factors(df, baselines_path)
    base_all = df["clean_baseline_ms"].to_numpy() * nf
    est_self_ratio = np.exp(gen_reg.predict(X_self))
    est_other_ratio = np.exp(gen_reg.predict(X_other))
    est_strag_self_ratio = np.maximum(1.5, np.exp(strag_reg.predict(X_self)))
    est_strag_other_ratio = np.maximum(1.5, np.exp(strag_reg.predict(X_other)))

    d_self_s = (est_self_ratio * base_all) / 1000.0
    d_other_s = (est_other_ratio * base_all) / 1000.0
    d_strag_self_s = (np.maximum(est_strag_self_ratio, est_self_ratio) * base_all) / 1000.0
    d_strag_other_s = (np.maximum(est_strag_other_ratio, est_other_ratio) * base_all) / 1000.0

    df["est_d_self_ms"] = np.round(d_self_s * 1000.0, 1)
    df["est_d_other_ms"] = np.round(d_other_s * 1000.0, 1)
    df["est_d_straggler_ms"] = np.round(d_strag_self_s * 1000.0, 1)
    df["est_d_straggler_other_ms"] = np.round(d_strag_other_s * 1000.0, 1)
    df["est_saving_s"] = np.round(df["pred_prob_straggler"].to_numpy() * np.maximum(0.0, d_strag_self_s - d_other_s), 4)
    df["est_cost_s"] = np.round(np.minimum(d_strag_self_s, d_other_s), 4)
    df["est_saving_if_other_s"] = np.round(df["pred_prob_other"].to_numpy() * np.maximum(0.0, d_strag_other_s - d_self_s), 4)
    df["est_cost_if_other_s"] = np.round(np.minimum(d_strag_other_s, d_self_s), 4)

    if lgbm_art is not None:
        df["lgbm_est_saving_s"] = np.round(df["pred_prob_lgbm"].to_numpy() * np.maximum(0.0, d_strag_self_s - d_other_s), 4)
        df["lgbm_est_saving_if_other_s"] = np.round(df["pred_prob_lgbm_other"].to_numpy() * np.maximum(0.0, d_strag_other_s - d_self_s), 4)

    conformal_cal = dur_art.get("conformal_calibrator")
    if conformal_cal is not None:
        conf_self = conformal_cal.score_batch(df["pred_prob_straggler"].to_numpy(), d_other_s, d_strag_self_s, base_all / 1000.0)
        conf_other = conformal_cal.score_batch(df["pred_prob_other"].to_numpy(), d_self_s, d_strag_other_s, base_all / 1000.0)
        df["conformal_gate"] = conf_self["conformal_gate"]
        df["conformal_saving_s"] = np.round(conf_self["conformal_saving_s"], 4)
        df["conformal_cost_s"] = np.round(conf_self["conformal_cost_s"], 4)
        df["conformal_gate_other"] = conf_other["conformal_gate"]
        df["conformal_saving_if_other_s"] = np.round(conf_other["conformal_saving_s"], 4)
        df["conformal_cost_if_other_s"] = np.round(conf_other["conformal_cost_s"], 4)
        if lgbm_art is not None:
            conf_lgb_self = conformal_cal.score_batch(df["pred_prob_lgbm"].to_numpy(), d_other_s, d_strag_self_s, base_all / 1000.0)
            conf_lgb_other = conformal_cal.score_batch(df["pred_prob_lgbm_other"].to_numpy(), d_self_s, d_strag_other_s, base_all / 1000.0)
            df["lgbm_conformal_saving_s"] = np.round(conf_lgb_self["conformal_saving_s"], 4)
            df["lgbm_conformal_saving_if_other_s"] = np.round(conf_lgb_other["conformal_saving_s"], 4)

    out_dir = repo_dir / "data" / "phase8"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "phase8_tasks.parquet", index=False)

    # Evaluate frozen classifier & duration estimator on Phase 8 held-out runs
    nk = df[(df["killed"] == 0) & (df["failed"] == 0)].reset_index(drop=True)
    y_true = nk["is_straggler"].to_numpy()

    def clf_metrics(prob_col: str, t_val: float) -> dict[str, float]:
        p = nk[prob_col].to_numpy()
        pred = (p >= t_val).astype(int)
        return {
            "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
            "pr_auc": round(float(average_precision_score(y_true, p)), 4),
            "brier": round(float(brier_score_loss(y_true, p)), 4),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        }

    nk_pred_ms = nk["est_d_self_ms"].to_numpy()
    nk_act_ms = nk["duration_ms"].to_numpy()

    # Replay all 27 runs across baselines + lambda sweep (after_pending work-conserving mode)
    policies: list[tuple[str, float, str]] = [
        ("no_spec", 0.0, "after_pending"),
        ("spark_default", 0.0, "after_pending"),
        ("spark_tuned", 0.0, "after_pending"),
        ("base_paper", 0.0, "after_pending"),
        ("cbase_reactive", 0.2, "after_pending"),
        ("late", 0.0, "after_pending"),
        ("dolly", 0.0, "after_pending"),
        ("wrangler", 0.0, "after_pending"),
        ("placement_avoidance", 0.0, "after_pending"),
        ("oracle", 1.50, "after_pending"),
    ]
    for lam in (0.10, 0.25, 0.50, 0.80, 1.00, 1.50, 2.00, 2.50, 3.00):
        policies.append(("proposed_proactive", lam, "after_pending"))
    for lam in (0.80, 1.50, 2.00):
        policies.append(("proposed_conformal", lam, "after_pending"))

    per_run_rows = []
    for pol, lam, mode in policies:
        if pol == "proposed_proactive":
            label = f"proposed_lam_{lam:.2f}"
        elif pol == "proposed_conformal":
            label = f"proposed_conformal_lam_{lam:.2f}"
        else:
            label = pol
        for rt, run_df in df.groupby("run_tag"):
            res = simulate_run(run_df, policy=pol, lam=lam, proactive_priority=mode)
            meta = run_df.iloc[0]
            per_run_rows.append({
                "policy": label,
                "base_policy": pol,
                "lambda": lam,
                "run_tag": rt,
                "run_id": meta["run_id"],
                "workload": meta["workload"],
                "interference": meta["interference"],
                "target_node": meta["target_node"],
                **res,
            })

    # Online adaptive waste-budget controller across stream of runs
    for budget_pct in (5, 10, 15):
        ctrl = WasteBudgetController(budget_ratio=budget_pct / 100.0, lam_init=1.50)
        label = f"proposed_budget_{budget_pct}pct"
        for rt, run_df in df.groupby("run_tag"):
            res = simulate_run(run_df, policy="proposed_budget", lam=ctrl.lam, proactive_priority="after_pending", budget_ctrl=ctrl)
            meta = run_df.iloc[0]
            per_run_rows.append({
                "policy": label,
                "base_policy": "proposed_budget",
                "lambda": round(ctrl.lam, 3),
                "run_tag": rt,
                "run_id": meta["run_id"],
                "workload": meta["workload"],
                "interference": meta["interference"],
                "target_node": meta["target_node"],
                **res,
            })

    if lgbm_art is not None:
        lgb_df = df.copy()
        lgb_df["est_saving_s"] = lgb_df["lgbm_est_saving_s"]
        lgb_df["est_saving_if_other_s"] = lgb_df["lgbm_est_saving_if_other_s"]
        for lam in (0.10, 0.25, 0.50, 0.80, 1.00, 1.50, 2.00, 2.50, 3.00):
            label = f"proposed_lgbm_lam_{lam:.2f}"
            for rt, run_df in lgb_df.groupby("run_tag"):
                res = simulate_run(run_df, policy="proposed_proactive", lam=lam, proactive_priority="after_pending")
                meta = run_df.iloc[0]
                per_run_rows.append({
                    "policy": label,
                    "base_policy": "proposed_lgbm",
                    "lambda": lam,
                    "run_tag": rt,
                    "run_id": meta["run_id"],
                    "workload": meta["workload"],
                    "interference": meta["interference"],
                    "target_node": meta["target_node"],
                    **res,
                })

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(out_dir / "phase8_per_run.csv", index=False)

    by_setting = (
        per_run_df.groupby(["workload", "interference", "policy"])
        .agg(
            reps=("run_tag", "count"),
            mean_job_s=("sim_job_time_s", "mean"),
            std_job_s=("sim_job_time_s", "std"),
            mean_wasted_s=("sim_wasted_task_s", "mean"),
            std_wasted_s=("sim_wasted_task_s", "std"),
            mean_clones=("sim_clones", "mean"),
        )
        .round(3)
        .reset_index()
    )
    by_setting.to_csv(out_dir / "phase8_by_setting.csv", index=False)

    def summarize_overall(sub: pd.DataFrame) -> list[dict[str, Any]]:
        agg = (
            sub.groupby("policy")
            .agg(
                runs=("run_tag", "count"),
                mean_job_s=("sim_job_time_s", "mean"),
                std_job_s=("sim_job_time_s", "std"),
                p95_job_s=("sim_job_time_s", lambda s: float(np.percentile(s, 95))),
                p99_job_s=("sim_job_time_s", lambda s: float(np.percentile(s, 99))),
                mean_wasted_s=("sim_wasted_task_s", "mean"),
                std_wasted_s=("sim_wasted_task_s", "std"),
                total_wasted_s=("sim_wasted_task_s", "sum"),
                total_clones=("sim_clones", "sum"),
            )
            .round(3)
            .reset_index()
        )
        return agg.to_dict(orient="records")

    # Paired significance tests across runs (align by run_tag)
    piv_time = per_run_df.pivot(index="run_tag", columns="policy", values="sim_job_time_s")
    piv_waste = per_run_df.pivot(index="run_tag", columns="policy", values="sim_wasted_task_s")
    interf_tags = sorted(per_run_df[per_run_df["interference"] != "none"]["run_tag"].unique())

    sig_targets = [
        "proposed_lam_1.50",
        "proposed_lam_2.00",
        "proposed_conformal_lam_1.50",
        "proposed_budget_10pct",
    ]
    if lgbm_art is not None:
        sig_targets.extend(["proposed_lgbm_lam_1.50", "proposed_lgbm_lam_2.00"])
    base_list = ("no_spec", "spark_default", "spark_tuned", "base_paper", "cbase_reactive", "late", "dolly", "wrangler")
    sig_tests: dict[str, Any] = {}
    for prop in sig_targets:
        sig_tests[prop] = {}
        for base in base_list:
            sig_tests[prop][f"vs_{base}"] = {
                "all_runs_job_time": paired_tests(piv_time[prop].to_numpy(), piv_time[base].to_numpy()),
                "interfered_runs_job_time": paired_tests(
                    piv_time.loc[interf_tags, prop].to_numpy(),
                    piv_time.loc[interf_tags, base].to_numpy(),
                ),
                "all_runs_wasted_s": paired_tests(piv_waste[prop].to_numpy(), piv_waste[base].to_numpy()),
                "interfered_runs_wasted_s": paired_tests(
                    piv_waste.loc[interf_tags, prop].to_numpy(),
                    piv_waste.loc[interf_tags, base].to_numpy(),
                ),
            }
        # Holm-Bonferroni correction across all 8 baseline comparisons for this target
        for metric_key in ("all_runs_job_time", "interfered_runs_job_time", "all_runs_wasted_s", "interfered_runs_wasted_s"):
            raw_ps = [sig_tests[prop][f"vs_{b}"][metric_key]["wilcoxon_p"] for b in base_list]
            holm_ps = holm_bonferroni(raw_ps)
            for b, hp in zip(base_list, holm_ps):
                sig_tests[prop][f"vs_{b}"][metric_key]["wilcoxon_holm_p"] = hp

    pred_eval = {
        "baseline_cpu_busy_thr": clf_metrics("baseline_prob_cpu_busy", 0.79),
        "baseline_non_spark_cpu_thr": clf_metrics("baseline_prob_non_spark", 0.05),
        "xgb_full": clf_metrics("pred_prob_straggler", thr),
    }
    if lgbm_art is not None:
        pred_eval["lgbm_full"] = clf_metrics("pred_prob_lgbm", float(lgbm_art["threshold"]))

    summary = {
        "total_runs": len(run_tags),
        "total_tasks": int(len(df)),
        "non_killed_tasks": int(len(nk)),
        "stragglers": int(y_true.sum()),
        "straggler_rate": round(float(y_true.mean()), 4),
        "frozen_predictor_eval": pred_eval,
        "frozen_duration_eval": {
            "ratio_mae": round(float(mean_absolute_error(nk["slowdown_ratio"], nk["est_d_self_ms"] / (nk["clean_baseline_ms"] * nk["norm_factor"]))), 4),
            "duration_mae_ms": round(float(mean_absolute_error(nk_act_ms, nk_pred_ms)), 1),
            "duration_r2": round(float(r2_score(nk_act_ms, nk_pred_ms)), 4),
        },
        "policy_all_runs": summarize_overall(per_run_df),
        "policy_interfered_runs": summarize_overall(per_run_df[per_run_df["interference"] != "none"]),
        "policy_clean_runs": summarize_overall(per_run_df[per_run_df["interference"] == "none"]),
        "significance_tests": sig_tests,
    }

    (out_dir / "phase8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
