"""Train Phase 6 duration estimators E[D(t, n)] and E[D_straggler(t, n)] strictly from train split."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.features import build_duration_feature_matrix, build_feature_matrix  # noqa: E402
from policy.risk_budget import ConformalRiskCalibrator  # noqa: E402


def fit_quantile_duration_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dur_cols: list[str],
) -> dict[str, Any]:
    """Train XGBoost quantile regressors (q50 general, q80/q25 straggler) with stage/iteration features."""
    X_tr, _ = build_duration_feature_matrix(train_df, fit_columns=dur_cols)
    X_va, _ = build_duration_feature_matrix(val_df, fit_columns=dur_cols)
    y_tr_log = np.log(np.clip(train_df["slowdown_ratio"].to_numpy(), 0.05, 50.0))
    y_va_log = np.log(np.clip(val_df["slowdown_ratio"].to_numpy(), 0.05, 50.0))

    q50_reg = XGBRegressor(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=5,
        objective="reg:quantileerror",
        quantile_alpha=0.50,
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=2,
    )
    q50_reg.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)

    tr_strag = train_df[train_df["is_straggler"] == 1].reset_index(drop=True)
    X_tr_s, _ = build_duration_feature_matrix(tr_strag, fit_columns=dur_cols)
    y_tr_s_log = np.log(np.clip(tr_strag["slowdown_ratio"].to_numpy(), 1.5, 50.0))

    q75_strag_reg = XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        min_child_weight=3,
        objective="reg:quantileerror",
        quantile_alpha=0.75,
        random_state=42,
        n_jobs=2,
    )
    q75_strag_reg.fit(X_tr_s, y_tr_s_log)

    q25_strag_reg = XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        min_child_weight=3,
        objective="reg:quantileerror",
        quantile_alpha=0.25,
        random_state=42,
        n_jobs=2,
    )
    q25_strag_reg.fit(X_tr_s, y_tr_s_log)

    return {
        "q50_reg": q50_reg,
        "q75_strag_reg": q75_strag_reg,
        "q25_strag_reg": q25_strag_reg,
        "dur_feature_columns": dur_cols,
    }


def make_other_node_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create a view where w15_* and active-task features come from the sibling node (strictly <= t0)."""
    out = df.copy()
    for col in list(df.columns):
        if col.startswith("other_w15_"):
            target_col = col.replace("other_w15_", "w15_", 1)
            if target_col in out.columns:
                out[target_col] = df[col]
    out["evlog_active_tasks_node_at_t0"] = df["evlog_active_tasks_other_at_t0"]
    out["evlog_active_tasks_other_at_t0"] = df["evlog_active_tasks_node_at_t0"]
    return out


def compute_norm_factors(df: pd.DataFrame, clean_baselines_path: Path) -> np.ndarray:
    baselines = json.loads(clean_baselines_path.read_text(encoding="utf-8"))
    factors = []
    for row in df.to_dict(orient="records"):
        key = f"{row['workload']}|{row['size']}|stage_{int(row['stage_idx'])}"
        med_bytes = float(baselines.get(key, {}).get("clean_median_bytes", 0.0))
        bt = float(row["bytes_total"])
        factors.append((bt / med_bytes) if (med_bytes > 0 and bt > 0) else 1.0)
    return np.asarray(factors, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 6 duration estimators.")
    parser.add_argument(
        "--predictions",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models" / "predictions.parquet"),
    )
    parser.add_argument(
        "--baselines",
        default=str(Path(__file__).resolve().parent.parent / "data" / "dataset" / "clean_baselines.json"),
    )
    parser.add_argument(
        "--predictor",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models" / "best_predictor.joblib"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models"),
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.predictions)
    predictor_art = joblib.load(args.predictor)
    feat_cols: list[str] = predictor_art["feature_columns"]
    clf = predictor_art["model"]

    nk = df[(df["killed"] == 0) & (df["failed"] == 0)].copy().reset_index(drop=True)
    train_df = nk[nk["split"] == "train"].reset_index(drop=True)
    val_df = nk[nk["split"] == "val"].reset_index(drop=True)
    test_df = nk[nk["split"] == "test"].reset_index(drop=True)

    X_train, _ = build_feature_matrix(train_df, include_task_features=True, fit_columns=feat_cols)
    X_val, _ = build_feature_matrix(val_df, include_task_features=True, fit_columns=feat_cols)
    X_test, _ = build_feature_matrix(test_df, include_task_features=True, fit_columns=feat_cols)

    y_train_log = np.log(np.clip(train_df["slowdown_ratio"].to_numpy(), 0.05, 50.0))
    y_val_log = np.log(np.clip(val_df["slowdown_ratio"].to_numpy(), 0.05, 50.0))

    # 1. General duration model: predicts log(slowdown_ratio)
    best_gen = None
    best_val_mae = 1e18
    best_cfg = None
    for max_depth in (3, 4):
        for reg_lam in (1.0, 3.0):
            reg = XGBRegressor(
                n_estimators=250,
                max_depth=max_depth,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=reg_lam,
                min_child_weight=5,
                early_stopping_rounds=25,
                random_state=42,
                n_jobs=2,
            )
            reg.fit(X_train, y_train_log, eval_set=[(X_val, y_val_log)], verbose=False)
            pred_val_ratio = np.exp(reg.predict(X_val))
            mae = float(mean_absolute_error(val_df["slowdown_ratio"], pred_val_ratio))
            if mae < best_val_mae:
                best_val_mae = mae
                best_gen = reg
                best_cfg = {"max_depth": max_depth, "reg_lambda": reg_lam, "best_iter": int(reg.best_iteration)}

    assert best_gen is not None

    # 2. Conditional straggler duration model: E[D | straggler=1, x_n, f_t]
    tr_strag = train_df[train_df["is_straggler"] == 1].reset_index(drop=True)
    X_tr_strag, _ = build_feature_matrix(tr_strag, include_task_features=True, fit_columns=feat_cols)
    y_tr_strag_log = np.log(np.clip(tr_strag["slowdown_ratio"].to_numpy(), 1.5, 50.0))

    strag_reg = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        min_child_weight=3,
        random_state=42,
        n_jobs=2,
    )
    strag_reg.fit(X_tr_strag, y_tr_strag_log)

    # 3. Quantile duration models with stage-type & iteration features
    _, dur_cols = build_duration_feature_matrix(train_df)
    q_models = fit_quantile_duration_models(train_df, val_df, dur_cols)

    # Evaluate general duration model on val and held-out test
    baselines_path = Path(args.baselines)
    eval_report: dict[str, Any] = {"general_best_cfg": best_cfg}
    for split_name, sub_df, X_sub in [("val", val_df, X_val), ("test", test_df, X_test)]:
        nf = compute_norm_factors(sub_df, baselines_path)
        pred_ratio = np.exp(best_gen.predict(X_sub))
        pred_ms = pred_ratio * sub_df["clean_baseline_ms"].to_numpy() * nf
        X_sub_q, _ = build_duration_feature_matrix(sub_df, fit_columns=dur_cols)
        q50_ratio = np.exp(q_models["q50_reg"].predict(X_sub_q))
        q50_ms = q50_ratio * sub_df["clean_baseline_ms"].to_numpy() * nf
        actual_ms = sub_df["duration_ms"].to_numpy()
        eval_report[split_name] = {
            "ratio_mae": round(float(mean_absolute_error(sub_df["slowdown_ratio"], pred_ratio)), 4),
            "duration_mae_ms": round(float(mean_absolute_error(actual_ms, pred_ms)), 1),
            "duration_r2": round(float(r2_score(actual_ms, pred_ms)), 4),
            "quantile_q50_mae_ms": round(float(mean_absolute_error(actual_ms, q50_ms)), 1),
            "quantile_q50_r2": round(float(r2_score(actual_ms, q50_ms)), 4),
        }

    # 4. Fit split conformal risk calibrator strictly on val split
    nf_val = compute_norm_factors(val_df, baselines_path)
    base_val_ms = val_df["clean_baseline_ms"].to_numpy() * nf_val
    val_pred_ms = np.exp(best_gen.predict(X_val)) * base_val_ms
    val_strag_ms = np.maximum(1.5, np.exp(strag_reg.predict(X_val))) * base_val_ms
    conformal_cal = ConformalRiskCalibrator.fit(
        p_val=val_df["pred_prob_straggler"].to_numpy(),
        y_val=val_df["is_straggler"].to_numpy(),
        actual_dur_ms=val_df["duration_ms"].to_numpy(),
        pred_dur_ms=val_pred_ms,
        pred_strag_ms=val_strag_ms,
        alpha_fp=0.05,
        alpha_dur=0.20,
    )
    eval_report["conformal_val_artifact"] = conformal_cal.artifact.to_dict() if conformal_cal.artifact else {}

    # Score full dataset (including killed rows for replay trace completeness) for Phase 6
    nf_all = compute_norm_factors(df, baselines_path)
    X_all_self, _ = build_feature_matrix(df, include_task_features=True, fit_columns=feat_cols)
    other_df = make_other_node_df(df)
    X_all_other, _ = build_feature_matrix(other_df, include_task_features=True, fit_columns=feat_cols)
    X_all_q_self, _ = build_duration_feature_matrix(df, fit_columns=dur_cols)
    X_all_q_other, _ = build_duration_feature_matrix(other_df, fit_columns=dur_cols)

    base_all = df["clean_baseline_ms"].to_numpy() * nf_all
    est_self_ratio = np.exp(best_gen.predict(X_all_self))
    est_other_ratio = np.exp(best_gen.predict(X_all_other))
    # Conditional straggler slowdown is floored at 1.5x by straggler definition
    est_strag_ratio = np.maximum(1.5, np.exp(strag_reg.predict(X_all_self)))
    est_q75_strag_ratio = np.maximum(1.5, np.exp(q_models["q75_strag_reg"].predict(X_all_q_self)))
    est_q75_strag_other = np.maximum(1.5, np.exp(q_models["q75_strag_reg"].predict(X_all_q_other)))

    out_df = df.copy()
    out_df["norm_factor"] = np.round(nf_all, 4)
    out_df["pred_prob_other"] = clf.predict_proba(X_all_other)[:, 1]
    out_df["est_d_self_ms"] = np.round(est_self_ratio * base_all, 1)
    out_df["est_d_other_ms"] = np.round(est_other_ratio * base_all, 1)
    out_df["est_d_straggler_ms"] = np.round(np.maximum(est_strag_ratio, est_self_ratio) * base_all, 1)
    out_df["est_q75_straggler_ms"] = np.round(np.maximum(est_q75_strag_ratio, est_self_ratio) * base_all, 1)

    p_self = out_df["pred_prob_straggler"].to_numpy()
    p_other = out_df["pred_prob_other"].to_numpy()
    d_self_s = out_df["est_d_self_ms"].to_numpy() / 1000.0
    d_other_s = out_df["est_d_other_ms"].to_numpy() / 1000.0
    d_strag_self_s = out_df["est_d_straggler_ms"].to_numpy() / 1000.0
    est_strag_other_ratio = np.maximum(1.5, np.exp(strag_reg.predict(X_all_other)))
    d_strag_other_s = (np.maximum(est_strag_other_ratio, est_other_ratio) * base_all) / 1000.0

    out_df["est_d_straggler_other_ms"] = np.round(d_strag_other_s * 1000.0, 1)
    out_df["est_q75_straggler_other_ms"] = np.round(np.maximum(est_q75_strag_other, est_other_ratio) * base_all, 1)
    out_df["est_saving_s"] = np.round(p_self * np.maximum(0.0, d_strag_self_s - d_other_s), 4)
    out_df["est_cost_s"] = np.round(np.minimum(d_strag_self_s, d_other_s), 4)
    out_df["est_saving_if_other_s"] = np.round(p_other * np.maximum(0.0, d_strag_other_s - d_self_s), 4)
    out_df["est_cost_if_other_s"] = np.round(np.minimum(d_strag_other_s, d_self_s), 4)

    # Conformal lower-confidence savings and upper-confidence costs
    conf_self = conformal_cal.score_batch(p_self, d_other_s, d_strag_self_s, base_all / 1000.0)
    conf_other = conformal_cal.score_batch(p_other, d_self_s, d_strag_other_s, base_all / 1000.0)
    out_df["conformal_gate"] = conf_self["conformal_gate"]
    out_df["conformal_saving_s"] = np.round(conf_self["conformal_saving_s"], 4)
    out_df["conformal_cost_s"] = np.round(conf_self["conformal_cost_s"], 4)
    out_df["conformal_gate_other"] = conf_other["conformal_gate"]
    out_df["conformal_saving_if_other_s"] = np.round(conf_other["conformal_saving_s"], 4)
    out_df["conformal_cost_if_other_s"] = np.round(conf_other["conformal_cost_s"], 4)

    out_dir = Path(args.out_dir)
    joblib.dump(
        {
            "general_reg": best_gen,
            "straggler_reg": strag_reg,
            "feature_columns": feat_cols,
            **q_models,
            "conformal_calibrator": conformal_cal,
        },
        out_dir / "duration_models.joblib",
    )
    out_df.to_parquet(out_dir / "policy_table.parquet", index=False)
    (out_dir / "duration_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()
