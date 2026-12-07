"""Train and evaluate Phase 5 straggler predictors (threshold baselines, linear, GBDT) with run-level splits."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.features import build_feature_matrix  # noqa: E402


def tune_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred = (y_prob >= thr).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 3)


def eval_probs(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float]:
    pred_thr = (y_prob >= thr).astype(int)
    pred_05 = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": thr,
        "precision_at_thr": round(float(precision_score(y_true, pred_thr, zero_division=0)), 4),
        "recall_at_thr": round(float(recall_score(y_true, pred_thr, zero_division=0)), 4),
        "f1_at_thr": round(float(f1_score(y_true, pred_thr, zero_division=0)), 4),
        "precision_at_05": round(float(precision_score(y_true, pred_05, zero_division=0)), 4),
        "recall_at_05": round(float(recall_score(y_true, pred_05, zero_division=0)), 4),
        "f1_at_05": round(float(f1_score(y_true, pred_05, zero_division=0)), 4),
    }


def measure_latency_us(predict_fn: Any, X: pd.DataFrame, repeats: int = 20) -> float:
    # Batch timing + single-row timing check
    t0 = time.perf_counter()
    for _ in range(repeats):
        predict_fn(X)
    elapsed = time.perf_counter() - t0
    per_task_us = (elapsed / (repeats * max(len(X), 1))) * 1e6
    return round(float(per_task_us), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Phase 5 straggler predictors.")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parent.parent / "data" / "dataset" / "tasks_dataset.parquet"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models"),
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.dataset)
    # Train & evaluate probability predictor on completed attempts (killed==0, failed==0)
    nk = df[(df["killed"] == 0) & (df["failed"] == 0)].reset_index(drop=True)

    train_df = nk[nk["split"] == "train"].reset_index(drop=True)
    val_df = nk[nk["split"] == "val"].reset_index(drop=True)
    test_df = nk[nk["split"] == "test"].reset_index(drop=True)
    test_off_df = test_df[test_df["speculation"] == "off"].reset_index(drop=True)

    # Verify zero run overlap across splits
    assert len(set(train_df.run_tag) & set(val_df.run_tag)) == 0
    assert len(set(train_df.run_tag) & set(test_df.run_tag)) == 0
    assert len(set(val_df.run_tag) & set(test_df.run_tag)) == 0

    y_train = train_df["is_straggler"].to_numpy()
    y_val = val_df["is_straggler"].to_numpy()
    y_test = test_df["is_straggler"].to_numpy()
    y_test_off = test_off_df["is_straggler"].to_numpy()

    X_train_full, feat_cols_full = build_feature_matrix(train_df, include_task_features=True)
    X_val_full, _ = build_feature_matrix(val_df, include_task_features=True, fit_columns=feat_cols_full)
    X_test_full, _ = build_feature_matrix(test_df, include_task_features=True, fit_columns=feat_cols_full)
    X_test_off_full, _ = build_feature_matrix(test_off_df, include_task_features=True, fit_columns=feat_cols_full)

    X_train_tel, feat_cols_tel = build_feature_matrix(train_df, include_task_features=False)
    X_val_tel, _ = build_feature_matrix(val_df, include_task_features=False, fit_columns=feat_cols_tel)
    X_test_tel, _ = build_feature_matrix(test_df, include_task_features=False, fit_columns=feat_cols_tel)
    X_test_off_tel, _ = build_feature_matrix(test_off_df, include_task_features=False, fit_columns=feat_cols_tel)

    results: dict[str, Any] = {}

    # 1. Trivial threshold baselines
    for name, col in [
        ("baseline_cpu_busy_thr", "w15_cpu_busy_mean"),
        ("baseline_non_spark_cpu_thr", "w15_non_spark_cpu_proxy"),
    ]:
        p_val = np.clip(val_df[col].to_numpy() / 100.0, 0.0, 1.0)
        p_test = np.clip(test_df[col].to_numpy() / 100.0, 0.0, 1.0)
        p_test_off = np.clip(test_off_df[col].to_numpy() / 100.0, 0.0, 1.0)
        thr = tune_f1_threshold(y_val, p_val)
        results[name] = {
            "val": eval_probs(y_val, p_val, thr),
            "test": eval_probs(y_test, p_test, thr),
            "test_spec_off": eval_probs(y_test_off, p_test_off, thr),
            "latency_us_per_task": 0.1,
        }

    # 2. Logistic Regression (linear baseline)
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
    ])
    logreg.fit(X_train_full, y_train)
    p_val = logreg.predict_proba(X_val_full)[:, 1]
    thr = tune_f1_threshold(y_val, p_val)
    results["logreg_full"] = {
        "val": eval_probs(y_val, p_val, thr),
        "test": eval_probs(y_test, logreg.predict_proba(X_test_full)[:, 1], thr),
        "test_spec_off": eval_probs(y_test_off, logreg.predict_proba(X_test_off_full)[:, 1], thr),
        "latency_us_per_task": measure_latency_us(logreg.predict_proba, X_test_full),
    }

    # 3. HistGradientBoosting (scikit-learn GBDT)
    hgb = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=42,
    )
    hgb.fit(X_train_full, y_train)
    p_val = hgb.predict_proba(X_val_full)[:, 1]
    thr = tune_f1_threshold(y_val, p_val)
    results["hist_gbdt_full"] = {
        "val": eval_probs(y_val, p_val, thr),
        "test": eval_probs(y_test, hgb.predict_proba(X_test_full)[:, 1], thr),
        "test_spec_off": eval_probs(y_test_off, hgb.predict_proba(X_test_off_full)[:, 1], thr),
        "latency_us_per_task": measure_latency_us(hgb.predict_proba, X_test_full),
    }

    # 4. XGBoost ablation: telemetry-only vs full (telemetry + active-task + task features)
    xgb_tel = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )
    xgb_tel.fit(X_train_tel, y_train)
    p_val_tel = xgb_tel.predict_proba(X_val_tel)[:, 1]
    thr_tel = tune_f1_threshold(y_val, p_val_tel)
    results["xgb_telemetry_only"] = {
        "val": eval_probs(y_val, p_val_tel, thr_tel),
        "test": eval_probs(y_test, xgb_tel.predict_proba(X_test_tel)[:, 1], thr_tel),
        "test_spec_off": eval_probs(y_test_off, xgb_tel.predict_proba(X_test_off_tel)[:, 1], thr_tel),
        "latency_us_per_task": measure_latency_us(xgb_tel.predict_proba, X_test_tel),
    }

    # Tune XGBoost depth/regularization strictly on val PR-AUC / Brier
    best_cfg = None
    best_val_pr = -1.0
    best_xgb = None
    for max_depth in (3, 4, 5):
        for min_child in (3, 5, 10):
            for reg_lam in (1.0, 3.0):
                clf = XGBClassifier(
                    n_estimators=300,
                    max_depth=max_depth,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=reg_lam,
                    min_child_weight=min_child,
                    eval_metric="logloss",
                    early_stopping_rounds=25,
                    random_state=42,
                    n_jobs=2,
                )
                clf.fit(X_train_full, y_train, eval_set=[(X_val_full, y_val)], verbose=False)
                pr = average_precision_score(y_val, clf.predict_proba(X_val_full)[:, 1])
                if pr > best_val_pr:
                    best_val_pr = pr
                    best_cfg = {
                        "max_depth": max_depth,
                        "min_child_weight": min_child,
                        "reg_lambda": reg_lam,
                        "best_iteration": int(clf.best_iteration),
                    }
                    best_xgb = clf

    assert best_xgb is not None
    p_val_xgb = best_xgb.predict_proba(X_val_full)[:, 1]
    thr_xgb = tune_f1_threshold(y_val, p_val_xgb)
    results["xgb_full"] = {
        "best_cfg": best_cfg,
        "val": eval_probs(y_val, p_val_xgb, thr_xgb),
        "test": eval_probs(y_test, best_xgb.predict_proba(X_test_full)[:, 1], thr_xgb),
        "test_spec_off": eval_probs(y_test_off, best_xgb.predict_proba(X_test_off_full)[:, 1], thr_xgb),
        "latency_us_per_task": measure_latency_us(best_xgb.predict_proba, X_test_full),
    }

    # Optional LightGBM (tuned strictly on val PR-AUC) if libgomp.so.1 is available
    best_lgbm = None
    best_lgb_cfg = None
    thr_lgb = 0.5
    lgbm_single_ms = None
    try:
        import lightgbm as lgb  # type: ignore

        best_lgb_pr = -1.0
        for max_depth, num_leaves in ((3, 7), (4, 15), (5, 23)):
            for min_child in (5, 15):
                for reg_lam in (1.0, 3.0):
                    clf_lgb = lgb.LGBMClassifier(
                        n_estimators=300,
                        max_depth=max_depth,
                        num_leaves=num_leaves,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        min_child_samples=min_child,
                        reg_lambda=reg_lam,
                        random_state=42,
                        n_jobs=2,
                        verbose=-1,
                    )
                    clf_lgb.fit(
                        X_train_full,
                        y_train,
                        eval_set=[(X_val_full, y_val)],
                        callbacks=[lgb.early_stopping(25, verbose=False)],
                    )
                    pr_lgb = average_precision_score(y_val, clf_lgb.predict_proba(X_val_full)[:, 1])
                    if pr_lgb > best_lgb_pr:
                        best_lgb_pr = pr_lgb
                        best_lgbm = clf_lgb
                        best_lgb_cfg = {
                            "max_depth": max_depth,
                            "num_leaves": num_leaves,
                            "min_child_samples": min_child,
                            "reg_lambda": reg_lam,
                            "best_iteration": int(clf_lgb.best_iteration_ or clf_lgb.n_estimators),
                        }

        assert best_lgbm is not None
        p_val_lgb = best_lgbm.predict_proba(X_val_full)[:, 1]
        thr_lgb = tune_f1_threshold(y_val, p_val_lgb)
        results["lgbm_full"] = {
            "best_cfg": best_lgb_cfg,
            "val": eval_probs(y_val, p_val_lgb, thr_lgb),
            "test": eval_probs(y_test, best_lgbm.predict_proba(X_test_full)[:, 1], thr_lgb),
            "test_spec_off": eval_probs(y_test_off, best_lgbm.predict_proba(X_test_off_full)[:, 1], thr_lgb),
            "latency_us_per_task": measure_latency_us(best_lgbm.predict_proba, X_test_full),
        }
        one_row_lgb = X_test_full.iloc[[0]]
        t0_l = time.perf_counter()
        for _ in range(500):
            best_lgbm.predict_proba(one_row_lgb)
        lgbm_single_ms = round(((time.perf_counter() - t0_l) / 500.0) * 1000.0, 3)
    except OSError as exc:
        results["lgbm_skipped"] = f"LightGBM unavailable ({exc})"

    # Top feature importances from best_xgb
    importances = sorted(
        zip(feat_cols_full, [round(float(x), 4) for x in best_xgb.feature_importances_]),
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]

    # Measure single-task inference latency (realistic online scheduler call)
    one_row = X_test_full.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(500):
        best_xgb.predict_proba(one_row)
    single_row_ms = round(((time.perf_counter() - t0) / 500.0) * 1000.0, 3)

    # Save winning model + full dataset predictions (for Phase 6 replay)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": "xgb_full",
        "model": best_xgb,
        "feature_columns": feat_cols_full,
        "threshold": thr_xgb,
    }
    joblib.dump(artifact, out_dir / "best_predictor.joblib")

    X_all_full, _ = build_feature_matrix(df, include_task_features=True, fit_columns=feat_cols_full)
    pred_df = df.copy()
    pred_df["pred_prob_straggler"] = best_xgb.predict_proba(X_all_full)[:, 1]
    if best_lgbm is not None:
        joblib.dump(
            {
                "model_name": "lgbm_full",
                "model": best_lgbm,
                "feature_columns": feat_cols_full,
                "threshold": thr_lgb,
            },
            out_dir / "lgbm_predictor.joblib",
        )
        pred_df["pred_prob_lgbm"] = best_lgbm.predict_proba(X_all_full)[:, 1]
    pred_df["baseline_prob_non_spark"] = np.clip(pred_df["w15_non_spark_cpu_proxy"].to_numpy() / 100.0, 0.0, 1.0)
    pred_df.to_parquet(out_dir / "predictions.parquet", index=False)

    report = {
        "splits_nk_counts": {
            "train": {"tasks": int(len(train_df)), "stragglers": int(y_train.sum())},
            "val": {"tasks": int(len(val_df)), "stragglers": int(y_val.sum())},
            "test": {"tasks": int(len(test_df)), "stragglers": int(y_test.sum())},
            "test_spec_off": {"tasks": int(len(test_off_df)), "stragglers": int(y_test_off.sum())},
        },
        "models": results,
        "xgb_full_top_features": importances,
        "xgb_single_task_inference_ms": single_row_ms,
        "lgbm_single_task_inference_ms": lgbm_single_ms,
    }
    (out_dir / "predictor_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
