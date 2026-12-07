"""Trace-driven discrete-event replay simulator + baseline comparisons + lambda sweep."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Attempt:
    task_idx: int
    node: str
    start_ms: float
    duration_ms: float
    end_ms: float
    speculative: bool
    killed: bool = False
    finished: bool = False


def _empirical_node_duration_ms(
    stage_df: pd.DataFrame,
    target_node: str,
    task_norm_factor: float,
    clean_baseline_ms: float,
) -> float:
    """Estimate counterfactual duration on target_node purely from observed trace durations (never from ML model)."""
    sub = stage_df[(stage_df["node_id"] == target_node) & (stage_df["killed"] == 0)]
    if len(sub) > 0:
        med_norm = float(sub["norm_duration_ms"].median())
        return max(30.0, med_norm * task_norm_factor)
    return max(30.0, clean_baseline_ms * task_norm_factor)


def simulate_stage(
    stage_df: pd.DataFrame,
    policy: str,
    lam: float = 0.25,
    slots_per_node: int = 4,
    proactive_priority: str = "after_pending",
) -> dict[str, Any]:
    """Discrete-event simulation of one Spark stage with 4 slots per node and kill-on-first-completion."""
    tasks = stage_df[stage_df["killed"] == 0].sort_values(["launch_time_ms", "partition_id"]).reset_index(drop=True)
    if tasks.empty:
        return {"makespan_ms": 0.0, "wasted_ms": 0.0, "clones": 0, "killed_orig": 0, "killed_clone": 0}

    n_tasks = len(tasks)
    nodes = ("n1", "n2")
    orig_nodes = tasks["node_id"].astype(str).tolist()
    orig_durs = tasks["duration_ms"].astype(float).tolist()
    norm_factors = tasks["norm_factor"].astype(float).tolist()
    clean_bases = tasks["clean_baseline_ms"].astype(float).tolist()

    # Precompute counterfactual durations purely from observed trace medians on each node
    other_durs = [
        _empirical_node_duration_ms(
            stage_df,
            "n2" if orig_nodes[i] == "n1" else "n1",
            norm_factors[i],
            clean_bases[i],
        )
        for i in range(n_tasks)
    ]

    # Precompute node-conditioned proactive benefit/cost for both n1 and n2 (zero node mismatch!)
    savings_orig = tasks["est_saving_s"].astype(float).tolist()
    costs_orig = tasks["est_cost_s"].astype(float).tolist()
    savings_other = tasks["est_saving_if_other_s"].astype(float).tolist()
    costs_other = tasks["est_cost_if_other_s"].astype(float).tolist()
    est_other_ms = tasks["est_d_other_ms"].astype(float).tolist()

    def is_proactive_approved(ti: int, running_node: str) -> bool:
        if policy != "proposed_proactive":
            return False
        if running_node == orig_nodes[ti]:
            s_val, c_val = savings_orig[ti], costs_orig[ti]
        else:
            s_val, c_val = savings_other[ti], costs_other[ti]
        return s_val > lam * max(c_val, 1e-6)

    # Discrete-event state
    t = 0.0
    pending: list[int] = list(range(n_tasks))
    clone_queue: list[tuple[int, str]] = []  # (task_idx, target_node)
    running: dict[str, list[Attempt]] = {"n1": [], "n2": []}
    gated_nodes: set[str] = set()  # nodes proactively drained for this stage after a clone-kill
    task_attempts: dict[int, list[Attempt]] = {i: [] for i in range(n_tasks)}
    completed_durs: list[float] = []
    completed_tasks: set[int] = set()
    clones_launched = 0
    wasted_ms = 0.0
    killed_orig = 0
    killed_clone = 0

    def has_attempt_on_node(ti: int, node: str) -> bool:
        return any(a.node == node for a in task_attempts[ti])

    def dispatch_node(node: str, now_ms: float) -> None:
        nonlocal clones_launched
        while len(running[node]) < slots_per_node:
            dispatched = False
            # Option 1: proactive clones queued for this node (when immediate_gate priority is set)
            if proactive_priority == "immediate_gate" and clone_queue:
                for idx, (ti, tgt) in enumerate(clone_queue):
                    if tgt == node and ti not in completed_tasks and not has_attempt_on_node(ti, node):
                        clone_queue.pop(idx)
                        dur = other_durs[ti] if node != orig_nodes[ti] else orig_durs[ti]
                        att = Attempt(ti, node, now_ms, dur, now_ms + dur, speculative=True)
                        running[node].append(att)
                        task_attempts[ti].append(att)
                        clones_launched += 1
                        dispatched = True
                        break
                if dispatched:
                    continue

            # Option 2: normal pending tasks (skip if node is gated after proactive clone-kill)
            if node not in gated_nodes:
                chosen_idx = None
                for idx, ti in enumerate(pending):
                    if orig_nodes[ti] == node:
                        chosen_idx = idx
                        break
                if chosen_idx is None and pending:
                    chosen_idx = 0
                if chosen_idx is not None:
                    ti = pending.pop(chosen_idx)
                    dur = orig_durs[ti] if node == orig_nodes[ti] else other_durs[ti]
                    att = Attempt(ti, node, now_ms, dur, now_ms + dur, speculative=False)
                    running[node].append(att)
                    task_attempts[ti].append(att)
                    # Evaluate proactive cloning using THIS node's pre-launch features
                    if is_proactive_approved(ti, node):
                        other_n = "n2" if node == "n1" else "n1"
                        clone_queue.append((ti, other_n))
                    continue

            # Option 3: reactive/proactive clone queue when pending tasks are drained
            if clone_queue:
                for idx, (ti, tgt) in enumerate(clone_queue):
                    if tgt == node and ti not in completed_tasks and not has_attempt_on_node(ti, node):
                        clone_queue.pop(idx)
                        dur = other_durs[ti] if node != orig_nodes[ti] else orig_durs[ti]
                        att = Attempt(ti, node, now_ms, dur, now_ms + dur, speculative=True)
                        running[node].append(att)
                        task_attempts[ti].append(att)
                        clones_launched += 1
                        dispatched = True
                        break
                if dispatched:
                    continue
            break

    def reactive_check(now_ms: float) -> None:
        nonlocal clones_launched
        if policy not in ("spark_default", "spark_tuned", "base_paper", "cbase_reactive"):
            return
        if policy == "spark_default":
            q, mult, min_rt = 0.75, 1.5, 100.0
        elif policy == "spark_tuned":
            q, mult, min_rt = 0.50, 1.3, 500.0
        elif policy == "base_paper":
            q, mult, min_rt = 0.50, 1.5, 250.0
        else:  # cbase_reactive
            q, mult, min_rt = 0.50, 1.4, 500.0

        req_done = math.floor(q * n_tasks)
        if len(completed_durs) < max(1, req_done):
            return

        med = float(np.median(completed_durs))
        thresh = max(min_rt, mult * med)

        # Find speculatable running tasks (longest elapsed first)
        candidates: list[tuple[float, Attempt]] = []
        for node in nodes:
            for att in running[node]:
                elapsed = now_ms - att.start_ms
                if len(task_attempts[att.task_idx]) > 1:
                    continue
                if elapsed < thresh:
                    continue
                if policy in ("base_paper", "cbase_reactive"):
                    # Estimate remaining time using observed slowdown vs median or node-est clone time
                    t_rem_est = max(0.0, est_other_ms[att.task_idx] * 2.0 - elapsed) if elapsed < med * 2 else elapsed
                    # Better reactive progress estimate: remaining >= max(0.5*med, elapsed * 0.5)
                    t_rem = max(0.5 * med, elapsed * 0.75)
                    d_clone_est = est_other_ms[att.task_idx]
                    if policy == "base_paper":
                        if t_rem <= d_clone_est:
                            continue
                    else:
                        benefit = t_rem - d_clone_est
                        cost = min(t_rem, d_clone_est)
                        if benefit <= lam * max(cost, 1.0):
                            continue
                candidates.append((elapsed, att))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _elapsed, att in candidates:
            other_n = "n2" if att.node == "n1" else "n1"
            if len(running[other_n]) < slots_per_node and not has_attempt_on_node(att.task_idx, other_n):
                dur = other_durs[att.task_idx] if other_n != orig_nodes[att.task_idx] else orig_durs[att.task_idx]
                clone = Attempt(att.task_idx, other_n, now_ms, dur, now_ms + dur, speculative=True)
                running[other_n].append(clone)
                task_attempts[att.task_idx].append(clone)
                clones_launched += 1

    # Initial dispatch at t = 0
    for n in nodes:
        dispatch_node(n, t)
    # Second pass in case proactive clones queued by n2 can immediately grab spare n1 slots (or vice versa)
    for n in nodes:
        dispatch_node(n, t)

    next_spec_tick = 100.0 if policy in ("spark_default", "spark_tuned", "base_paper", "cbase_reactive") else float("inf")

    while len(completed_tasks) < n_tasks:
        next_finish = min(
            (att.end_ms for n in nodes for att in running[n]),
            default=float("inf"),
        )
        t = min(next_finish, next_spec_tick)
        if math.isinf(t):
            break

        # Process task completions at timestamp t
        if next_finish <= t + 1e-9:
            for n in nodes:
                still_running = []
                for att in running[n]:
                    if att.end_ms <= t + 1e-9:
                        att.finished = True
                        ti = att.task_idx
                        if ti not in completed_tasks:
                            completed_tasks.add(ti)
                            completed_durs.append(att.duration_ms)
                            # Kill all other active attempts for ti
                            for other_att in task_attempts[ti]:
                                if other_att is not att and not other_att.finished and not other_att.killed:
                                    other_att.killed = True
                                    wasted_ms += max(0.0, t - other_att.start_ms)
                                    if other_att.speculative:
                                        killed_clone += 1
                                    else:
                                        killed_orig += 1
                                        if policy == "proposed_proactive" and proactive_priority == "immediate_gate" and len(gated_nodes) == 0:
                                            gated_nodes.add(other_att.node)
                            # Remove killed attempts from running lists
                            for nn in nodes:
                                running[nn] = [a for a in running[nn] if not a.killed]
                    else:
                        still_running.append(att)
                running[n] = [a for a in still_running if not a.killed]

        if t >= next_spec_tick - 1e-9:
            reactive_check(t)
            next_spec_tick += 100.0

        # Dispatch free slots
        for n in nodes:
            dispatch_node(n, t)
        for n in nodes:
            dispatch_node(n, t)

    return {
        "makespan_ms": round(t, 2),
        "wasted_ms": round(wasted_ms, 2),
        "clones": clones_launched,
        "killed_orig": killed_orig,
        "killed_clone": killed_clone,
    }


def simulate_run(
    run_df: pd.DataFrame,
    policy: str,
    lam: float = 0.25,
    proactive_priority: str = "after_pending",
) -> dict[str, Any]:
    total_makespan_ms = 0.0
    total_wasted_ms = 0.0
    total_clones = 0
    total_killed_orig = 0
    total_killed_clone = 0

    for _sid, stage_df in run_df.groupby("stage_idx"):
        res = simulate_stage(stage_df, policy=policy, lam=lam, proactive_priority=proactive_priority)
        total_makespan_ms += res["makespan_ms"]
        total_wasted_ms += res["wasted_ms"]
        total_clones += res["clones"]
        total_killed_orig += res["killed_orig"]
        total_killed_clone += res["killed_clone"]

    return {
        "sim_job_time_s": round(total_makespan_ms / 1000.0, 3),
        "sim_wasted_task_s": round(total_wasted_ms / 1000.0, 3),
        "sim_clones": total_clones,
        "killed_orig": total_killed_orig,
        "killed_clone": total_killed_clone,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate replay simulator and run policy comparisons + lambda sweep.")
    parser.add_argument(
        "--policy-table",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models" / "policy_table.parquet"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "policy"),
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.policy_table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Simulator validation: compare replay(no_spec) & replay(spark_default) on spec=off cpu_contend n2 runs
    # against REAL recorded spec=off and spec=default (r01_val) runs!
    val_rows = []
    for wl in ("wordcount", "sort", "groupby"):
        off_tag = f"{wl}__small__cpu_contend__n2__spec-off__r01_ds"
        real_def_tag = f"{wl}__small__cpu_contend__n2__spec-default__r01_val"

        off_df = df[df["run_tag"] == off_tag]
        real_def_df = df[df["run_tag"] == real_def_tag]

        real_off_stage_s = round(
            off_df.groupby("stage_idx").apply(
                lambda g: (g["finish_time_ms"].max() - g["launch_time_ms"].min()) / 1000.0,
                include_groups=False,
            ).sum(),
            3,
        )
        real_def_stage_s = round(
            real_def_df.groupby("stage_idx").apply(
                lambda g: (g["finish_time_ms"].max() - g["launch_time_ms"].min()) / 1000.0,
                include_groups=False,
            ).sum(),
            3,
        )
        real_def_wasted_s = round(
            real_def_df.loc[real_def_df["killed"] == 1, "duration_ms"].sum() / 1000.0,
            3,
        )
        real_def_clones = int(real_def_df["speculative"].sum())

        sim_off = simulate_run(off_df, "no_spec")
        sim_def = simulate_run(off_df, "spark_default")

        val_rows.append({
            "workload": wl,
            "real_off_stage_sum_s": real_off_stage_s,
            "sim_no_spec_s": sim_off["sim_job_time_s"],
            "real_default_stage_sum_s": real_def_stage_s,
            "sim_spark_default_s": sim_def["sim_job_time_s"],
            "real_default_clones": real_def_clones,
            "sim_default_clones": sim_def["sim_clones"],
            "real_default_wasted_s": real_def_wasted_s,
            "sim_default_wasted_s": sim_def["sim_wasted_task_s"],
        })

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(out_dir / "replay_validation.csv", index=False)

    # 2. Evaluate all policies on ALL spec=off runs across val + test (held-out from model training!)
    eval_runs = df[(df["split"].isin(["val", "test"])) & (df["speculation"] == "off")].copy()

    policies = [
        ("no_spec", 0.0, "after_pending"),
        ("spark_default", 0.0, "after_pending"),
        ("spark_tuned", 0.0, "after_pending"),
        ("base_paper", 0.0, "after_pending"),
        ("cbase_reactive", 0.2, "after_pending"),
    ]
    for mode in ("after_pending", "immediate_gate"):
        for lam in (0.10, 0.25, 0.50, 0.80, 1.00, 1.50, 2.00, 3.00):
            policies.append(("proposed_proactive", lam, mode))

    all_results = []
    for pol, lam, mode in policies:
        if pol != "proposed_proactive":
            label = pol
        else:
            short_m = "tail" if mode == "after_pending" else "gate"
            label = f"proposed_{short_m}_lam_{lam:.2f}"
        for rt, run_df in eval_runs.groupby("run_tag"):
            res = simulate_run(run_df, policy=pol, lam=lam, proactive_priority=mode)
            meta = run_df.iloc[0]
            all_results.append({
                "policy": label,
                "base_policy": pol,
                "lambda": lam,
                "run_tag": rt,
                "split": meta["split"],
                "workload": meta["workload"],
                "interference": meta["interference"],
                "target_node": meta["target_node"],
                **res,
            })

    res_df = pd.DataFrame(all_results)
    res_df.to_csv(out_dir / "replay_per_run.csv", index=False)

    def summarize(sub: pd.DataFrame) -> pd.DataFrame:
        return sub.groupby("policy").agg(
            runs=("run_tag", "count"),
            mean_job_s=("sim_job_time_s", "mean"),
            p95_job_s=("sim_job_time_s", lambda s: float(np.percentile(s, 95))),
            p99_job_s=("sim_job_time_s", lambda s: float(np.percentile(s, 99))),
            mean_wasted_s=("sim_wasted_task_s", "mean"),
            total_wasted_s=("sim_wasted_task_s", "sum"),
            total_clones=("sim_clones", "sum"),
        ).round(3).reset_index()

    summary_all = summarize(res_df)
    summary_interfered = summarize(res_df[res_df["interference"] != "none"])
    summary_clean = summarize(res_df[res_df["interference"] == "none"])

    summary_all.to_csv(out_dir / "policy_summary_heldout.csv", index=False)
    summary_interfered.to_csv(out_dir / "policy_summary_interfered.csv", index=False)
    summary_clean.to_csv(out_dir / "policy_summary_clean.csv", index=False)

    print("=== REPLAY VALIDATION (real spec=default vs sim spark_default) ===")
    print(val_df.to_string(index=False))
    print("\n=== HELD-OUT POLICY SUMMARY (ALL VAL+TEST SPEC-OFF RUNS) ===")
    print(summary_all.sort_values("mean_job_s").to_string(index=False))
    print("\n=== HELD-OUT INTERFERED RUNS ONLY ===")
    print(summary_interfered.sort_values("mean_job_s").to_string(index=False))
    print("\n=== HELD-OUT CLEAN RUNS ONLY ===")
    print(summary_clean.sort_values("mean_job_s").to_string(index=False))


if __name__ == "__main__":
    main()
