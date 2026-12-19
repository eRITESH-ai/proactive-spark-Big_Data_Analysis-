"""Per-node telemetry collector sampling CPU, memory, disk, network, Spark processes, and REST API."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import psutil
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from telemetry.config import ClusterConfig, NodeConfig, load_cluster_config  # noqa: E402


class SparkRestPoller:
    """Polls Spark Worker UI and Driver UI REST endpoints for node-scoped metrics."""

    def __init__(self, cluster_cfg: ClusterConfig, node_cfg: NodeConfig, timeout_s: float = 0.4) -> None:
        self.cluster_cfg = cluster_cfg
        self.node_cfg = node_cfg
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self._prev_ts: float | None = None
        self._prev_completed: int | None = None
        self._prev_gc_ms: int | None = None
        self._prev_shuffle_r: int | None = None
        self._prev_shuffle_w: int | None = None

    def _get_json(self, url: str) -> Any | None:
        try:
            resp = self.session.get(url, timeout=self.timeout_s)
            if resp.status_code == 200:
                return resp.json()
        except requests.RequestException:
            return None
        return None

    def _find_driver_executors(self) -> tuple[str | None, list[dict]]:
        # Check common Spark Driver UI ports (4040..4043) on master/driver host
        for port in (4040, 4041, 4042, 4043):
            apps = self._get_json(f"http://{self.cluster_cfg.spark_master_host}:{port}/api/v1/applications")
            if not apps or not isinstance(apps, list):
                continue
            app_id = apps[0].get("id")
            if not app_id:
                continue
            execs = self._get_json(
                f"http://{self.cluster_cfg.spark_master_host}:{port}/api/v1/applications/{app_id}/executors"
            )
            if isinstance(execs, list):
                return app_id, execs
        return None, []

    def poll(self, now: float) -> dict[str, Any]:
        worker_url = f"http://{self.node_cfg.host}:{self.node_cfg.worker_webui_port}/json/"
        worker_json = self._get_json(worker_url) or {}

        app_id, execs = self._find_driver_executors()
        node_prefix = f"{self.node_cfg.host}:"

        active_tasks = 0
        completed_tasks = 0
        failed_tasks = 0
        gc_time_ms = 0
        mem_used_bytes = 0
        max_mem_bytes = 0
        shuffle_r_bytes = 0
        shuffle_w_bytes = 0
        matched_execs = 0

        for ex in execs:
            if str(ex.get("id")) == "driver":
                continue
            host_port = str(ex.get("hostPort", ""))
            if not host_port.startswith(node_prefix):
                continue
            matched_execs += 1
            active_tasks += int(ex.get("activeTasks", 0) or 0)
            completed_tasks += int(ex.get("completedTasks", 0) or 0)
            failed_tasks += int(ex.get("failedTasks", 0) or 0)
            gc_time_ms += int(ex.get("totalGCTime", 0) or 0)
            mem_used_bytes += int(ex.get("memoryUsed", 0) or 0)
            max_mem_bytes += int(ex.get("maxMemory", 0) or 0)
            shuffle_r_bytes += int(ex.get("totalShuffleRead", 0) or 0)
            shuffle_w_bytes += int(ex.get("totalShuffleWrite", 0) or 0)

        dt_s = (now - self._prev_ts) if (self._prev_ts is not None and now > self._prev_ts) else None
        completed_s = 0.0
        gc_ms_s = 0.0
        shuf_r_mb_s = 0.0
        shuf_w_mb_s = 0.0

        if dt_s and matched_execs > 0 and self._prev_completed is not None and completed_tasks >= self._prev_completed:
            completed_s = (completed_tasks - self._prev_completed) / dt_s
            gc_ms_s = max(0, gc_time_ms - (self._prev_gc_ms or 0)) / dt_s
            shuf_r_mb_s = max(0, shuffle_r_bytes - (self._prev_shuffle_r or 0)) / (1024 * 1024 * dt_s)
            shuf_w_mb_s = max(0, shuffle_w_bytes - (self._prev_shuffle_w or 0)) / (1024 * 1024 * dt_s)

        if matched_execs > 0:
            self._prev_ts = now
            self._prev_completed = completed_tasks
            self._prev_gc_ms = gc_time_ms
            self._prev_shuffle_r = shuffle_r_bytes
            self._prev_shuffle_w = shuffle_w_bytes
        else:
            self._prev_ts = None
            self._prev_completed = None
            self._prev_gc_ms = None
            self._prev_shuffle_r = None
            self._prev_shuffle_w = None

        return {
            "spark_app_id": app_id,
            "worker_cores_used": int(worker_json.get("coresused", 0) or 0),
            "worker_mem_used_mb": int(worker_json.get("memoryused", 0) or 0),
            "worker_executors": len(worker_json.get("executors", []) or []),
            "spark_active_tasks": active_tasks,
            "spark_completed_tasks_s": round(completed_s, 3),
            "spark_failed_tasks": failed_tasks,
            "spark_gc_time_ms_s": round(gc_ms_s, 3),
            "spark_exec_mem_used_mb": round(mem_used_bytes / (1024 * 1024), 3),
            "spark_exec_max_mem_mb": round(max_mem_bytes / (1024 * 1024), 3),
            "spark_shuffle_read_mb_s": round(shuf_r_mb_s, 3),
            "spark_shuffle_write_mb_s": round(shuf_w_mb_s, 3),
        }


class NodeProcessTracker:
    """Tracks Worker + Executor + child processes scoped to a single node_id."""

    def __init__(self, node_cfg: NodeConfig) -> None:
        self.node_cfg = node_cfg
        self._cpu_samples: dict[int, float] = {}
        self._prev_ctx: tuple[int, int] | None = None
        self._prev_ts: float | None = None

    def _find_worker_pids(self) -> set[int]:
        worker_pids: set[int] = set()
        port_flag = str(self.node_cfg.worker_webui_port)
        inst_flag = self.node_cfg.worker_instance
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = proc.info.get("cmdline") or []
                if not cmd:
                    continue
                joined = " ".join(cmd)
                if "org.apache.spark.deploy.worker.Worker" in joined and port_flag in cmd:
                    worker_pids.add(proc.info["pid"])
                elif "CoarseGrainedExecutorBackend" in joined and f"worker-{inst_flag}" in joined:
                    worker_pids.add(proc.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return worker_pids

    def _collect_subtree(self, roots: set[int]) -> list[psutil.Process]:
        if not roots:
            return []
        children_map: dict[int, list[psutil.Process]] = {}
        by_pid: dict[int, psutil.Process] = {}
        for proc in psutil.process_iter(["pid", "ppid"]):
            try:
                pid = proc.info["pid"]
                ppid = proc.info["ppid"]
                by_pid[pid] = proc
                children_map.setdefault(ppid, []).append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        visited: set[int] = set()
        stack = list(roots)
        result: list[psutil.Process] = []
        while stack:
            pid = stack.pop()
            if pid in visited:
                continue
            visited.add(pid)
            if pid in by_pid:
                result.append(by_pid[pid])
            for child in children_map.get(pid, []):
                if child.pid not in visited:
                    stack.append(child.pid)
        return result

    def _read_proc_ctx_switches(self, pid: int) -> tuple[int, int]:
        vol = 0
        invol = 0
        task_dir = Path(f"/proc/{pid}/task")
        try:
            for tid_status in task_dir.glob("*/status"):
                try:
                    for line in tid_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.startswith("voluntary_ctxt_switches:"):
                            vol += int(line.split(":", 1)[1].strip())
                        elif line.startswith("nonvoluntary_ctxt_switches:"):
                            invol += int(line.split(":", 1)[1].strip())
                except OSError:
                    continue
        except OSError:
            pass
        return vol, invol

    def sample(self, now: float) -> dict[str, Any]:
        roots = self._find_worker_pids()
        procs = self._collect_subtree(roots)

        total_rss = 0
        total_threads = 0
        total_cpu_time = 0.0
        vol_ctx = 0
        invol_ctx = 0
        alive_pids: set[int] = set()

        for p in procs:
            try:
                with p.oneshot():
                    alive_pids.add(p.pid)
                    total_rss += p.memory_info().rss
                    total_threads += p.num_threads()
                    ct = p.cpu_times()
                    total_cpu_time += ct.user + ct.system
                v_c, inv_c = self._read_proc_ctx_switches(p.pid)
                vol_ctx += v_c
                invol_ctx += inv_c
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        # Compute CPU % from aggregate cpu_times delta across tracked processes
        prev_time = self._cpu_samples.get(-1)
        cpu_pct = 0.0
        vol_s = 0.0
        invol_s = 0.0
        if self._prev_ts is not None and now > self._prev_ts and prev_time is not None and len(alive_pids) > 0:
            dt = now - self._prev_ts
            if total_cpu_time >= prev_time:
                cpu_pct = ((total_cpu_time - prev_time) / dt) * 100.0
            if self._prev_ctx is not None:
                if vol_ctx >= self._prev_ctx[0]:
                    vol_s = (vol_ctx - self._prev_ctx[0]) / dt
                if invol_ctx >= self._prev_ctx[1]:
                    invol_s = (invol_ctx - self._prev_ctx[1]) / dt

        self._cpu_samples[-1] = total_cpu_time
        self._prev_ctx = (vol_ctx, invol_ctx)
        self._prev_ts = now

        return {
            "spark_proc_count": len(alive_pids),
            "spark_proc_cpu_pct": round(cpu_pct, 2),
            "spark_proc_rss_mb": round(total_rss / (1024 * 1024), 2),
            "spark_proc_threads": total_threads,
            "spark_ctx_voluntary_s": round(vol_s, 2),
            "spark_ctx_involuntary_s": round(invol_s, 2),
        }


def read_proc_stat_totals() -> tuple[int, int]:
    """Return (procs_running, procs_blocked) from /proc/stat."""
    running = 0
    blocked = 0
    with open("/proc/stat", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("procs_running "):
                running = int(line.split()[1])
            elif line.startswith("procs_blocked "):
                blocked = int(line.split()[1])
    return running, blocked


def upload_to_hdfs(local_path: Path, hdfs_dest: str) -> None:
    parent = hdfs_dest.rsplit("/", 1)[0]
    subprocess.run(["hdfs", "dfs", "-mkdir", "-p", parent], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Run from local_path.parent with basename so HDFS FsShell never trips on spaces in parent dirs
    subprocess.run(["hdfs", "dfs", "-put", "-f", local_path.name, hdfs_dest], cwd=str(local_path.parent), check=True)


def run_collector(
    node_id: str,
    run_tag: str,
    interval_s: float,
    duration_s: float | None,
    output_dir: Path,
    cluster_env: Path | None,
    upload_hdfs: bool,
    upload_every_s: float,
) -> Path:
    cfg = load_cluster_config(cluster_env)
    if node_id not in cfg.nodes:
        raise ValueError(f"Unknown node_id '{node_id}'. Available: {list(cfg.nodes.keys())}")
    node_cfg = cfg.nodes[node_id]

    now_dt = datetime.now(timezone.utc)
    dt_str = now_dt.strftime("%Y-%m-%d")
    hour_str = now_dt.strftime("%H")

    rel_part = f"dt={dt_str}/hour={hour_str}/node={node_id}"
    local_dir = output_dir / rel_part
    local_dir.mkdir(parents=True, exist_ok=True)
    local_file = local_dir / f"{run_tag}.jsonl"
    hdfs_file = f"{cfg.hdfs_default_fs}{cfg.telemetry_raw_dir}/{rel_part}/{run_tag}.jsonl"

    # Prime delta counters
    psutil.cpu_times_percent(percpu=True)
    prev_disk = psutil.disk_io_counters()
    prev_net = psutil.net_io_counters()
    prev_ts = time.monotonic()

    poller = SparkRestPoller(cfg, node_cfg)
    proc_tracker = NodeProcessTracker(node_cfg)
    proc_tracker.sample(prev_ts)

    stop_flag = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    start_mono = time.monotonic()
    last_upload_mono = start_mono
    next_tick = start_mono + interval_s

    with local_file.open("a", encoding="utf-8") as fh:
        while not stop_flag:
            now_mono = time.monotonic()
            if duration_s is not None and (now_mono - start_mono) >= duration_s:
                break
            sleep_for = next_tick - now_mono
            if sleep_for > 0:
                time.sleep(min(sleep_for, 0.25))
                continue

            now_mono = time.monotonic()
            next_tick = now_mono + interval_s
            dt_loop = max(1e-3, now_mono - prev_ts)

            utc_now = datetime.now(timezone.utc)
            ts_ms = int(utc_now.timestamp() * 1000)

            per_cpu = psutil.cpu_times_percent(percpu=True)
            node_cpus = [per_cpu[i] for i in node_cfg.cpus if i < len(per_cpu)]
            if node_cpus:
                user_pct = sum(c.user for c in node_cpus) / len(node_cpus)
                sys_pct = sum(c.system for c in node_cpus) / len(node_cpus)
                iowait_pct = sum(getattr(c, "iowait", 0.0) for c in node_cpus) / len(node_cpus)
                steal_pct = sum(getattr(c, "steal", 0.0) for c in node_cpus) / len(node_cpus)
                idle_pct = sum(c.idle for c in node_cpus) / len(node_cpus)
                busy_list = [max(0.0, 100.0 - c.idle - getattr(c, "iowait", 0.0)) for c in node_cpus]
                busy_pct = sum(busy_list) / len(busy_list)
                max_core_busy = max(busy_list)
            else:
                user_pct = sys_pct = iowait_pct = steal_pct = idle_pct = busy_pct = max_core_busy = 0.0

            host_busy = sum(max(0.0, 100.0 - c.idle - getattr(c, "iowait", 0.0)) for c in per_cpu) / max(1, len(per_cpu))
            load_1m, _, _ = psutil.getloadavg()
            procs_running, procs_blocked = read_proc_stat_totals()

            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()

            cur_disk = psutil.disk_io_counters()
            disk_r_mbs = max(0, cur_disk.read_bytes - prev_disk.read_bytes) / (1024 * 1024 * dt_loop)
            disk_w_mbs = max(0, cur_disk.write_bytes - prev_disk.write_bytes) / (1024 * 1024 * dt_loop)
            disk_iops = max(0, (cur_disk.read_count + cur_disk.write_count) - (prev_disk.read_count + prev_disk.write_count)) / dt_loop
            disk_busy_ms_s = max(0, getattr(cur_disk, "busy_time", 0) - getattr(prev_disk, "busy_time", 0)) / dt_loop
            prev_disk = cur_disk

            cur_net = psutil.net_io_counters()
            net_rx_mbs = max(0, cur_net.bytes_recv - prev_net.bytes_recv) / (1024 * 1024 * dt_loop)
            net_tx_mbs = max(0, cur_net.bytes_sent - prev_net.bytes_sent) / (1024 * 1024 * dt_loop)
            net_drop_s = max(0, (cur_net.dropin + cur_net.dropout) - (prev_net.dropin + prev_net.dropout)) / dt_loop
            prev_net = cur_net
            prev_ts = now_mono

            record: dict[str, Any] = {
                "ts_ms": ts_ms,
                "ts_iso": utc_now.isoformat(),
                "dt": utc_now.strftime("%Y-%m-%d"),
                "hour": utc_now.strftime("%H"),
                "node_id": node_id,
                "host": node_cfg.host,
                "run_tag": run_tag,
                "cpu_user_pct": round(user_pct, 2),
                "cpu_system_pct": round(sys_pct, 2),
                "cpu_iowait_pct": round(iowait_pct, 2),
                "cpu_steal_pct": round(steal_pct, 2),
                "cpu_idle_pct": round(idle_pct, 2),
                "cpu_busy_pct": round(busy_pct, 2),
                "cpu_max_core_busy_pct": round(max_core_busy, 2),
                "host_cpu_busy_pct": round(host_busy, 2),
                "load_1m": round(load_1m, 3),
                "procs_running": procs_running,
                "procs_blocked": procs_blocked,
                "mem_used_pct": round(vm.percent, 2),
                "mem_avail_mb": round(vm.available / (1024 * 1024), 1),
                "swap_used_mb": round(sm.used / (1024 * 1024), 1),
                "disk_read_mb_s": round(disk_r_mbs, 3),
                "disk_write_mb_s": round(disk_w_mbs, 3),
                "disk_iops_s": round(disk_iops, 2),
                "disk_busy_ms_s": round(disk_busy_ms_s, 2),
                "net_rx_mb_s": round(net_rx_mbs, 3),
                "net_tx_mb_s": round(net_tx_mbs, 3),
                "net_drop_s": round(net_drop_s, 3),
            }
            record.update(proc_tracker.sample(now_mono))
            record.update(poller.poll(now_mono))

            fh.write(json.dumps(record) + "\n")
            fh.flush()

            if upload_hdfs and upload_every_s > 0 and (now_mono - last_upload_mono) >= upload_every_s:
                try:
                    upload_to_hdfs(local_file, hdfs_file)
                except Exception as exc:  # keep sampling even if HDFS upload blips
                    print(f"[collector:{node_id}] HDFS periodic upload failed: {exc}", file=sys.stderr)
                last_upload_mono = now_mono

    if upload_hdfs:
        upload_to_hdfs(local_file, hdfs_file)
    return local_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-node telemetry collector.")
    parser.add_argument("--node-id", required=True, help="Node ID from cluster.env (e.g. n1, n2)")
    parser.add_argument("--run-tag", default="manual", help="Run tag used in output JSONL filename")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds")
    parser.add_argument("--duration", type=float, default=None, help="Optional duration in seconds")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "telemetry" / "raw"),
    )
    parser.add_argument(
        "--cluster-env",
        default=str(Path(__file__).resolve().parent.parent / "cluster" / "cluster.env"),
    )
    parser.add_argument("--upload-hdfs", action="store_true", help="Upload JSONL to HDFS raw telemetry dir")
    parser.add_argument("--upload-every", type=float, default=0.0, help="Optional periodic HDFS sync interval (0 = upload on exit)")
    args = parser.parse_args()

    out = run_collector(
        node_id=args.node_id,
        run_tag=args.run_tag,
        interval_s=args.interval,
        duration_s=args.duration,
        output_dir=Path(args.output_dir),
        cluster_env=Path(args.cluster_env),
        upload_hdfs=args.upload_hdfs,
        upload_every_s=args.upload_every,
    )
    print(f"Telemetry saved: {out}")


if __name__ == "__main__":
    main()
