"""Load cluster topology and node definitions from cluster/cluster.env."""

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class NodeConfig:
    node_id: str
    host: str
    cpus: list[int]
    worker_port: int
    worker_webui_port: int
    worker_instance: str


@dataclass(frozen=True)
class ClusterConfig:
    mode: str
    hdfs_default_fs: str
    spark_master_host: str
    spark_master_port: int
    spark_master_webui_port: int
    telemetry_raw_dir: str
    telemetry_parquet_dir: str
    telemetry_interval_s: float
    nodes: dict[str, NodeConfig]
    local_role: str = "main"
    node2_ssh_user: str = ""
    node2_repo_dir: str = ""


def _parse_cpu_list(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _expand_vars(val: str, env: dict[str, str]) -> str:
    # Simple iterative expansion for $VAR / ${VAR} in cluster.env
    out = val
    for _ in range(5):
        changed = False
        for k, v in env.items():
            for token in (f"${{{k}}}", f"${k}"):
                if token in out:
                    out = out.replace(token, v)
                    changed = True
        if not changed:
            break
    return out


def _parse_env_file(path: Path, raw: dict[str, str]) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        raw[k.strip()] = _expand_vars(v, raw)


def load_cluster_config(cluster_env_path: str | Path | None = None) -> ClusterConfig:
    if cluster_env_path is None:
        cluster_env_path = Path(__file__).resolve().parent.parent / "cluster" / "cluster.env"
    path = Path(cluster_env_path)

    raw: dict[str, str] = {"HOME": os.environ.get("HOME", "")}
    _parse_env_file(path, raw)
    local_env = path.parent / "local.env"
    if local_env.exists():
        _parse_env_file(local_env, raw)

    nodes: dict[str, NodeConfig] = {}
    for idx in ("1", "2"):
        nid = raw.get(f"NODE{idx}_ID")
        if not nid:
            continue
        nodes[nid] = NodeConfig(
            node_id=nid,
            host=raw[f"NODE{idx}_HOST"],
            cpus=_parse_cpu_list(raw[f"NODE{idx}_CPUS"]),
            worker_port=int(raw[f"NODE{idx}_WORKER_PORT"]),
            worker_webui_port=int(raw[f"NODE{idx}_WORKER_WEBUI_PORT"]),
            worker_instance=raw[f"NODE{idx}_WORKER_INSTANCE"],
        )

    return ClusterConfig(
        mode=raw.get("CLUSTER_MODE", "pseudo"),
        hdfs_default_fs=raw["HDFS_DEFAULT_FS"],
        spark_master_host=raw["SPARK_MASTER_HOST"],
        spark_master_port=int(raw["SPARK_MASTER_PORT"]),
        spark_master_webui_port=int(raw["SPARK_MASTER_WEBUI_PORT"]),
        telemetry_raw_dir=raw.get("TELEMETRY_HDFS_RAW_DIR", "/telemetry/raw"),
        telemetry_parquet_dir=raw.get("TELEMETRY_HDFS_PARQUET_DIR", "/telemetry/parquet"),
        telemetry_interval_s=float(raw.get("TELEMETRY_INTERVAL_S", "1.0")),
        nodes=nodes,
        local_role=raw.get("NODE_ROLE", "main"),
        node2_ssh_user=raw.get("NODE2_SSH_USER", ""),
        node2_repo_dir=raw.get("NODE2_REPO_DIR", ""),
    )
