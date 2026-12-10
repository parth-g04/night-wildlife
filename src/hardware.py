"""Shared-GPU admission checks and container resource reporting."""
import csv
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess


def nvidia_query(query, fields):
    try:
        proc = subprocess.run(["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=15)
        return {"exit_code": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"unavailable": str(exc)}


def cgroup_paths():
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    paths = [root, root / "memory", root / "cpu", root / "cpu,cpuacct"]
    if membership.is_file():
        for line in membership.read_text().splitlines():
            _, controllers, member = line.split(":", 2)
            for name in (controllers, *controllers.split(",")):
                base = root / name
                path = base / member.lstrip("/")
                if path.is_relative_to(base) and ".." not in path.parts:
                    paths.extend([path, *(p for p in path.parents if p.is_relative_to(base))])
    return list(dict.fromkeys(paths))


def container_resources():
    memory, usage, quotas = {}, {}, []
    for directory in cgroup_paths():
        for name in ("memory.max", "memory.limit_in_bytes", "memory.current", "memory.usage_in_bytes",
                     "cpu.max", "cpu.cfs_quota_us"):
            path = directory / name
            if not path.is_file():
                continue
            value = path.read_text().strip()
            if name in {"memory.max", "memory.limit_in_bytes"}:
                memory[str(path)] = value
            elif name in {"memory.current", "memory.usage_in_bytes"}:
                usage[str(path)] = value
            elif name == "cpu.max":
                quota, period = value.split()
                if quota != "max":
                    quotas.append(int(quota) / int(period))
            elif int(value) > 0:
                quotas.append(int(value) / int((directory / "cpu.cfs_period_us").read_text()))
    info = Path("/proc/meminfo")
    host = next((int(line.split()[1]) * 1024 for line in info.read_text().splitlines()
                 if line.startswith("MemTotal:")), None) if info.is_file() else None
    limits = [int(value) for value in memory.values() if value.isdigit()]
    if host:
        limits.append(host)
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"effective_cpu_count": min([*quotas, affinity] if affinity else quotas, default=None),
            "cpu_affinity_count": affinity, "effective_ram_bytes": min(limits, default=None),
            "cgroup_memory_limits": memory, "cgroup_memory_use": usage}


def machine(root):
    gpu = nvidia_query("gpu", "index,uuid,name,utilization.gpu,memory.total,memory.used,memory.free")
    jobs = nvidia_query("compute-apps", "gpu_uuid,pid,process_name,used_gpu_memory")
    devices = []
    for row in csv.reader(gpu.get("stdout", "").splitlines(), skipinitialspace=True):
        if len(row) != 7 or not all(value.strip().isdigit() for value in (row[0], *row[3:])):
            continue
        index, uuid, name, utilization, total, used, free = row
        devices.append({"index": int(index), "uuid": uuid, "name": name, "utilization_pct": int(utilization),
                        "total_mib": int(total), "used_mib": int(used), "free_mib": int(free)})
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    except (ImportError, OSError) as exc:
        torch_info = {"unavailable": str(exc)}
    return {"platform": platform.platform(), "python": platform.python_version(),
            "disk_free_bytes": shutil.disk_usage(root).free, **container_resources(), "torch": torch_info,
            "devices": devices, "gpu_query": gpu, "compute_jobs": jobs,
            "sam2_installed": importlib.util.find_spec("sam2") is not None,
            "diffusers_installed": importlib.util.find_spec("diffusers") is not None}


def check_gpu(device, resources, allow_busy=False):
    if not str(device).startswith("cuda"):
        return
    if not resources["torch"].get("cuda_available"):
        raise RuntimeError("Configured CUDA device is unavailable")
    devices = resources["devices"]
    jobs = resources["compute_jobs"]
    # Conservatively assess all queried devices, including those hidden by CUDA index remapping.
    busy_or_unknown = (
        not devices or jobs.get("exit_code") != 0 or bool(jobs.get("stdout", "").strip())
        or any(gpu["utilization_pct"] >= 20 or gpu["used_mib"] >= 4096 for gpu in devices)
    )
    if busy_or_unknown and not allow_busy:
        raise RuntimeError("GPU appears busy or telemetry is incomplete. Inspect resource logs and explicitly pass --allow-busy-gpu.")
