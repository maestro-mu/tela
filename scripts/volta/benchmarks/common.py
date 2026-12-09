"""Measurement helpers for isolated Phase 2A probes (no production imports)."""

import datetime
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import time
import urllib.error
import urllib.request

import torch


def prepare_gpu():
    # Only our dedicated :8289 instance; never the shared :8188 service.
    request = urllib.request.Request("http://127.0.0.1:8289/free",
                                    b'{"unload_models":true,"free_memory":true}',
                                    {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ConnectionRefusedError):
            raise
    for _ in range(40):
        values = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                          "--format=csv,noheader,nounits"], text=True)
        utilization, used_mib = map(int, values.strip().split(","))
        if utilization == 0 and used_mib < 2000:
            return
        time.sleep(.5)
    raise RuntimeError("GPU busy or our instance still resident; measurement not run")


def telemetry():
    fields = "name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,ecc.mode.current"
    return subprocess.check_output([
        "nvidia-smi", f"--query-gpu={fields}", "--format=csv"
    ], text=True).strip()


def stats(values):
    ordered = sorted(values)
    def percentile(p):
        index = (len(ordered) - 1) * p
        lo = int(index)
        return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (index - lo)
    return dict(median=statistics.median(values), min=min(values), max=max(values),
                p10=percentile(.1), p90=percentile(.9), count=len(values))


def measure(fn, warmup=10, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    event_ms, wall_ms = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        begin = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - begin) * 1000)
        event_ms.append(start.elapsed_time(end))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(event_ms=stats(event_ms), wall_ms=stats(wall_ms), warmup=warmup,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                host_rss_max_kib=usage.ru_maxrss, minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt)


def environment():
    root = Path(__file__).parent
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob("*")) if p.suffix in {".py", ".cu", ".sh"}}
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                tela_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                torch=torch.__version__, torch_git=torch.version.git_version,
                torch_cuda=torch.version.cuda, gpu=telemetry(),
                device=str(torch.cuda.get_device_properties(0)), script_sha256=hashes)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def errors(actual, expected):
    actual, expected = actual.double(), expected.double()
    difference = actual - expected
    return dict(finite=bool(torch.isfinite(actual).all()),
                max_abs=difference.abs().max().item(),
                relative_l2=(difference.norm() / expected.norm().clamp_min(1e-30)).item())
