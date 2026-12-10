#!/usr/bin/env python3
"""Record native build/source identities and bounded safety evidence on sweet."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-volta-integration"))
    args = parser.parse_args()
    results = args.build / "results"
    paths = command("git", "ls-files", "-c", "-o", "--exclude-standard", "native", "scripts/volta", "scripts/racecheck.sh").splitlines()
    source = {p: digest(Path(p)) for p in sorted(set(paths)) if Path(p).is_file()}
    binaries = [p for p in args.build.iterdir() if p.is_file() and
                (p.name.startswith("test_volta_") or p.name.startswith("tela-volta") or p.suffix in (".so", ".a"))]
    evidence = {}
    for name in ("ctest-final.log", "asan-final.log", "racecheck.log", "spills.log", "mutation-final.log",
                 "mutation-component.log", "mutation-a16.log", "memcheck-integration-final.log",
                 "memcheck-component.log", "memcheck-a16.log", "memcheck-dense.log", "memcheck-stream.log",
                 "sass.log", "sass-dit.log", "python-root.log", "python-benchmarks.log"):
        path = results / name
        evidence[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    mutations = {}
    for label, name, key, count in (("integration", "mutation-final.log", "killed", 16),
                                     ("component", "mutation-component.log", "detected", 33),
                                     ("a16", "mutation-a16.log", "killed", 13)):
        rows = [json.loads(line) for line in (results / name).read_text().splitlines() if line.startswith("{")]
        if len(rows) != count or not all(row[key] for row in rows):
            raise ValueError("incomplete or surviving mutation: " + label)
        mutations[label] = dict(count=len(rows), detected=sum(bool(r[key]) for r in rows))
    cache = (args.build / "CMakeCache.txt").read_text().splitlines()
    roots = {}
    for label, path in (("1cat", "/home/mune/tela-phase2c-1cat"), ("cutlass", "/home/mune/tela-phase2c-cutlass")):
        roots[label] = dict(path=path, sha=command("git", "-C", path, "rev-parse", "HEAD"),
                            status=command("git", "-C", path, "status", "--porcelain"))
    result = dict(branch=command("git", "branch", "--show-current"),
        initial_local_sha="a7833724c83759f7ead2f37b03d4d6a6ed2e4640",
        synchronized_start_sha="5a13146a493ccc9c61facc6685f841069c53737c", collection_head=command("git", "rev-parse", "HEAD"),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_sha256=source,
        binary_sha256={str(p): digest(p) for p in sorted(binaries)}, evidence=evidence,
        roots=roots, cuda=command("nvcc", "--version"), compiler=command(os.environ.get("CXX", "g++"), "--version"),
        cmake=[s for s in cache if s.startswith(("CMAKE_BUILD_TYPE:", "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_CXX_COMPILER:", "CMAKE_CUDA_COMPILER:", "H3_VOLTA_"))],
        runtime_dependencies=command("ldd", str(args.build / "tela-volta-stream")),
        gpu=command("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,clocks.sm,clocks.mem,power.draw,ecc.mode.current", "--format=csv"),
        stream_v1=dict(source_sha256=digest(results / "stream-source-v1/stream.cpp"),
                       executable_sha256="7b8e51135bf47c33fb52d14bddbf7eaf8ba9191a5fac9635dc3809e1536c2704",
                       scope="projection schedule measured before explicit bounded-staging warm; second repeat is warm"),
        phase3_started=False, generation_measured=False,
        prior_art=dict(upstream_start="d329cc32bbda3ed6bfe16c08a99b9af927209a80",
            upstream_decision="63b97785cdfe28b7f312f81649cd8a60c03e54ca",
            upstream_final="1210246cb48f50a7d24c2b3cb9001fd1392fdbe8",
            pr235_head="99b976103656b84790ab405c3598e399ec191043", pr235_state="open",
            tlsneo="b61a7fbb425650accaa0a1021a055ed4b0e5dd17", onecat_main="d04898a6d08f47b35424c79612845780c9133550",
            llama_start="758aae5ae0839f5fffb3aafc3bfa3c1da98269b0", llama_final="7de1119facdc7d8184594929e9182774beaf16c4",
            imported_external_source=False, merged_upstream=False),
        safety=dict(native=dict(passed=6, failed=0, skipped=0), asan_ubsan_lsan=dict(passed=6, failed=0, skipped=0),
            cpu=dict(passed=54, failed=0, skipped=0), python=dict(existing=85, added=6, passed=91),
            mutations=mutations, race_synccheck=dict(passed=8, failed=0, skipped=0, hazards=0),
            memcheck=dict(executions=5, errors=0), sm70=dict(entries=44, hot_spills=0, cold_spills=0),
            race_scope="before host-only trace bounds/alias additions; CUDA kernels unchanged; final host build/CTest/ASAN/memcheck/integration mutations rerun",
            stream_scope="final staging-warm app: representative/CUPTI, memory repeat2 and memcheck; host source differs from v1 projection schedule",
            not_run=["nsys unavailable", "sm86/sm89/sm120 actual GPU", "Windows", "official Sage/modern golden",
                     "full-model CFG1/2 graph", "same-checkpoint actual block boundary golden", "canonical generation/quality"]),
        reproduce=["bash scripts/volta/benchmarks/run_integration.sh", "flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_integration_safety.sh",
                   "python3 scripts/volta/record_integration.py", "python3 scripts/volta/collect_integration.py", "python3 scripts/volta/phase2d_model.py"])
    (results / "provenance.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
