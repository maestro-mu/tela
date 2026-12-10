#!/usr/bin/env python3
"""Fresh-process actual-weight Ring schedules with bounded projection compute."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, output):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("build-volta-integration"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plans", type=int, nargs="*")
    parser.add_argument("--rows", type=int, default=30801)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--representative", action="store_true")
    args = parser.parse_args()
    source = Path("build-volta-numeric/activation/gemm-step0-block0-qkv.pt")
    baseline = json.loads(Path("docs/volta/benchmarks/phase-2c.2-a16.json").read_text())
    expected = next(row["source_sha256"] for row in baseline["results"] if row["source_file"] == source.name)
    if digest(source) != expected or digest(args.model) != "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779":
        raise ValueError("fixed public model/capture hash mismatch")
    import torch
    payload = torch.load(source, map_location="cpu", weights_only=True)["full_x"][:args.rows].contiguous()
    binary = args.build / f"input-{args.rows}-f32.bin"
    payload.numpy().tofile(binary)
    del payload
    plans = [(50, 2, 0, 1, 0), (47, 1, 0, 1, 0), (47, 2, 0, 1, 0), (47, 2, 1, 1, 0),
             (40, 2, 1, 1, 0), (40, 2, 0, 1, 0), (0, 2, 1, 1, 0), (50, 2, 0, .5, 0),
             (50, 2, 0, 2, 0), (50, 2, 0, 1, 24), (40, 2, 1, 1, 24), (0, 1, 1, 1, 12), (39, 2, 1, 1, 24),
             (47, 2, 2, 1, 0), (47, 1, 2, 1, 0), (47, 1, 1, 1, 0)]
    chosen = args.plans if args.plans is not None else range(len(plans))
    report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        start_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        model_sha256=digest(args.model), capture_sha256=expected, activation_binary_sha256=digest(binary),
        executable_sha256=digest(args.build / "tela-volta-stream"), results=[],
        scope=("real all50 compressed blocks; actual representative block0 repeated with reset input plus consumed FC1 M1 from each scheduled block; never full DiT timing" if args.representative else
               "real all50 compressed blocks with dependency-ordered FC1 L30801 repeated4 compute; attention omitted; projection proxy, never full DiT timing"),
        phase3_started=False)
    save(args.output, report)
    for index in chosen:
        resident, slots, pinned, margin, cap = plans[index]
        command = [str(args.build / "tela-volta-stream"), str(args.model), str(binary), str(args.rows),
                   str(resident), str(slots), str(pinned), str(margin), str(args.repeat), "0" if args.representative else "4", str(cap)]
        usage = args.output.with_name(f"{args.output.stem}-plan{index}.usage.json")
        timing = '{"max_rss_kib":%M,"minor_faults":%R,"major_faults":%F,"filesystem_inputs":%I,"filesystem_outputs":%O,"wall_s":%e}'
        gpu_fields = "name,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,ecc.mode.current"
        gpu_before = subprocess.check_output(["nvidia-smi", f"--query-gpu={gpu_fields}", "--format=csv"], text=True)
        result = subprocess.run(["/usr/bin/time", "-f", timing, "-o", str(usage), *command], text=True, capture_output=True)
        if result.returncode:
            report["failure"] = dict(plan=index, command=command, returncode=result.returncode, stderr=result.stderr)
            save(args.output, report)
            raise RuntimeError(f"stream plan {index} failed: {result.stderr}")
        row = json.loads(result.stdout)
        row.update(plan=index, command=command, cap_gib=cap, stderr=result.stderr,
                   host=json.loads(usage.read_text()), gpu_before=gpu_before,
                   gpu_after=subprocess.check_output(["nvidia-smi", f"--query-gpu={gpu_fields}", "--format=csv"], text=True))
        if row["legal"] and any(trial["status"] for trial in row["trials"]):
            raise RuntimeError("real compressed projection status failure")
        if row["legal"]:
            baseline = next((r for r in report["results"] if r["legal"] and r["resident"] == 50), None)
            if baseline is not None:
                row["sampled_weight_identity_to_resident"] = row["verification_bits"] == baseline["verification_bits"]
                if not row["sampled_weight_identity_to_resident"]:
                    report["results"].append(row); save(args.output, report)
                    raise RuntimeError("streamed consumed-weight output differs from resident baseline")
        report["results"].append(row)
        save(args.output, report)
        print(index, resident, slots, pinned, row["legal"], flush=True)
    report["completed"] = True
    save(args.output, report)


if __name__ == "__main__":
    main()
