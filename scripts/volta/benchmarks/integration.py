#!/usr/bin/env python3
"""Bounded production H3 FP32 block calls; never a full DiT trajectory."""

import argparse
import ctypes as C
import gc
import hashlib
import json
import statistics
from pathlib import Path
import time

import torch
from safetensors import safe_open

from common import environment, measure, save
from compare_gemm import metrics, rotate, rotation, STEMS
from phase2c2_a16 import digest, finite_scan

MODEL_SHA256 = "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"
P = C.c_void_p


def pointers(tensors):
    return (P * len(tensors))(*(t.data_ptr() if t is not None else 0 for t in tensors))


class Block:
    def __init__(self, model, index, x, table, mods, rope, chunk=4096, policy=0, library="build-volta-integration/libintegration.so"):
        self.lib = C.CDLL(library)
        self.lib.integration_error.restype = C.c_char_p
        self.lib.integration_create.restype = P
        self.lib.integration_create.argtypes = [C.c_int] * 5 + [C.c_size_t] + [P] * 8 + [C.c_int] * 2 + [P]
        self.lib.integration_run.argtypes = [P, C.c_int, C.c_int, P, P, P]
        self.lib.integration_finish.argtypes = [P, P]
        self.lib.integration_destroy.argtypes = [P]
        self.lib.integration_bytes.argtypes = [P]
        self.lib.integration_bytes.restype = C.c_size_t
        self.h, self.table, self.mods, self.rope = x.clone(), table, mods, rope
        self.codes, self.scales, self.biases = [], [], []
        self.norms = []
        for stem in STEMS.values():
            key = f"blocks.{index}.{stem}"
            self.codes.append(model.get_tensor(key + ".weight").cuda())
            self.scales.append(model.get_tensor(key + ".weight_scale").flatten().float().cuda())
            self.biases.append(model.get_tensor(key + ".bias").bfloat16().cuda() if key + ".bias" in model.keys() else None)
        for stem in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            self.norms.append(model.get_tensor(f"blocks.{index}.{stem}.weight").bfloat16().cuda())
        self.handle = self.lib.integration_create(len(x), x.shape[1], 56, 14336, chunk, 32 << 20,
            pointers(self.codes), pointers(self.scales), pointers(self.biases), pointers(self.norms),
            self.h.data_ptr(), table.data_ptr(), mods.data_ptr(), rope.data_ptr(), len(table), policy,
            torch.cuda.current_stream().cuda_stream)
        if not self.handle:
            raise RuntimeError(self.lib.integration_error().decode())

    def run(self, graph=False, reset=True, events=None, values=None):
        handles = (P * 5)(*(e.cuda_event for e in events)) if events else None
        sizes = (C.c_size_t * 5)(*(v.numel() * v.element_size() for v in values)) if values else None
        if self.lib.integration_run(self.handle, reset, graph, handles, pointers(values) if values else None, sizes):
            raise RuntimeError(self.lib.integration_error().decode())

    def finish(self):
        status = (C.c_uint * 4)()
        code = self.lib.integration_finish(self.handle, status)
        if code == 1:
            raise RuntimeError(self.lib.integration_error().decode())
        return dict(linear=status[0], attention=status[1], epilogue=status[2], warnings=status[3], ok=code == 0)

    def close(self):
        if self.handle:
            self.lib.integration_destroy(self.handle)
            self.handle = None


def norm(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w.double()


def project(x, block, index, r):
    y = rotate(x, r) @ block.codes[index].double().T
    y *= block.scales[index].double()
    if block.biases[index] is not None:
        y += block.biases[index].double()
    return y


def reference(block, h, r):
    """Independent FP64 full-K/full-key reference, restricted to small row counts."""
    table = block.table.double()[block.mods.long()]
    stages = {}
    def ada(x, index, base):
        return norm(x, block.norms[index]) * (1 + table[:, base + 1]) + table[:, base]
    x = ada(h.double(), 0, 0)
    stages["norm1"] = x
    qkv = project(x, block, 0, r).reshape(len(h), 3, 56, 128)
    stages["qkv"] = qkv
    q, k, v = qkv.unbind(1)
    def transform(x, w):
        x = norm(x, w)
        matrices = block.rope.double().reshape(len(h), 48, 2, 2)
        a, b = x[..., :48], x[..., 48:96]
        y = x.clone()
        y[..., :48] = matrices[:, None, :, 0, 0] * a + matrices[:, None, :, 0, 1] * b
        y[..., 48:96] = matrices[:, None, :, 1, 0] * a + matrices[:, None, :, 1, 1] * b
        return y
    q, k = transform(q, block.norms[2]), transform(k, block.norms[3])
    scores = torch.einsum("qhd,khd->hqk", q, k) / (128 ** .5)
    attended = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).flatten(1)
    stages["attention"] = attended
    projected = project(attended, block, 1, r)
    stages["out_projection"] = projected
    hidden = h.double() + table[:, 2] * projected
    stages["out_residual"] = hidden
    x = ada(hidden, 1, 3)
    dual = project(x, block, 2, r)
    gate, up = dual.chunk(2, -1)
    activated = torch.nn.functional.silu(gate) * up
    hidden = hidden + table[:, 5] * project(activated, block, 3, r)
    stages["final"] = hidden
    return hidden, stages


def long_reference(block, x, values, eager, segments):
    rows = sorted(set(torch.linspace(0, len(x) - 1, 17).long().tolist()) |
                  {i for begin, end, _ in segments for i in (begin, (begin + end - 1) // 2, end - 1)})
    r = rotation()
    selected = torch.tensor(rows, device="cuda")
    table = block.table.double()[block.mods[selected].long()]
    expected_norm = norm(x[selected].double(), block.norms[0]) * (1 + table[:, 1]) + table[:, 0]
    def gemm_error(actual, source, index):
        expected = project(source, block, index, r)
        error = metrics(actual, expected)
        absolute = rotate(source.double(), r).abs() @ block.codes[index].double().abs().T
        absolute *= block.scales[index].double().abs()
        delta = (actual.double() - expected).abs()
        row_relative = delta.norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-300)
        error.update(max_row_relative_l2=float(row_relative.max()),
            per_cell_original_bound_pass=bool((delta <= absolute * .002 + expected.abs() * 1e-6 + 1e-40).all()))
        error["passed"] = error["finite"] and error["relative_l2"] < .002 and error["max_row_relative_l2"] < .004 and error["per_cell_original_bound_pass"]
        return error
    result = dict(sampled_rows=rows, full_k=True, full_keys=True, all_heads=56, lse_consumer=False,
        norm1=metrics(values[0][selected], expected_norm),
        qkv=gemm_error(values[1][selected], expected_norm, 0), heads=[])
    result["norm1"]["passed"] = bool(((values[0][selected].double() - expected_norm).abs() <= 5e-6 * (1 + expected_norm.abs())).all())
    qkv = values[1].reshape(len(x), 3, 56, 128)
    rope = block.rope.double().reshape(len(x), 48, 2, 2)
    def transform(raw, weight, matrices):
        out = norm(raw.double(), weight)
        a, b = out[:, :48].clone(), out[:, 48:96].clone()
        out[:, :48] = matrices[:, :, 0, 0] * a + matrices[:, :, 0, 1] * b
        out[:, 48:96] = matrices[:, :, 1, 0] * a + matrices[:, :, 1, 1] * b
        return out
    attended = torch.empty(len(rows), 56, 128, device="cuda", dtype=torch.float64)
    native = values[2].reshape(len(x), 56, 128)
    scale = float(torch.tensor(1 / (128 ** .5), dtype=torch.float32))
    for head in range(56):
        q = transform(qkv[selected, 0, head], block.norms[2], rope[selected])
        k = transform(qkv[:, 1, head], block.norms[3], rope)
        scores = q @ k.T * scale
        attended[:, head] = scores.softmax(-1) @ qkv[:, 2, head].double()
        error = metrics(native[selected, head], attended[:, head])
        error["row_relative_l2_max"] = float(((native[selected, head].double() - attended[:, head]).norm(dim=-1) /
                                              attended[:, head].norm(dim=-1).clamp_min(1e-300)).max())
        result["heads"].append(error)
    attended = attended.flatten(1)
    result["attention"] = metrics(values[2][selected], attended)
    native_projected = project(values[2][selected].double(), block, 1, r)
    result["out_projection_local"] = gemm_error(values[4][selected], values[2][selected].double(), 1)
    cascade_projection = project(attended, block, 1, r)
    result["attention_to_out_projection"] = metrics(values[4][selected], cascade_projection)
    result["attention_to_residual"] = metrics(values[3][selected], x[selected].double() + table[:, 2] * cascade_projection)
    result["gate_residual_local"] = metrics(values[3][selected], x[selected].double() + table[:, 2] * values[4][selected].double())
    gate_expected = x[selected].double() + table[:, 2] * values[4][selected].double()
    gate_bound = 4 * torch.finfo(torch.float32).eps * (x[selected].double().abs() + (table[:, 2] * values[4][selected].double()).abs())
    result["gate_residual_local"]["passed"] = bool(((values[3][selected].double() - gate_expected).abs() <= gate_bound).all())
    hidden = values[3][selected].double()
    normalized = norm(hidden, block.norms[1]) * (1 + table[:, 4]) + table[:, 3]
    gate, up = project(normalized, block, 2, r).chunk(2, -1)
    expected = hidden + table[:, 5] * project(torch.nn.functional.silu(gate) * up, block, 3, r)
    result["mlp_gate_residual_local"] = metrics(eager[selected], expected)
    local_rows = (eager[selected].double() - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-300)
    result["mlp_gate_residual_local"].update(max_row_relative_l2=float(local_rows.max()),
        passed=result["mlp_gate_residual_local"]["relative_l2"] < .004 and bool((local_rows < .004).all()))
    result["scope"] = "full-K QKV; all56 heads selected query rows x every key; local out/MLP use native stage inputs; cascade out/residual isolate Attention error; metadata remains synthetic"
    if not all(v["finite"] for v in result.values() if isinstance(v, dict) and "finite" in v) or not all(h["finite"] for h in result["heads"]):
        raise RuntimeError("nonfinite long-shape FP64 reference/production output")
    result["local_gates_passed"] = all(result[name]["passed"] for name in ("norm1", "qkv", "out_projection_local", "gate_residual_local", "mlp_gate_residual_local"))
    if not result["local_gates_passed"]:
        raise RuntimeError(f"new long-shape local numerical gate failed: {result}")
    return result


def make_rope(rows):
    angle = torch.arange(rows, device="cuda")[:, None] * torch.pow(10000., -torch.arange(48, device="cuda")[None, :] / 48)
    return torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), -1).bfloat16().contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--captures", type=Path, default=Path("build-volta-numeric/activation"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[17, 30801])
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 24, 49])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--synthetic-repeat", action="store_true")
    args = parser.parse_args()
    if digest(args.model) != MODEL_SHA256:
        raise ValueError("fixed public original Ref2VA checkpoint required")
    results = dict(environment=environment(), model_sha256=MODEL_SHA256, results=[],
        scope="real Ref2VA weights; Eros captured linear input reinterpreted as residual; zero-curve real AdaLN bias; synthetic RoPE positions; independent block math, not same-checkpoint golden or generation",
        phase3_started=False, original_raw_lse_failures="approved deferral; preserved")
    save(args.output, results)
    with safe_open(args.model, framework="pt", device="cpu") as model:
        for index in args.blocks:
            path = args.captures / f"gemm-step0-block{index}-qkv.pt"
            capture_hash = digest(path)
            baseline = json.loads(Path("docs/volta/benchmarks/phase-2c.2-a16.json").read_text())
            expected_hash = next(r["source_sha256"] for r in baseline["results"] if r["source_file"] == path.name)
            if capture_hash != expected_hash:
                raise ValueError("fixed captured activation hash mismatch")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            for rows in args.rows:
                if rows <= 0 or (rows > len(payload["full_x"]) and not args.synthetic_repeat):
                    raise ValueError("requested real capture length unavailable; explicitly label repeated synthetic input")
                torch.cuda.empty_cache()
                source_rows = len(payload["full_x"])
                if args.synthetic_repeat:
                    base = payload["full_x"].cuda()
                    indices = torch.arange(rows, device="cuda") % source_rows
                    x = base[indices].contiguous()
                    del base
                else:
                    x = payload["full_x"][:rows].cuda().contiguous()
                table = model.get_tensor(f"blocks.{index}.adaln_proj.linear.bias").float().cuda().reshape(3, 6, 5376)
                mods = torch.zeros(source_rows if args.synthetic_repeat else rows, device="cuda", dtype=torch.int32)
                for begin, end, name in payload["segments"]:
                    mods[begin:min(end, len(mods))] = dict(text=1, audio=2, video=0)[name]
                if args.synthetic_repeat:
                    mods = mods[indices].contiguous()
                    del indices
                rope = make_rope(rows)
                free_before = torch.cuda.mem_get_info()
                block = Block(model, index, x, table, mods, rope)
                eager = None
                try:
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
                    for event in events:
                        event.record()
                    values = None if args.timing_only else [torch.empty(rows, width, device="cuda") for width in (5376, 21504, 7168, 5376, 5376)]
                    block.h.copy_(x); events[0].record(); block.run(events=events[1:], values=values); torch.cuda.synchronize()
                    status = block.finish()
                    eager = block.h.clone()
                    if not status["ok"] or not finite_scan(eager)["finite"]:
                        raise RuntimeError(f"integrated block failure: {status}")
                    row = dict(block=index, rows=rows, input_boundary=results["scope"], status=status,
                        capture_sha256=capture_hash,
                        finite_all=True, arena_bytes=block.lib.integration_bytes(block.handle), trace_bytes=sum(v.numel() * v.element_size() for v in values) if values else 0,
                        synthetic_repeated_input=args.synthetic_repeat, timing_only=args.timing_only,
                        free_before=list(free_before), free_live=list(torch.cuda.mem_get_info()),
                        stage_ms={name: a.elapsed_time(b) for name, a, b in zip(
                            ("norm1", "qkv", "attention", "out_gate", "mlp_gate"), events, events[1:])})
                    if rows <= 129 and not args.timing_only:
                        r = rotation()
                        expected, reference_stages = reference(block, x, r)
                        row["fp64_stages"] = {name: metrics(actual.reshape_as(reference_stages[name]), reference_stages[name])
                            for name, actual in zip(("norm1", "qkv", "attention", "out_residual", "out_projection"), values)}
                        row["fp64_final"] = metrics(eager, expected)
                        row["fp64_final"]["passed"] = row["fp64_final"]["relative_l2"] < .004
                        if not row["fp64_final"]["passed"] or any(not value["finite"] or value["relative_l2"] >= .004 for value in row["fp64_stages"].values()):
                            results["results"].append(row)
                            save(args.output, results)
                            raise RuntimeError("integrated FP64 final numerical gate failed")
                        del expected, r, reference_stages
                    elif not args.timing_only:
                        row["long_fp64"] = long_reference(block, x, values, eager, payload["segments"])
                    del values
                    gc.collect(); torch.cuda.empty_cache()
                    row["free_without_trace"] = list(torch.cuda.mem_get_info())
                    def run(graph):
                        block.h.copy_(x)
                        block.run(graph=graph)
                    row["eager"] = measure(lambda: run(False), 1, args.repeats)
                    phases = []
                    for _ in range(args.repeats):
                        block.h.copy_(x); events[0].record(); block.run(events=events[1:]); events[-1].synchronize()
                        phases.append({name: a.elapsed_time(b) for name, a, b in zip(
                            ("norm1", "qkv", "attention", "out_gate", "mlp_gate"), events, events[1:])})
                    row["stage_samples_ms"] = phases
                    row["stage_ms"] = {name: statistics.median(p[name] for p in phases) for name in phases[0]}
                    begin = time.perf_counter()
                    run(True); torch.cuda.synchronize()
                    row["capture_wall_ms"] = (time.perf_counter() - begin) * 1000
                    row["graph_bit_exact"] = bool(torch.equal(block.h.view(torch.int32), eager.view(torch.int32)))
                    row["graph"] = measure(lambda: run(True), 1, args.repeats)
                    row["replay_status"] = block.finish()
                    run(False); block.run(reset=False)
                    row["two_block_sequence"] = block.finish()
                    row["two_block_finite"] = finite_scan(block.h)
                    if not row["graph_bit_exact"] or not row["replay_status"]["ok"] or not row["two_block_sequence"]["ok"]:
                        raise RuntimeError(f"graph/sequence failure: {row}")
                    results["results"].append(row)
                    save(args.output, results)
                finally:
                    torch.cuda.synchronize(); block.close()
                    del block, x, table, mods, rope, eager
                    gc.collect(); torch.cuda.empty_cache()
            del payload
    results["completed"] = True
    save(args.output, results)


if __name__ == "__main__":
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main()
