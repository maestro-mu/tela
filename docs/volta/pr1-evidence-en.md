# Native SM70 T2VA — validation attachment

2026-12-11 JST. Fixed upstream: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
Submission: `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`.
The [PR body](pr1-draft-en.md) follows the upstream template; this attachment
records measurement scope and the gates that remain open. No upstream PR,
comment, CLA signature or public media upload has been made.

Final upstream observation: `d8f1785f81b0cfaa34056107552168c5566c66bc`, two
commits after the frozen task-start base. A read-only merge check reports
conflicts in `native/src/models/h3/options.h` and `pipeline.cpp`. Results here
are for the fixed base/candidate above; refreshing to the new preset/upscaler
code, retaining its added API and rejecting unsupported SM70 options needs
fresh validation. No comparison against that newer revision is claimed.
The intervening `b96b9b5` commit has exactly the same tree as the fixed base;
only `d8f1785` contributes a net code change. Existing preset replay/dedup
fixes are already present and must be preserved, not duplicated.

## What is ready for review

The candidate contains 106 changed files, +8,943/-816 lines in four commits,
directly on the fixed upstream. It supports the ordinary CLI and C ABI v5 for
Dense CFG1/LCM T2VA on V100 32 GB. It keeps the default modern build and uses
a separate SM70 source/registry closure. Shared engine, allocator, tokenizer,
option parser and decoder owners are reused. Retired direct-leaf prototypes,
internal benchmark histories and private configuration are excluded.

Ref2VA/I2V/FL2VA, vision/encoding, LoRA, CFG2, W4A16/INT4 and Spark are not
part of this submission. Unsupported requests fail before rendering. The
full pipeline keeps all text weights and 50 DiT blocks resident; the older
47/35-block trajectory experiments do not establish a 24 GiB full-pipeline
claim. The support contract and pinned dependency instructions are in
`docs/SM70.md` on the candidate branch.

## Environment and method

| Item | Measured configuration |
|---|---|
| GPU | Tesla V100-PCIE-32GB, SM70; driver 580.196.07 |
| Host | Linux, 123 GiB RAM, 48 logical CPUs |
| Toolchain | CUDA 12.9.86; GCC 14.3; Release |
| Pipeline | Eros INT8; Qwen3-VL 32B INT8 ConvRot; native video FP16/audio FP32 |
| Workload | Public CC0 toy boat, 640×1152, 141 frames, 24 fps, seed 702026 |
| Schedule | CFG1, LCM, 8 steps, shift 12/3; exact nine knots in the PR command |
| Modes | Dense, Spark off, reuse off, generated audio, no reference/LoRA, graph off |

The prompt is byte-identical to the saved smoke, SHA256
`c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5`.
This is a disclosed T2VA smoke, **not an official canonical scene**. No
canonical reference or LoRA was removed to obtain a passing render.

GPU execution used an exclusive task lock. CPU builds and CPU-only analysis
overlapped some measurements; the host was not isolated from all CPU noise.
The OS page cache was warm, and no cold-disk guarantee is claimed. Inputs were
existing approved local assets; no weights, LoRAs or new dependencies were
downloaded. Raw logs, media and tensor files remain local; bounded identities
and results are in [verification.json](pr1-results/verification.json).

The measured source revision was `f0a96dd0db002b396234f011c3c82c7bb6d3484a`.
Its production, modern CPU test and `scripts/` content equals the final
candidate exactly, independently checked by the auditors. The only native
delta is a one-line SM70 test-fixture output-extent fix, rebuilt and
revalidated separately. The other changes are the README link and manual
dependency acquisition instructions. Full inference binaries are unchanged.
[source-map.json](pr1-results/source-map.json) records every submitted file.

## Fresh full-length native inference

| Measurement | Ordinary installed CLI |
|---|---:|
| Process wall, including load/output/cleanup | 452.096 s |
| CLI render/output interval | 451.539346 s |
| Text encode | 2.907354 s |
| DiT | 414.063507 s |
| Video + audio decode | 32.336807 s |
| Peak process GPU memory, NVML | 27,454 MiB |
| Peak host RSS / PSS | 19,991.98 / 19,974.92 MiB |
| Major / minor faults | 14 / 712,642 |
| Disk read / write | 1,120.03 / 4.72 MiB |
| Peak swap / exit VRAM leak / orphan processes | 0 / 0 / 0 |

The observed process time meets the requested 500–600 s ceiling. Upstream
does not support this V100 workflow, so its Before value is **Unsupported**,
not a measured time or an infinite speedup. Historical native 450.6637 s and
ComfyUI 1569.344 s results are context only: arithmetic, RNG and measurement
boundaries differ, so no 3.48× performance claim is made.

A fresh attempt of the exact native command with the frozen upstream binary
on V100 exits 1 at option parsing: it does not accept the new
`vae-video-dec=fp16` quantization value. This is request-admission evidence,
not a measured kernel failure or a Before runtime.

`profile_mem --repeat 2` also passed with a 64 GiB process cgroup cap, a
32 MiB warm-write ceiling, zero permitted swap/VRAM leak/OOM/orphans. Each
profiled process performed two full renders, a rejected request, cancellation
and retry, checked warm-cache behavior, and compared raw RGB/PCM/latent
outputs bit for bit. Process walls were 910.0623 and 914.8686 s; peak RSS was
20,691.98 MiB and peak PID GPU memory 27,456 MiB in both. Writes were 12.68 and
12.71 MiB, including requested output files. Both exited successfully with
zero VRAM leak, swap, OOM kills or orphan processes. File-cache reads varied;
the second process is not a cold-disk benchmark.

The C API's device-wide `cudaMemGetInfo` peak reached 29,479,534,592 bytes
(27.455 GiB). This has a different accounting scope from the sampled
per-process NVML peak of 27,456 MiB; the two figures are not interchangeable.

## Fresh numerical quality and preservation

| Comparison | Observed result | Scope |
|---|---|---|
| Native TE vs fixed positive states | relL2 0.00012548343594; cosine 0.99999999257; max abs 0.544921875 | All 91×5120 values |
| Native video VAE vs cached stock VAE | Global PSNR 74.13001647 dB; mean SSIM 0.99998751176 | Identical approved native latent, all 141 float frames |
| Worst video frame | PSNR 73.02424148 dB; SSIM 0.99998451180 | Separate per-frame minima |
| Native audio VAE vs cached stock VAE | relL2 1.1310014948e-6; correlation 0.99999999999936 | Identical latent, stereo 32 kHz, 188,000 samples/channel; before node gain |
| Saved vs candidate TE | `states` tensor exactly equal, max abs 0 | New diagnostic file also includes token IDs/positions, so file hashes differ |
| Saved vs candidate native decoder files | Raw video and audio files exactly equal | Same decoder inputs/weights |
| Saved vs candidate CLI output | Decoded RGB24 and PCM-f32 SHA256 exactly equal | All frames and samples, not MP4 container metadata |

Decoded RGB24 SHA256:
`6605f4ba14a5463067799ce5a15946313f9a63b8de012512dff7adc6af52ed28`.
Decoded PCM-f32 SHA256:
`258c6fec92a6c0176e14aab7288fff63f6c4d3549e2b9393e8c4a2d386124b30`.

These decoder comparisons do not assert full-pipeline equality with ComfyUI,
whose RNG differs, and do not replace official Sage/flash/TE/VAE golden tests.
Exploratory real-activation Block49 raw/LSE criteria from the development
history remain unclosed; no new numerical waiver is claimed.

## Build, tests and audit

Representative fresh synthetic L0 measurements (the complete 12 A16, 47
attention and two text records are in [l0.json](pr1-results/l0.json)):

| Production operation / seeded case | relL2 | Maximum absolute error | LSE max error | Graph max diff |
|---|---:|---:|---:|---:|
| A16 W8, K256, gain1 | 0.000304393 | 0.02082687 | N/A | 0 |
| A16 W16, K513 tail, gain1 | 0.000207950 | 0.009604064 | N/A | 0 |
| Dense prepared tail, Q17/K31, H2/D64 | 0.000110168 | 0.0000760862 | 0.0000002790 | 0 |
| Dense raw causal GQA, Q19/K37, H4/KV2 | 0.000158136 | 0.0003041564 | 0.0004064256 | 0 |
| Dense BF16 segments/prefix/padding/weights | 0.000169620 | 0.0002211639 | 0.0007471197 | 0 |
| Tiny native text W16 / W8 | 0.000115511 / 0.000114452 | 0.000414132 / 0.000569082 | N/A | N/A |
| Integrated block, all rows/columns/keys, 17 / 129 rows | max 0.000249193 / 0.000126569 | Not emitted | Not emitted | Checked bit-exact by test |

The attention component supports generic prefixes as a tested kernel contract;
that does not advertise Ref2VA support in the SM70 application. A16 gain1
rows are representative cases, not maxima over the wide-range stress suite.
The original FP64/FP32 assertions, adversarial inputs, partial warps, policy
transitions and graph replay checks were retained without loosening bars.

| Gate | Result / limitation |
|---|---|
| Independent modern Release builds | Base and candidate built for legal CUDA12.9 `86;89;120` fatbins |
| Modern Release CPU | Base 66/66; candidate 67/67; zero skips |
| Fresh SM70 Release CTest | 8/8: 2 CPU + 6 L0; zero skips; two unused prototype suites removed |
| SM70 host ASan/UBSan/LSan default CTest | 8/8, zero skips; request-only caller and remaining safety results in manifest |
| GPU memcheck / racecheck / synccheck | 6 / 6 / 6 synthetic suites pass, zero errors/hazards/skips |
| GPU initcheck | 6/6 after fixture correction; initial failure retained |
| Semantic mutation strength | 90/90 detected: original 85 + five new guards; 33 affected component cases rerun with corrected fixture |
| Host TSan | Base 66/66, candidate 67/67; four CI stress targets × five consecutive runs per revision; zero diagnostics/skips |
| Modern CPU ASan/UBSan/LSan, Linux | Base 66/66 + pure subset 4/4; candidate 67/67 + pure subset 4/4; zero diagnostics/skips, leak detection on, no suppressions |
| Modern CPU ASan/UBSan/LSan, WSL | Base 56/66, candidate 57/67; same ten startup LSan failures, zero skips/new failures; 49,785 bytes/four allocations per failed case |
| Strict style/performance lint | Base and candidate both pass with zero issues |
| SM70 strict spills | Pass: zero hot spills, one existing allowlisted cold spill, 198 kernel/architecture entries |
| Modern strict spills | **Fail on both:** same 17 hot + 18 cold spill records; zero newly spilling entries; 4,174 base / 4,261 candidate entries scanned |
| CLI/install/C ABI | Installed CLI, SM70 SASS, shared-library alias, all notices; v5 layouts and 20 exports preserved |
| House source reviews | Simplicity, Maintainability, Extensibility; full 106-file Unslop coverage including final docs delta; concrete source findings fixed |
| Lifecycle, sanitizers, mutation strength | Current-code final counts and any failures in verification manifest; synthetic/safety coverage does not imply full-production sanitizer coverage |

Modern spill equality was checked by normalized file, architecture, symbol,
registers, shared/stack/local memory, load/store counts and allowlist state.
It proves no additional spilling entry in these builds; it **does not turn
the existing strict failure into Pass**. Matched Release host builds each
emit two unchanged warnings; sanitizer configurations have their own recorded
baseline warnings. A zero-warning gate is not claimed.

The source fixes found by review cover writable/read/metadata overlap in FP32
normalization, unsupported large decoder shapes before encoding, explicit
unsupported tuning rejection, registry metadata, installed aliases/notices,
and rejecting an incomplete sanitizer suite. Their regressions exercise real
production owners/callers. Isolated mutations and the prior false-green
sanitizer-harness reproduction are retained in the preparation branch/local
evidence; production sources are never altered by those runs.

WSL's ten failed cases all report the same 49,785-byte/four-allocation LSan
signature (260 + 56 + 40 direct bytes and 49,429 indirect bytes), with matching
relative `libcuda` offsets. A standalone `cudaGetDeviceCount` reproducer with
no model or kernel emits the same signature. No ASan memory error or UBSan
runtime error was found in either WSL revision. Repeating both suites with
`/usr/lib/wsl/lib` restored in PATH removes the unavailable-`nvidia-smi`
warning and leaves every status/signature unchanged. This is an unchanged
environment-specific **Fail**, not a suppressed or waived Pass. The added
`volta_contract` CPU test passes. Linux and WSL results are recorded separately.

An additional initcheck run initially reported 526,792 uninitialized reads
when the component test copied its oversized output buffer to the host. The
fixture allocated three times its declared output extent, leaving an unused
tail; both supported output layouts are tight. Commit `55bb9b5` allocates only
the declared extent, without zero-initializing logical outputs and masking
missing writes. The initial failure is retained, and final affected GPU test,
sanitizer and mutation reruns are recorded in the manifest.

## License and dependency evidence

BUSL-1.1 and the existing license remain unchanged. Two external header roots
are selected manually; there is no fetch during configure/build:

| Dependency | Fixed revision | Actual compiled closure |
|---|---|---:|
| 1Cat | `d02a050666497ba88c9c048f656f46ae544fc170` | 3 tracked BSD-3-Clause headers |
| NVIDIA CUTLASS | `da5e086dab31d63815acafdac9a9c5893b1c69e2` | 260 tracked headers |

Both roots were clean, and the actual Ninja dependency closure contained no
untracked headers. Notices and full dependency licenses are included in the
install. No tlsneo implementation was copied, and no new GPL/LGPL static
dependency was added. Model weights are not part of the source distribution.
The contributor must review/sign the CLA personally; no agent signature was
made. [upstream.json](pr1-results/upstream.json) records issue #71, related
SM75 PR #235 and inspected fork revisions; scoped search is not proof that
no competing SM70 implementation exists.

## Attachment inventory and acceptance

Prepared locally on the owner's workstation, under
`work/volta/pr1/review/index.html`:

- `native-cli.mp4`, full 141-frame native output with generated stereo audio.
- `native-cli-strip.png`, frames 0/35/70/105/140, and `native-cli-detail.png`,
  a 384×384 crop from frame 70 at original pixel resolution.
- `native-cli-aac-decoded.wav`, original-volume decoded output audio.
- `preservation-side-by-side.mp4`, saved implementation left/candidate right.
- `same-latent-native.mp4`, native/stock raw WAVs and five full-resolution
  stock/native/difference plates for decoder-only comparison.

Static strips, detail crops and all five same-latent plates were inspected.
Full audiovisual owner acceptance remains pending. Media is excluded from
Git and has not been uploaded publicly; hashes/sizes are in the manifest.

## Open gates and submission verdict

The source/body/evidence/media package is ready for an early scoped review
decision. **It is not fully compliant with all pre-PR gates and is not
merge-ready.** CONTRIBUTING does not exempt Draft PRs. The owner should
decide whether to propose an early Draft with these gaps explicitly disclosed.

Remaining required evidence:

- Same-GPU Before/After on SM86 and SM89: all four canonical Dense variants,
  original references/LoRAs, timing/memory/quality, L0, sanitizers and hot spills.
- Official Sage/flash/TE/VAE goldens and full-model CFG1/CFG2 graph bit-exactness.
- Native Windows CUDA12.9/MSVC build, CPU tests, C ABI and UTF-8/path behavior.
- Resolution of the unchanged strict spill/host-warning gate failures according
  to upstream policy, full audiovisual owner review, and contributor CLA.
- Full-production sanitizer/real-activation numerical acceptance beyond the
  explicitly tested small/safety fixtures, and empirical SOL/Nsight evidence
  if required by maintainers. No SOL percentage is invented.

Owned hardware is GTX1050Ti SM61 and V100 SM70. No SM86/SM89/SM120 device is
available; official `H3_DATA` and required canonical LoRAs are absent. Native
Windows `cl.exe`/`nvcc.exe` are not installed/configured; `nsys` is absent from
the V100 environment. No paid machine, new model download, toolchain install
or external assistance was authorized. Exact remaining commands, inputs and
acceptance bars are in [pr1-gates.md](pr1-gates.md). These gaps do not require
starting Ref2VA, LoRA, W4A16 or Spark development in this PR.
