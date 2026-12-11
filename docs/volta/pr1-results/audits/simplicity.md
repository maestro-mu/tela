# AUDITOR_CODE_SIMPLICITY — PR1 preparation audit

2026-12-11 JST. Read-only review of the candidate worktree against fixed upstream `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`. Reviewed `docs/CODING_STYLE.md` first, then `AGENTS.md`, the House Simplicity checklist, the production changes and owning callers, and the added test/oracle call paths. This is an audit of an evolving, uncommitted candidate; the primary agent must bind the final verification manifest to the committed head.

**Verdict: PASS for structural draft preparation after the cuts below; 0 further mandatory cuttable LOC identified in this seat. This is not merge approval or a modern-GPU non-regression result.** Modern generated-code/performance, numerical, sanitizer, lifecycle and hardware proof gates remain the responsibility of the accompanying verification matrix.

Snapshot diff: `102 files changed, 8617 insertions(+), 838 deletions(-)`. SHA256 of `git diff upstream/main` at report generation: `75663ebacf7a29069df672ed88a8ac1bcc93d90ab990df4e98e00799f2363bd4`. Untracked new files are outside that Git diff hash; `native/cmake/Volta.cmake` was separately read.

## Findings raised and resolved during this audit

| Initial location | Finding and rule | Smallest change / disposition |
|---|---|---|
| `native/apps/volta/main.cpp:20` and `stream.cpp:71` | The old capability probe still said full model/TE/VAE were unavailable; the stream program measured a repeated FC1/block0 proxy, not the actual Native T2VA pipeline. Keeping these as default production targets expands PR1 and presents stale behavior (§1, §7). | Both obsolete programs and target wiring removed. Required diagnostic text/codecs/trajectory programs remain for TE/VAE and model equivalence evidence; they are not installed as the user CLI. |
| `native/src/kernels/linear/compat.cpp:5`, `compat.cu:71` | Old explicit-FP32 BF16 GEMM and split code-dot INT8 backends had only test callers. Native `nn::f32::Linear` uses `compat/a16.cu`. A regression suite was keeping retired prototypes alive (§1.4, §1.6, §7). | Removed old `.cpp/.cu`, their obsolete API/layout pieces and `tests/volta/leaf.cpp`; retained A16 Shape/Trace/bounds/region owners and real A16 tests. |
| `native/src/kernels/attn/compat.cpp:5`, `compat.cu:66` | Separate `DensePlan` backend was test-only; production DenseBlock, Qwen TE and FP16 VAE all use `Component` then `leaf.cu`. Duplicate low-level ownership was unnecessary (§1.4, §1.6). | Removed direct-backend `.cpp/.cu`, Args/DensePlan API and `tests/volta/dense.cpp`. Kept shared `span()` validation actually used by Component. Component tests retain FP64, tails/strides, graph and failure-transition coverage. |
| `native/CMakeLists.txt:158` (initial port) | Approximately 165 lines of Volta-only source closure obscured the modern target graph and retained partial-prototype targets (§1.2). | Extracted explicit closure into `native/cmake/Volta.cmake`; required pinned dependencies now fail at configure when absent. Default modern source/target flow remains in the original owner. |
| `native/src/models/h3/kernels/dit_embed.cu:28,40,51,219` | Runtime `rounded` parameters added precision decisions inside the per-element CUDA loops. Shared head tuning also changed BF16 launch bounds (§1.3, §3, §5). | Device kernels now specialize `template<bool Rounded>`, with host selection once per launch; BF16 head min-block value remains 1 while float uses 2. A transient extra launch argument introduced by the edit was reported and corrected. This does **not** establish modern machine-code or timing equivalence: shared forced inlining/unrolling still needs the explicit modern proof gates. |
| `native/src/models/h3/dit_weights.cpp:1`, `dit_sampler.cpp:597` (initial port) | Two unused checkpoint includes and unrelated modern `modes.reserve` change increased the submitted surface (§1, §7). | Removed. Upstream's recent bias folding/LoRA semantics remain in its owning loader. |

The eight removed complete source/test files total **1,087 LOC** in the initial port (28 + 324 + 17 + 162 + 11 + 104 + 287 + 154). Obsolete declarations, layout pieces and CMake wiring yield additional cuts; do not count the CMake extraction itself as deleted functionality.

## Remaining blockers (must fix)

None newly identified by this structural seat after the above corrections. Do not interpret this statement as completion of the other House seats or hardware gates. In particular, modern precision paths are touched by shared `dit_embed.cu`, `norm/adaln.cu`, and VAE plan extraction. Build success and source inspection cannot close the required SM86/SM89 A/B and numerical gates.

## Simplification cuts

| Location | Smell | Cut | Replacement |
|---|---|---:|---|
| Eight retired files listed above | Prototypes kept alive by prototype-only tests | 1,087 LOC, applied | Existing live A16/Component callers and tests |
| `native/cmake/Volta.cmake` | Some positive dependency/target conditions are now redundant after mandatory-root validation | Optional small cleanup; not a gate | Remove the always-true wrappers while retaining `H3_TESTS` guards; no new abstraction |
| `pipeline_dense.cpp::elapsed`, `trajectory.cpp::milliseconds` | Small repeated elapsed-time helpers; latest upstream also owns `engine::elapsed_ms` | Optional; not a gate | Use the established helper only where that preserves dependency direction; do not introduce engine includes into the model-math layer solely to remove two lines |

No broad unification of modern and SM70 arithmetic is requested. The separate SM70 source closure isolates unsupported modern instructions, and shared options/tokenizer/normalization/config/VAE planning code has been extracted into existing canonical owners instead of duplicating it. TE, DiT and VAE use materially different precision and layouts, so a new speculative backend framework would increase PR1 scope.

## Simplicity gate checklist

| Gate | Result / limits |
|---|---|
| Code Judo / file boundaries | PASS after retired closure removal. New production files stay below 1,000 lines. The trajectory is one ordered load/plan/run/download path; avoid an artificial fat internal header. |
| Shared layers and magic dimensions | PASS for reviewed additions: H3 dimensions are read from H3 config; TE topology comes from shared `Config::load`; compatibility attention's bounded D/Dv set is a kernel contract. |
| Band-aids / dead wrappers | PASS after removal of obsolete direct GEMM/attention APIs. PIMPL wrappers and measure/execute entry points enforce resource/ABI/scratch boundaries. |
| Zero-caller search | PASS for the removed prototype backends. Live production chain is CLI/C ABI → DensePipeline → Fp32Encoder / dense::denoise / native decoders → A16 / Component. Diagnostic-only entry points are identifiable and excluded from installation. |
| Prose comments / names / units | `python3 scripts/style_scan.py . --include-tests --strict` exited 0. Scanner reports existing textual duplicate candidates (including alternate registry definitions); these are not automatically semantic clones. |
| Source-only modern non-regression | OPEN proof gate. Float/BF16 specializations and shared extraction require the documented same-toolchain builds and same-GPU baseline/head validation. |
| Publishing / preserved branches | No upstream messages, Git mutations, preserved-branch changes or production code edits were made by this auditor. Only this local audit artifact was written. |

Commands used include `git diff --numstat upstream/main`, `git diff upstream/main`, `rg` over compatibility API callers and new files, and the repo-local strict style scanner. No unavailable GPU run was represented as passed.
