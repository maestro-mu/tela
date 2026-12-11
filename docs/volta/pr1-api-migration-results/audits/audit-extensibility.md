# Extensibility audit — namespace and public API migration

**Source verdict: PASS.** The migration follows the fixed upstream public interface and build ownership, preserves the isolated SM70 backend, and rejects the newly introduced unsupported packed ControlNet input at the existing admission boundary. This is not a merge-gate approval.

Reviewed candidate `6b3d9166bce353e1746ba210826c9a701accc5b6`, native tree `7fad3cf156af81b74f253e47bbf6a7a92963f0dd`, scripts tree `8f29a4758b5ada8e26e99279e0e465fd3479f629`. Frozen upstream `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`; prior measured candidate `1c02110bad18a7e6bd49c61b697b4c7642a7779b`.

Read first: frozen `docs/CODING_STYLE.md`, `docs/PERF_ENGINEERING.md`, `docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md`, `AGENTS.md`, and `CONTRIBUTING.md`. This read-only review is limited to the compatibility migration and retained submission. No code change, build, upstream post, or new algorithm is authorized to this auditor.

## Resolved findings

1. Upstream names are authoritative: shared target `tela`, static target `tela_engine`, CLI target `tela-cli` (executable `tela`), public `include/tela/engine.h`, and `TELA_ABI_VERSION 5`. Upstream does not retain an old `h3_*` API or `libh3` compatibility alias. The SM70 packaging must remove its old reverse alias instead of introducing an unsupported compatibility surface.
2. Genuine family/schema/resource names must survive. Examples include `models::h3`, `models/h3/`, checkpoint keys and model filenames, the pinned external `flash-attention-v100/kernel/h3` include path, and canonical upstream environment variables such as `H3_DATA`.
3. New upstream `engine::Options::controlnet/control` are already rejected through shared `engine.cpp::validate_control`, because the SM70 family's `ModelSpec` leaves `supports_controlnet=false`. A duplicate feature-specific check in another layer is unnecessary.
4. Upstream `model::Request` now stores `control_latent` and the ControlNet schedule (`models/h3/dit.h`), and `engine::request::read` loads them from persisted requests (`models/h3/request.cpp`). The old SM70 guard omitted this unsupported field. The final `pipeline_dense.cpp:95` rejects nonempty control data before sampling; the real request test at `tests/volta/pipeline.cpp:117` writes that payload, checks refusal/no output/no block events, clears it, and retains actual cancellation/retry coverage. `pipeline.cpp:134` additionally checks that a failed control configuration preserves the engine-owned latent. This changes admission for an unsupported new input, without modifying supported inference math.
5. The initial root-namespace replacement could also rewrite nested `models::h3::family()`. The final normalizer distinguishes root qualification, and `registry_dense.cpp:15` correctly retains `models::h3::family()`. No `models::tela` family was introduced.

## Public ABI and export ownership

The candidate `native/include/tela/engine.h` differs from the frozen base only in the existing quantization-label comment. Removing comments yields byte-identical source. All seven public value structs (`tela_inputs`, `tela_outputs`, `tela_output_spec`, `tela_progress_event`, `tela_picture`, `tela_video`, `tela_audio_ref`), member order/types/array extents, enums, callback signature, packing/alignment directives and 21 function declarations therefore match the base. `TELA_ABI_VERSION` remains `5u`. No compatibility alias or new ABI bump was added. Actual compiler-reported sizes, offsets, alignment and linked export checks belong to root's fresh ABI runs; this audit does not relabel source equality as a Windows binary test.

The Windows `TELA_BUILDING_SHARED`/`TELA_STATIC`/`TELA_API` macro branches are identical to the base. `engine/c_api.cpp` is byte-identical to the base (SHA256 `82848824cac8d7350752e7be891ae61a321e6f25970772c5404107e3893cf272`), so exception conversion, getter ownership and exported entry signatures retain the upstream implementation. `include/tela/w4a4_c.h` is also byte-identical (SHA256 `b3feb810eef32a049ee8e7f670d211c179dcbbb68dd3dc73a6870adecc57e526`). Modern standalone `tela_w4a4` wiring remains the fixed upstream wiring; the separate SM70 closure does not pretend to support that backend.

`cmake/VoltaPipeline.cmake:24` builds `tela_engine` static and `tela` shared from the real engine/C API. Static consumers receive `TELA_STATIC`; the shared target receives `TELA_BUILDING_SHARED` and the `tela_*` export map. The CLI target is `tela-cli` with executable name `tela`. Install paths are `include/tela`, `libtela`/`tela.dll`, assets/presets and dependency notices; the obsolete libh3 alias creation is gone. CMake still rejects mixed SM70/modern architectures and CUDA 13 for SM70. No toolchain or dependency was introduced by this migration.

## Whole submitted-path classification

All **106/106** submitted paths were enumerated and compared against the approved prior candidate with the explicit rename map. `extensibility-path-classification.json` records every path and the fixed identities.

| Classification | Paths | Review basis |
|---|---:|---|
| Whole source equal after namespace/API/build-prefix normalization | 92 | Exact normalized comparison; raw source hashes are not falsely claimed equal |
| Contribution's added/deleted lines equal after normalization over updated upstream context | 9 | Exact normalized patch comparison |
| Residual migration/ownership/admission changes manually reviewed | 5 | Listed below |

The five residual owners are `docs/SM70.md` (current names and unsupported ControlNet statement), `cmake/VoltaPipeline.cmake` (canonical shared target/install and alias removal), `models/h3/kernels/dit_embed.cu` (upstream ControlNet additions retained), `models/h3/pipeline_dense.cpp` (single refusal term), and `tests/volta/pipeline.cpp` (real regression/ownership checks). The upstream `broadcast_kernel`, `add_control_skip_kernel`, `broadcast`, and `add_control_skip` definitions are each byte-identical to the fixed base. Existing FP32 overloads coexist with those upstream functions. This merge does not rewrite their formulas, layouts, precision or launch geometry.

The shared `engine/options.{h,cpp}`, `engine/pipeline.h`, packed-request read/write owner, `models/h3/dit.h`, ControlNet implementation/header, CMake presets and CI/release workflows are byte-identical to the frozen base. The tokenizer helper remains extracted once in `tokenizer_path.cpp` and is explicitly compiled into both closures. Its lookup policy is preserved with `TELA_ASSETS_DIR`.

`THIRD_PARTY_NOTICES.txt` is byte-identical to the previous candidate. `cmake/VoltaDense.cmake` is identical after the mechanical target/option prefix mapping, retaining both pinned commit SHAs, tracked-tree clean checks, actual external `kernel/h3` paths and BSD-3-Clause license installation. No personal preparation docs, media, binaries or new dependency contents enter the submitted path list.

## Extensibility stress test

| Concern | Source result | Reason |
|---|---|---|
| New model family | PASS | Existing family registry seam retained; no migration-specific framework or core state added |
| New sampler/quant | PASS | Existing typed options and explicit SM70 support boundary preserved |
| Feature composition | PASS within advertised scope | Modern ControlNet remains intact; unsupported SM70 option and packed-request paths fail explicitly |
| C ABI stability | PASS against fixed new base | Identical declarations/layout source, ABI 5, canonical tela exports |
| Rule-of-Two genericity | PASS | Shared helpers retain one owner; no speculative abstractions |
| Cross-platform/architecture | PASS source; hardware gates pending | Canonical export macros and SM70-only closure retained; no Windows or SM86/89 execution claimed |

**Blockers in the reviewed migration source: none. Recommended new seams: none.** Preserve the single request admission check and current ownership boundaries. Build, sanitizer, actual ABI/export/install, rendered-output and remaining modern-hardware/official-oracle/Windows gates must be reported separately. This source PASS neither supplies missing hardware evidence nor waives CONTRIBUTING gates.

## Bounded CI/release policy follow-up

The full frozen CI workflow, full release workflow and CMake presets were read. `ci-release-policy.json` records 27 exact policy excerpts with fixed source line numbers, 12 file identities (Git blob SHA plus SHA256), the standalone export names, and the static/shared packaging distinction. No workflow was run or dispatched by this auditor.

| Fixed policy source | Git blob in base and candidate | Relevant contract |
|---|---|---|
| `.github/workflows/ci.yml` | `750d584ac92325a29689e8d8fe8071698d23f31f` | `-DTELA_TESTS=ON`; actual Windows CLI build target `tela-cli`; modern SM86 Release/host sanitizer checks; CPU skips rejected; TSan four-target stress repeated five times |
| `.github/workflows/release.yml` | `11cd8160f70ae587b533f73471d225a9109d1745` | Modern `86;89;120` fatbin; `TELA_CODEC_GAZER_ROOT`; current `libtela.so` and separate `libtela_w4a4.so`/`tela_w4a4.dll` artifacts; retained meaningful `H3_REQUIRE_CODEC_GAZER` environment variable |
| `native/CMakePresets.json` | `cd7adb608d8160d51c34ba167e902ceb2318d6fb` | `TELA_TESTS`, Release `86;89;120` default, existing CPU ASan/TSan presets |

All three policy files are byte-identical to the fixed base. Modern shared/static/standalone target definitions in `native/CMakeLists.txt` retain the upstream names and flags. Shared `tela` is a library build target; the executable build target is `tela-cli`, with output filename `tela`. `TELA_BUILDING_SHARED`, `TELA_STATIC`, and `TELA_W4A4_BUILDING_SHARED` retain their separate jobs. The proposed local `run.py` uses actual `TELA_TESTS` and `TELA_VOLTA_*` flags. Its CUDA12.9/GCC14 measurement environment is explicitly separate from upstream CI CUDA12.8/GCC13 and unexecuted Windows coverage.

The fixed standalone ABI declares eight exports: `tela_w4a4_abi_version`, `tela_w4a4_last_error`, `tela_w4a4_scratch_bytes`, `tela_w4a4_quantize_down`, `tela_w4a4_gemm`, `tela_w4a4_linear`, `tela_w4a8_scratch_bytes`, and `tela_w4a8_linear`. ABI version remains 1. The fixed export map publishes only `tela_w4a4_*` and `tela_w4a8_*`; its hidden visibility, static CUDA runtime and cuBLASLt link are preserved. Both public header and implementation are byte-identical to base. Release policy checks that this standalone library has no dynamic libtorch, libcudart or libcuda dependency. The SM70 closure does not provide this unsupported standalone backend, and this task adds no SM70 release job.

`tela_engine` is a static build target, **not an installed static SDK archive**. Both fixed modern and new SM70 install rules install the shared `tela` target, public headers and runtime resources. Windows `ARCHIVE DESTINATION lib` supplies shared-target import libraries; it does not install `tela_engine.lib`. The proposed static C11 consumer correctly compiles with `TELA_STATIC` and links build-tree `.a` archives plus dependencies. Shared consumers use installed `-ltela`. The SM70 install has no `libh3`, `h3.dll`, old include directory, reverse symlink or DLL-copy alias. Release's unsuffixed aliases refer to `cu128` **artifact filenames**, not old C API or library names.

No change to the source verdict. These are policy/source checks, not claims that CI, release packaging, Windows or modern GPU tests have executed.
