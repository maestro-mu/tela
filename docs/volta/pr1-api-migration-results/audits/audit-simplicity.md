# Namespace/API migration: Simplicity audit

**Source verdict: PASS.** The fixed upstream namespace/public API migration retains the accepted SM70 owners and computation, and rejects newly serialized unsupported ControlNet input at the existing admission boundary. Cuttable lines in this migration: **0**. Runtime and merge gates are separate and are not waived by this source verdict.

## Review identity and scope

- Fixed upstream: `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`.
- Historical candidate: `1c02110bad18a7e6bd49c61b697b4c7642a7779b`; base `78240f65a14f3ca046b8333a3e483870b4f462c7`.
- Reviewed candidate: `6b3d9166bce353e1746ba210826c9a701accc5b6`; ordinary merge parents are the historical candidate and frozen upstream.
- Candidate tree: `8b6cce6b9647501f5bb6ae23fccfa06e53d718bc`; native tree: `7fad3cf156af81b74f253e47bbf6a7a92963f0dd`.
- Final submitted difference: 106 files, +8,987/-816. Its path set exactly equals the historical 106-path contribution after public-header path migration; missing paths 0, additional paths 0.
- Read `docs/CODING_STYLE.md` first, followed by `docs/PERF_ENGINEERING.md`, `AGENTS.md`, `CONTRIBUTING.md`, the fixed PR template/release layout, and `docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md`.
- Scope is migration compatibility and the retained submitted difference. Previously accepted SM70 algorithm/architecture evidence keeps its original identity; no optimization, general refactor, full test repetition, upstream message or publication is authorized by this audit.

## Resolved finding

The frozen upstream adds `Request::control_latent` and its serializer, but the historical SM70 admission guard did not reject it. An otherwise valid packed request could bypass the ordinary `engine::validate_control` option gate and have its ControlNet input ignored by SM70 execution. The final source fixes this at `native/src/models/h3/pipeline_dense.cpp:95` by adding one unsupported-field term to the existing `check_request` guard. No compute path changes. The real API test at `native/tests/volta/pipeline.cpp:117` serializes a valid-shaped control request, checks refusal before kernel progress/output publication, removes control input, then executes the existing cancel/retry path. Mutation execution belongs to root's fresh verification.

Ordinary `control`/`controlnet` option admission already has a canonical owner: upstream `engine::detail::set` calls `validate_control`, and the SM70 family/probe leaves `supports_controlnet` false. The final test also checks individual/combined options and disabled defaults. `pipeline.cpp:133` retains an engine-owned latent across a refused `tela_set` and compares every value. No extra option-policy branch was scattered through compute code.

## Conflict-resolution review

1. `codecs.cpp`: the candidate's canonical tokenizer implementation remains in `tokenizer_path.cpp`; the old local helper from the upstream side was not duplicated.
2. `dit_embed.{cu,h}`: historical FP32 overloads/rounding choices and upstream `broadcast`/`add_control_skip` declarations and implementation coexist. The new upstream kernels are preserved; historical SM70 kernel formulas, launch shapes and precision choices are unchanged after normalization.
3. `CMakeLists.txt`: fixed `tela_*` targets and new upstream ControlNet owners coexist with the SM70-only closure, mixed-arch refusal and pinned third-party checks. New modern ControlNet tests/owners were not dropped to make SM70 build.
4. `doctor.h`: `gpu/capability.h`, existing capability reporting and fixed `tela/engine.h` include are all retained.
5. `core_arena.cpp`: existing allocation-failure transaction and byte-overflow tests remain under the new root namespace.

## Naming and ownership invariants

- Rename only root namespace/API/build symbols. Keep family `models::h3`, model/schema names, canonical environment variables and pinned third-party `flash-attention-v100/kernel/h3` path unchanged.
- Fixed upstream target names are `tela-cli` (installed executable `tela`), shared `tela` (`libtela.so`) and static `tela_engine`. The new upstream install does not provide an `h3` alias; do not invent one.
- Shared typed Slots/Ring, canonical A16 and Dense owners, FP32 state and text/video/audio execution remain the accepted historical design. No new wrapper, ownership layer or global refactor is necessary for this migration.
- Numerical/kernel evidence cannot be described as raw source-hash identity after namespace changes; normalized equality and its exact transform must be identified separately.

## Complete bounded source coverage

All 106 submitted paths were inventoried against the historical candidate using the explicit `migrate.py::normalize` map, including root-namespace context and explicit global `::h3::`. Ninety-two paths equal that normalized historical source exactly: 69 production-source files, 15 test files, 4 app files, 2 CMake modules, 1 script and the unchanged notice. This is normalized equality, not raw source-hash identity. The helper's contextual transformation preserves family names and dependency directories. The remaining fourteen paths were reviewed individually:

| Path | Nonmechanical remainder and verdict |
|---|---|
| `README.md` | New frozen-upstream ControlNet section/links retained; historical SM70 link retained. CLEAN. |
| `docs/SM70.md` | Exact new CMake flags/public library/API names and unsupported ControlNet scope. CLEAN. |
| `native/CMakeLists.txt` | Frozen ControlNet sources/tests and exact target/env aliases; obsolete old-library alias install removed. CLEAN. |
| `native/cmake/VoltaPipeline.cmake` | Removed obsolete old-library symlink/DLL copy, leaving the current single shared-library owner. CLEAN. |
| `native/include/tela/engine.h` | Upstream public-header introductory name; actual public declarations/layout remain fixed-base declarations. CLEAN. |
| `native/src/engine/engine.cpp` | Frozen-upstream central ControlNet admission retained. CLEAN. |
| `native/src/models/h3/dit_sampler.cpp` | Frozen-upstream modern ControlNet storage/scratch/lifetime additions retained; canonical shared Slots remains the candidate owner. CLEAN. |
| `native/src/models/h3/kernels/dit_embed.cu` | Only frozen-upstream broadcast/control-skip additions relative to normalized old candidate. Historical computation retained. CLEAN. |
| `native/src/models/h3/kernels/dit_embed.h` | Upstream new declarations plus historical FP32 overloads. CLEAN. |
| `native/src/models/h3/pipeline.cpp` | Frozen modern ControlNet lifecycle retained alongside historical canonical schedule/parser extraction and FP16 admission guard. CLEAN. |
| `native/src/models/h3/pipeline_dense.cpp` | One-term unsupported packed-control rejection, detailed above. CLEAN. |
| `native/tests/cpu/engine_options.cpp` | Frozen namespace-shadow avoidance and new default Tela cache path; historical option regressions retained. CLEAN. |
| `native/tests/volta/pipeline.cpp` | Actual API packed/option refusal and failed-set output ownership coverage; retained cancel/retry/free/getter/decoded checks. CLEAN. |
| `scripts/racecheck.sh` | Frozen modern ControlNet test plus new TELA_TESTS diagnostic; existing bounded SM70 suite retained. CLEAN. |

The full path/hash inventory is in `simplicity-normalized-inventory.json`; its fourteen-path remainder is in `simplicity-nonmechanical.patch`. No new wrapper, duplicated helper, hidden lifecycle context, memory policy or cross-layer feature dispatch was introduced. The accepted historical architecture is not reclassified as new work.

## Simplicity checklist and merge status

| Check | Source result |
|---|---|
| Code Judo / file separation | PASS; one existing refusal term, no new phase/class/helper. |
| Zero new hardcoded model/GPU magic | PASS; migration does not add model dimensions or host GPU-special-case dispatch. |
| Zero new band-aids/wrappers | PASS; old shared owners preserved and obsolete install alias deleted. |
| Zero new dead production owners | PASS; modern ControlNet additions keep their upstream callers; SM70 closure remains explicit. |
| Naming/comments/units | PASS for migration; root/public/custom build identifiers follow fixed base, meaningful h3 names preserved. |
| Algorithms / layouts / launch / rounding / memory | PASS by normalized source comparison for inherited SM70 code; modern changes are fixed upstream content. |
| Fresh strict lint / build / ABI / regressions / runtime | Root-owned execution and evidence, not asserted by this source audit. |

No unresolved source blocker remains. Merge status remains pending actual gate results, SM86/SM89 and other unavailable hardware/assets/toolchain gates, owner audiovisual acceptance and CLA. A source PASS is not a claim that all gates passed or that posting/merge is authorized. No duplicate tests/builds were launched by this auditor.
