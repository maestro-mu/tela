# Final sync: House Extensibility audit

2026-12-11 JST. **PASS (source integration)**. No extension or composition regression found in the final-sync delta. This is not a hardware-gate or merge-readiness approval.

## Review identity and scope

- Fixed upstream base: `78240f65a14f3ca046b8333a3e483870b4f462c7`.
- Prior approved candidate: `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`, prior base `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
- Read `docs/CODING_STYLE.md` first, then `AGENTS.md` and `docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md`.
- Inspected the resolved working tree during merge, not an invented final commit identity. Source hashes below bind the audit; compare them after commit.
- All 106 prior submission paths were compared using the complete local Git diff. With hunk offsets/context removed, **103/106 PR deltas are identical**. The three changes are `docs/SM70.md`, `native/src/models/h3/pipeline_dense.cpp`, and `native/tests/volta/pipeline.cpp`.
- The frozen upstream adds/changes 71 paths. All **60 upstream-only paths are byte-identical** to the frozen base in the candidate. The 11 overlapping paths were read individually: CMakeLists, doctor, public engine header, engine implementation, dit_sampler, H3 options header/implementation, modern pipeline, stages, CPU engine_options, racecheck.
- This audit supplements the existing full 106-file preparation review; it does not relabel that review as a new full audit of unchanged numerical code.

## Blockers

None in source integration. Required fresh build/runtime checks remain owned by the main validation task; no absent modern GPU, golden, Windows, human viewing, spill or warning gate is inferred to pass.

## Extension stress tests

| Concern | Verdict | Evidence |
|---|---|---|
| New model family | PASS, unchanged seam | Modern registry and family interfaces remain upstream; separate `registry_dense.cpp` still owns SM70 admission. No new family-specific branch was added to core/CLI. |
| New sampler/quant | PASS, bounded support | Existing W8A16/W16A16 dispatch and all numerical kernels are unchanged by this sync; SM70 refuses new unsupported modes at `checked()` before model loading. |
| Feature composition | PASS | Modern latent upscaler/SelfLift implementation, pack/geometry, CLI/serve/preview/output changes remain byte-identical to upstream. SM70 admission rejects latent upscaler, positive stop/resume and decode off; their disabled/default forms remain accepted. |
| C ABI stability | PASS, source contract | Both fixed upstream and candidate declare ABI version 5 and **21 exports**, including additive `h3_get_audio_latent`; public structs are unchanged. Candidate header differs from current base only in the precision-label comment. |
| Rule of Two | PASS | The shared `build_default_knots()` owner survives once in H3 options and is declared alongside the new latent-upscaler parser. No new helper framework or backend hierarchy. |
| Cross-platform/arch | PASS, source contract | Host/CUDA split and Windows branches are unchanged by sync. Upstream MSVC LoRA fixture corrections remain intact. Real Windows and modern GPU execution remain unverified. |

## Specific integration checks

1. `native/CMakeLists.txt`: SM70 early return still excludes modern upscaler/KV/Spark/quant kernels. Modern target `h3_latent_upscaler`, `pipeline/upscale.cpp`, CPU `latent_upscaler_cpu`, L0 `h3_latent_upscaler`, and L1 parity targets are retained. Source closure is explicit; modern default architecture list is unchanged.
2. `native/cmake/VoltaPipeline.cmake`: static `h3_engine` and shared `h3` compile the same ordinary engine and updated C API, using only SM70 registry/pipeline closure. CLI sources remain the current upstream ordinary render/serve/preview sources. Installed header, executable, shared library alias and notices remain covered by the existing install rules. Pinned 1Cat/CUTLASS revisions and BSD notices are unchanged.
3. `native/src/models/h3/pipeline.cpp:881`: modern FP16 decode admission still rejects unsupported legacy precision, and the upstream latent-upscaler guard plus silent validation path (`resolve_options(..., false, false)`) survive. Current log-control signatures are retained at all merged call sites.
4. `native/src/models/h3/pipeline_dense.cpp:27`: the new guard is in the existing owning admission function, before file/weight/device work. It does not compile or execute modern upscale math. Existing supported defaults stay on the previous numerical path.
5. The updated C API implementation is byte-identical to frozen upstream. SM70 intentionally publishes no audio latent; the getter's documented success-with-null/zero contract is appropriate, while PCM stays in `h3_outputs`. Required null pointers return the existing thread-local error contract. No false claim of audio-latent/SelfLift support is made.
6. `native/tests/volta/pipeline.cpp:60`: real C API regression covers empty getter payload and optional null output pointers, invalid required pointers, failed incompatible `h3_set`, disabled/default acceptance, captured cancel/retry and free, and full-render/cancel/free call sites. Existing full C API output/ownership assertions remain in place. Execution and mutation evidence must be reported separately.
7. `scripts/racecheck.sh:85`: upstream `test_h3_latent_upscaler` remains in the modern suite. SM70 selection still requires all six declared tests; absent binaries fail rather than silently pass. Existing `scripts/test_racecheck.py` remains unchanged.
8. Upstream `engine/c_api.cpp`, `engine/pipeline.h`, H3 pack/geometry/upscale implementation and all new upscaler tests, CLI render/render_spec/serve/output/preview code, and seppia pin were checked byte-for-byte against frozen base. None were overwritten by the old candidate.

## Local commands run

- Full local Git name/stat and normalized added/deleted-line comparison of old and refreshed PRs.
- Byte comparisons of all 60 upstream-only paths and public API/header inspection.
- `python3 scripts/style_scan.py . --include-tests --strict`: exit 0, 0 dirty files; diagnostic duplicate inventory is informational.
- `python3 scripts/perf_lint.py --strict`: exit 0, 0 violations.

No heavy build, GPU use, ref fetch, external contact, private output/history access or code edit was performed by this auditor.

## Audited source SHA256

| Path | SHA256 |
|---|---|
| `native/src/models/h3/pipeline_dense.cpp` | `2c31bd9f27f08fc80b6b6d178653e53d3925f59cdcd7a1d6ab8f95be10b2e31d` |
| `native/tests/volta/pipeline.cpp` | `d18afc15ade616ce9a61d86c24e0a3aa63005efb1ae904911be9079df0919141` |
| `docs/SM70.md` | `ca1d1b9017fb5bd8fa82901a7b6c40f04569b194c8a0f1c38a11ef16417cbe0b` |
| `native/src/models/h3/options.h` | `caf86fed1a1c71a9aac8883b38b617cdd4297f47b67fa258be472c31f80a2955` |
| `native/src/models/h3/pipeline.cpp` | `dda0dde5c0836483591a8efedb094a6782bbcce52e9cda44d7a29e9d67045238` |
| `native/src/engine/c_api.cpp` | `3ef5a21e2d1eaf76734aa015dbb73b6e5b3061091f24c508030a2fb8346e4042` |
| `native/CMakeLists.txt` | `ddd2e0aeac6a4cefe96deda11c8bf305f215e855a3d84e49922cec0e91f4d59d` |
| `native/cmake/VoltaPipeline.cmake` | `2e4e66615f45e65963847a0991743b32466a65e495c1a153a0e3b3d655d38b58` |
| `scripts/racecheck.sh` | `9497e51d83e53fb5ee58fa4fe40bfa1ada14226c483f30bbce867b7837ac4a62` |

## Recommended seams

No new seam or refactor required. Preserve the existing family registration and the single SM70 `checked()` admission boundary. Additional features remain outside this task.

## Final committed identity addendum

Rechecked candidate **`1c02110bad18a7e6bd49c61b697b4c7642a7779b`**. Verdict remains **PASS (source integration)**. All candidate files match the `candidate.files` SHA256 records in `work/volta/pr1-final-sync/source-manifest.json`; that manifest is bound to this exact HEAD. No code edits were made by this auditor.

The docs explicitly list latent upscaler/SelfLift, stop/resume and decode off as unsupported, and document the new audio-latent getter's null/zero return with PCM unchanged. The test now invokes `no_audio_latent(engine)` immediately after diagnostic X0 cancellation, before retry. This checks that a cancelled request cannot publish the new output payload. The subsequent successful retry and `h3_free_vram` checks remain present. No other new source change requires a different architecture assessment.

| Rechecked path | Final SHA256 |
|---|---|
| `docs/SM70.md` | `ca1d1b9017fb5bd8fa82901a7b6c40f04569b194c8a0f1c38a11ef16417cbe0b` |
| `native/tests/volta/pipeline.cpp` | `d18afc15ade616ce9a61d86c24e0a3aa63005efb1ae904911be9079df0919141` |
| `native/src/models/h3/pipeline_dense.cpp` | `2c31bd9f27f08fc80b6b6d178653e53d3925f59cdcd7a1d6ab8f95be10b2e31d` |

### Current ABI size expectations and compact consumer

Derived independently from **both exact public headers** using GCC C11 compilation to assembly on x86_64 Linux, with no linked runtime, model or CUDA execution. This derives the current base's layout instead of carrying the old log's constants forward:

| Public type | Frozen base bytes | Committed candidate bytes |
|---|---:|---:|
| `h3_inputs` | 160 | 160 |
| `h3_outputs` | 128 | 128 |
| `h3_progress_event` | 200 | 200 |
| `h3_output_spec` | 32 | 32 |
| `h3_picture` | 32 | 32 |
| `h3_video` | 64 | 64 |
| `h3_audio_ref` | 24 | 24 |

Both headers still declare ABI 5 and 21 exports. These byte counts are the Linux x86_64 expectation, not a substitute for native Windows ABI verification.

Recommended compact C consumer checks: compare `h3_abi_version()` with `H3_ABI_VERSION`; compare each of the seven public `h3_*_bytes()` functions with `sizeof` of its corresponding public type; call `h3_get_audio_latent(NULL, ...)` and require failure plus a nonempty `h3_error(NULL)`; link/run against the installed `libh3` and `libtela` alias. Separately compare the complete `nm -D --defined-only` `h3_*` symbol set to the 21 declarations derived from the frozen base and current head. The existing asset-backed pipeline test covers valid-engine getter defaults, optional outputs, invalid required data, cancellation, retry and free. Consumer/build/runtime results remain the main task's responsibility.

## Final execution reconciliation

At the completed fixed-base validation, full request synccheck, host ASan/UBSan/LSan request caller, default SM70 host-sanitizer CTest8/8, and all four refined real API-boundary tool checks have passed. The earlier pending statements describe the audit/stop time and are retained as history. The boundary helper executes no model kernels and is not queued-cancel/retry proof; those paths have separate completed caller checks. The interrupted full-request racecheck remains exit9 / NOT COMPLETED, never Pass. Final observed upstream857a995 is unvalidated and has six new namespace/API-related conflicts, so Draft posting remains HOLD. Numerical source, original oracle/mutation identities and candidate1c02110 are unchanged. See artifact-review.md and the main verification ledger for final execution hashes.
