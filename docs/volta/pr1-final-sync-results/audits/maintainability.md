# Final-sync Maintainability and Test Rigor audit

Source verdict: **PASS**. No concrete merge-induced correctness, ownership or maintainability blocker was found in the bounded integration. Test-design verdict: **APPROVE, 9.2/10** for the update scope, conditional on executing the checks below. This is a source audit, not a hardware verification or merge-ready verdict. No runtime result is invented here.

Audit identity: fixed upstream `78240f65a14f3ca046b8333a3e483870b4f462c7`; old candidate `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`; old upstream `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`. The audited snapshot was the resolved merge working tree before its final commit. The hash table below identifies the reviewed overlapping/adaptation owners. Recheck any subsequent production/test edits.

Read `docs/CODING_STYLE.md` first, then candidate `AGENTS.md`, root House Maintainability and Test Rigor instructions. The candidate omits the internal Test Rigor persona document, so the provided preparation tree supplied that instruction file. Inspected the old-candidate-to-resolved-tree delta and its interaction with the current upstream owners; used Git blob comparison to distinguish imported upstream changes from integration edits. No code was edited, no heavy build or GPU job was run, no private outputs/history were inspected, and no external action was taken.

## Findings and integration semantics

1. **Fail-fast admission remains at one backend boundary.** `pipeline_dense.cpp:27–32` parses the current options and rejects active latent upscale, partial-stop, resume and decode omission before codec validation, weight construction or text encoding. Parser validation rejects negative/nonfinite/invalid forms. `latent-upscaler=off`, `stop-after-step=off`, `resume-step=0` and `decode=on` retain the old supported configuration. All three parsed latent-upscaler modes are exercised in the modified production C API test.
2. **Atomic configure remains unchanged.** New rejection happens during family validation before `engine.cpp:450` device/configure operations. `DensePipeline::configure` builds encoder, tokenizer and GPU name locally before committing fields. Failed `h3_set` therefore preserves the previous options and pipeline on these new rejections. The `RamBudgetGuard`/cancel/stream teardown paths are unchanged from the accepted candidate.
3. **Current ABI is preserved.** The fixed upstream header declares 21 `h3_*` exports; the old candidate declared 20. The resolved header has exactly the fixed-base declaration set, including `h3_get_audio_latent`. Only the existing quant-label comment differs from upstream. Struct shapes/ABI version must be freshly compared by a C consumer rather than inferred from the former 20-export result.
4. **Audio getter semantics are appropriate for SM70.** Upstream's getter explicitly succeeds with null data and zero dimensions when no audio latent was published (`c_api.cpp:100–106`). SM70 publishes decoded PCM but leaves the new audio-latent vector empty; reporting an empty optional result follows this contract. An unsupported error here would change upstream API semantics. The existing required-pointer error, optional outputs, and no-audio result are covered in the revised real C API test. `free_vram` resets `last_result`; failed configure leaves it owned by the same engine. Existing single-engine API serialization applies; cancel is the separate atomic entry.
5. **Shared pack and geometry changes are contained.** New canvas-audio and resume branches are imported byte-for-byte from upstream. The SM70 backend rejects canvas/resume and retains generated audio, so its supported branch still assigns the same clean-audio data and unchanged knots. Noise generation, packing layout and geometry defaults remain the production paths, not copies in a test. `Request::stop_after_step` defaults to zero and is not serialized by the unchanged `request.cpp`; the captured-request route cannot introduce a nonzero stop through its supported file format.
6. **Conflict resolution preserves modern behavior.** The relocated shared `build_default_knots` function body is byte-identical to the function at the new upstream base. Both the new `emit_log` resolution behavior and `check_latent_upscaler_guards` call are retained alongside the existing modern FP16 admission rejection. The canonical bounded `Slots` owner remains in use after the sampler auto-merge. New upstream CPU/L0/L1 upscaler targets and the modern racecheck entry remain present.
7. **No new normal-SM70 lifetime policy is introduced.** A direct comparison confirms that the whole `DensePipeline` class, including configure, render, decode, cache and teardown methods, is byte-identical to the old accepted candidate. The only production change in `pipeline_dense.cpp` is early option admission. Engine changes on the ordinary SM70 path concern logging and additive empty `RenderResult` fields; upscaler spill/reset changes are unreachable in the supported SM70 path. Therefore there is no structural reason to repeat all old full-pipeline repeat-2 memory experiments. Carry them with their original source/binary identities and confirm the new ordinary CLI's cleanup.

No blockers requiring a production rewrite were found. No tolerance, spill allowance, numerical contract or oracle was relaxed.

## Maintainability matrix

| Area | Source judgment | Evidence / required execution |
|---|---|---|
| Single source of truth | PASS | One option parser, one shared schedule body, one canonical Slots owner |
| Atomic state and RAII | PASS | New rejection precedes live mutation; native class and normal ownership unchanged |
| Fail-fast and bounds | PASS | Active unsupported modes rejected; existing geometry/cap/codec unhappy paths retained |
| Concurrency and CUDA safety | PASS in update scope | No new SM70 shared mutable state or kernel; rerun changed modern serve CPU coverage with TSan |
| Debuggability | PASS | Explicit Volta error names unsupported options; upstream logging/telemetry retained |
| Durable tests | PASS design | Real `h3_set`, `h3_render`, getter and free calls; mutation and sanitizer execution still required |

## Minimal fresh verification

- Configure/build both fixed modern base and candidate with identical CUDA12.9/GCC14/arch/settings; discover current CPU inventory and run all CPU tests without skips. This includes changed `engine_options`, `engine_geometry`, `engine_preview`, `engine_serve`, `cli_combinations`, and new `latent_upscaler_cpu` coverage. Do not substitute old CPU test counts.
- Fresh SM70 build/install and CTest; verify CLI/shared/static/installed alias/doctor, the complete 21-symbol set and current public struct byte sizes against the fixed base using a C consumer. The API is additive; no old hardcoded 20-export expectation is valid.
- Run revised `test_volta_pipeline ... --request-only` with the approved tensors and ordinary fixture. It covers rejected option updates, valid defaults, cap/geometry errors, correct tokenizer resolution, real cancellation and retry, empty getter and post-free result. Run this changed caller with host ASan/UBSan/LSan and GPU memcheck/initcheck; apply racecheck/synccheck to its affected production closure or retain unchanged kernel evidence by exact source identity. New C API failure, empty-output and lifecycle behavior must be exercised, not inferred solely from builds.
- Prove each new admission term with an individual mutant (`latent_upscaler.active()`, `stop_after_step`, `resume_step`, `!is_decode` removed in turn). A mutant that removes only the entire guard proves less than these four failure classes. A getter-empty-output mutant should leave a sentinel non-null and be detected by the caller test. Existing historical 90 mutations remain historical; these fresh mutants are additional evidence.
- Rebuild/run current CPU TSan suites (including changed serve tests) and five rounds of existing concurrency stress; compare current base and head. Recheck host ASan/UBSan/LSan on the fixed base and head, preserving unsuppressed WSL failures and exact signatures separately from Linux. Recompute warning and spill records against this base rather than assuming the old 17-hot/10-LSan values.
- Regenerate the exact approved full toy-boat CLI with the new installed binary; compare every decoded RGB24 frame and PCM-f32 sample to the old candidate. Record full process and stage timings, RSS/VRAM, no leaks/orphans/swap/nonfinite outputs. A non-bit-exact result requires local numerical explanation before claiming preserved output.
- `style_scan.py . --include-tests --strict`, `perf_lint.py --strict`, and `git diff --check` ran locally during this audit and all exited zero. Style diagnostics list existing structural duplicate candidates but zero dirty files; they are not new integration findings.

Coverage refinement suggested to the implementer: call `no_audio_latent(engine)` immediately after the cancelled diagnostic render, as well as after retry/free. The full variant already checks this after cancellation; the request-only variant should expose the same getter lifecycle assertion to cheap sanitizer runs. This is a test-strength improvement, not a demonstrated production bug.

## Evidence that can be carried

All nine CUDA files introduced/modified by the accepted old PR are byte-identical to the old candidate in this snapshot. SM70 A16, attention component/prepare/leaf, FP32 norm/MLP, DiT trajectory, native text implementation and native video/audio decoder mathematics did not change. Existing oracle, wide-range/partial-warp, mutation, sanitizer and numerical-golden investigations can be retained with their original measured SHA, source/test hashes and limitations. Rebuilding changes binaries and some shared type layouts, so never describe the old binaries as the new measured binaries. Use fresh CTest/caller/CLI evidence to bridge that difference.

Modern conv3d/group-norm/latent-upscaler CUDA changes are imported unchanged from the fixed upstream base. Their presence does not prove new modern hardware execution here. Required modern canonical A/B, official goldens/full-model graph, Windows and unavailable hardware gates remain open exactly as disclosed; the old raw/row/LSE exploration limit must also remain disclosed.

## Reviewed snapshot hashes

| File | SHA256 |
|---|---|
| `native/CMakeLists.txt` | `ddd2e0aeac6a4cefe96deda11c8bf305f215e855a3d84e49922cec0e91f4d59d` |
| `native/apps/tela/doctor.h` | `2b153a0b6f3060c91dbf057d1517541db06461af53b280d32d6b21fb4819ccf9` |
| `native/include/h3/engine.h` | `565d5d7df7b5c99729218d7eb38544d1782f6b1c2c78f09f870f1a4e937d0517` |
| `native/src/engine/c_api.cpp` | `3ef5a21e2d1eaf76734aa015dbb73b6e5b3061091f24c508030a2fb8346e4042` |
| `native/src/engine/engine.cpp` | `f16f299858e01693919856b658357b0a9a5ad89669cedc0127b31c4a09002e35` |
| `native/src/engine/pipeline.h` | `4f6e1b502e2785c230aac3fe8b512f331f978281dc934d621630c90fd6ada06f` |
| `native/src/models/h3/dit_sampler.cpp` | `0b640844ec448bc260e42a4c6545f55a31195ad48b4df61b772c980a12847bd9` |
| `native/src/models/h3/geometry.cpp` | `aee8a3a026182fc053e308131d9ef487b6632ce61610be94e5ccfd611e074797` |
| `native/src/models/h3/options.cpp` | `a3fdeaea0b04bd161d6a692c9324114d72433d2a0a1e9fc9d4b8c9d0cb9caeaf` |
| `native/src/models/h3/options.h` | `caf86fed1a1c71a9aac8883b38b617cdd4297f47b67fa258be472c31f80a2955` |
| `native/src/models/h3/pack.cpp` | `887e7d1712748e8ed139cbd94bf6b680bf9c9d9c96274f503b82cff3c88aee2b` |
| `native/src/models/h3/pipeline.cpp` | `dda0dde5c0836483591a8efedb094a6782bbcce52e9cda44d7a29e9d67045238` |
| `native/src/models/h3/pipeline_dense.cpp` | `2c31bd9f27f08fc80b6b6d178653e53d3925f59cdcd7a1d6ab8f95be10b2e31d` |
| `native/src/models/h3/stages.h` | `ba2b9d8516e40f60bdb105fc092d9c7cbe09e9ab1ab08fe2f92c583194bdd450` |
| `native/tests/cpu/engine_options.cpp` | `732d34e2f45c30e5358359352816b77ead0b09d26fe581f26529156ca54204d2` |
| `native/tests/volta/pipeline.cpp` | `d18afc15ade616ce9a61d86c24e0a3aa63005efb1ae904911be9079df0919141` |
| `scripts/racecheck.sh` | `9497e51d83e53fb5ee58fa4fe40bfa1ada14226c483f30bbce867b7837ac4a62` |

## Committed follow-up identity review

Reviewed merge `69aa533` and final candidate `1c02110bad18a7e6bd49c61b697b4c7642a7779b`. The only follow-up code difference from the reviewed resolved merge is a single added `no_audio_latent(engine)` call immediately after the diagnostic cancellation assertion and before retry. This closes the request-only getter lifecycle coverage refinement above without changing production behavior. Source verdict remains **PASS**; test-design verdict remains **APPROVE, 9.2/10**, subject to the recorded execution gates.

The English `docs/SM70.md` changes correctly name latent upscale/SelfLift, stop/resume and decode omission as unsupported. Its additive audio-getter paragraph matches upstream's empty-result contract and keeps decoded stereo PCM distinct. It makes no new feature, performance or modern-hardware verification claim. The former snapshot hashes remain provenance for that review; the two updated identities are:

| Final reviewed file | SHA256 |
|---|---|
| `native/tests/volta/pipeline.cpp` | `d18afc15ade616ce9a61d86c24e0a3aa63005efb1ae904911be9079df0919141` |
| `docs/SM70.md` | `ca1d1b9017fb5bd8fa82901a7b6c40f04569b194c8a0f1c38a11ef16417cbe0b` |

The delegated bounded WSL remeasurement is complete in `audit-wsl-lsan.md` and `wsl-lsan/summary.json`. Both new base and candidate run four selected real CPU executables once: one pass, three matching driver-startup LSan failures, zero skips. The new upstream latent-upscaler CPU test is measured directly; no current full-suite failure count is inferred from the former ten failures. This leaves the unsuppressed WSL gate failing and does not change the source-audit verdict.

## Bounded caller-sanitizer scope addendum

Reviewed the supplemental public API admission/getter/failed-render/free harness and its relationship to the interrupted full 50-layer request racecheck. `test-rigor-bounded.md` records the evidence design and concrete helper refinements. The unchanged kernel owners plus six fresh substantive kernel suites and twelve successful race/sync checks supply current device coverage; the normal/memcheck/initcheck real request caller supplies actual sampling/cancel/retry evidence. The admission-only helper is supplementary and must not be called full-model race or cancellation proof. The interrupted full request racecheck remains NOT COMPLETED. Pending caller synccheck/host sanitizer executions require actual results before marking the bounded verification finished. No production defect or need for additional features was found.

The refined helper review is complete at source SHA256 `2e201e02aa9e5f71bd3372707d1a4a9df995c16410d8a43f1de5da4144f00cb8`: null-engine/output cases, getter error text, all work-stage counters and bounded-indexing errors now cover the identified supplemental gaps. No helper-source blocker remains. The full request racecheck is explicitly NOT COMPLETED after SIGKILL of the verified owned target (recorded exit9); planned remaining runtime checks still require real results.

## Final execution reconciliation

At the completed fixed-base validation, full request synccheck, host ASan/UBSan/LSan request caller, default SM70 host-sanitizer CTest8/8, and all four refined real API-boundary tool checks have passed. The earlier pending statements describe the audit/stop time and are retained as history. The boundary helper executes no model kernels and is not queued-cancel/retry proof; those paths have separate completed caller checks. The interrupted full-request racecheck remains exit9 / NOT COMPLETED, never Pass. Final observed upstream857a995 is unvalidated and has six new namespace/API-related conflicts, so Draft posting remains HOLD. Numerical source, original oracle/mutation identities and candidate1c02110 are unchanged. See artifact-review.md and the main verification ledger for final execution hashes.
