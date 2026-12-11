# Bounded final-sync Test Rigor scope review

Source: fixed base `78240f65a14f3ca046b8333a3e483870b4f462c7`, candidate `1c02110bad18a7e6bd49c61b697b4c7642a7779b`. Review is read-only. No production change, heavy job, ref fetch or new feature was performed by this auditor.

**Verdict: APPROVE the bounded evidence design, 9.2/10, conditional on the remaining planned caller synccheck/host ASan checks and supplementary-harness checks completing.** No concrete production bug was found. The intentionally stopped full real-request racecheck must remain **NOT COMPLETED**, with its signal/command/log identity retained. This is not merge approval or a claim that all full-model sanitizer gates passed.

## Why the scope is sufficient

The only new SM70 production logic is the two-line early admission check in `pipeline_dense.cpp:29–30`. The complete `DensePipeline` configure/render/cache/codec/teardown class remains unchanged from the accepted old candidate. The imported C API getter follows the fixed new upstream source. No SM70 device kernel or model arithmetic was modified by this sync.

The six actual kernel test sources (`a16`, `component`, `integration`, `text`, `video_ops`, `trajectory`) are byte-identical to the accepted candidate; a fresh `git diff --quiet 55bb9b5 HEAD -- <six test paths>` succeeded. The carryforward map separately binds unchanged A16, attention, trajectory, native text, native codecs and dependency owners to their original SHA256 values. Fresh binaries were rebuilt and their six numerical suites passed. The retained racecheck log explicitly reports **12 passed, 0 skipped, 0 failed** for the six substantive racecheck/synccheck pairs; all six also have fresh memcheck/initcheck success records. This supplies nontrivial current GPU coverage rather than relying on an empty admission-only GPU-tool run.

The updated, committed real request caller has passed normal execution, memcheck and initcheck. Its assertions require real 50-block sampling, exact progress/geometry, cancellation at the final diagnostic X0, no partial publication, getter emptiness, successful retry and release. Those observations cannot be obtained by refusing every request before sampling. The main full native CLI also completed with output equal to the old candidate, according to the primary evidence package. The additional full request racecheck was stopped after running more than twenty minutes through unchanged computation, with no completion verdict. No result from that partial run is promoted to a pass.

The requested task allows focused retesting with explicit source/binary/test identity for unchanged areas. Its mandatory race/sync rule applies to new or modified multi-warp kernels; the sync introduces none in the SM70 closure, and the fresh six suites additionally cover the submitted kernel implementation. Consequently, finishing every possible full-model device-instrumented path is not a condition for declaring this bounded final-sync package complete. Existing full-model graph, official golden, modern canonical, Windows and other previously disclosed merge gates remain open independently.

## Supplementary harness review

Reviewed `api_admission.cpp`, initial SHA256 `e2f2d57153d21133517996bbc25e42566b3ad101960dc11f7f1061463ba4592c`. It uses the ordinary exported API and the same approved public checkpoint/prompt/settings. It opens a real engine, exercises all three unsupported upscale modes plus stop/resume/decode omission, checks explicit backend error text, restores supported defaults, checks the audio getter, refuses invalid/oversized geometry before encoding, and frees after failures and setting the cancel flag. It does not reimplement production parsing, shape math or GPU kernels. Stack callback/prompt/output lifetimes and the `unique_ptr` close owner are correct.

Two concrete test-strength refinements were sent to the implementer before execution:

1. Add `h3_get_audio_latent(nullptr, &data, ...)` with a valid data-output pointer and assert `h3_error(nullptr)` names the getter. The existing `(nullptr, nullptr, ...)` and `(valid_engine, nullptr, ...)` cases do not independently exercise the null-engine branch: removal of only that guard would go undetected by them. The fixed upstream CPU test covers this case, but the supplementary actual SM70 API harness should exercise it directly too.
2. Count all progress callbacks, or explicitly count sample/block/step/decode callbacks alongside encode. For oversized shapes, require the existing `bounded indexing` error class. This makes the intended admission cause and lack of sampling observable instead of allowing an unrelated pre-render failure to satisfy a generic nonzero return.

The latter is strengthening of the supplemental assertions; the committed actual caller already checks bounded-indexing error text. No production behavior or candidate-branch change is required. The implementation should record the final helper source/binary hash after any refinement.

Setting `h3_cancel` and immediately calling `h3_free_vram` proves flag/free safety. It does **not** prove queued-work cancellation or successful retry; the complete real request caller supplies those separate observations. Likewise, a racecheck/synccheck pass on this admission-only helper contains no model-kernel race/sync coverage. It is useful only as a clean launch/admission/getter/error/free lifecycle check at the changed host boundary. The six nontrivial GPU suites remain the kernel evidence.

## Required final presentation

| Evidence | Bounded interpretation |
|---|---|
| Fresh six kernel suites and their 12 race/sync checks | Current nontrivial device safety/numerics; retain all actual source/test/binary/log hashes |
| Real request normal/memcheck/initcheck | Real sampling and cancel/retry/publication path passed; exact command and output assertions remain bound to the new revision |
| Real request synccheck and host ASan/UBSan/LSan | Planned at review time; fill with actual completion records, not a forecast |
| Full real request racecheck | **NOT COMPLETED**; retain owned-process interruption and raw partial log, never count it as Pass |
| Supplementary public API helper under race/sync and other tools | Admission/getter/error/free scope only; no model-kernel or full-cancel/retry claim |
| Five fresh semantic mutations | All four admission terms and empty-getter behavior were individually detected by their expected assertions; older 90 remain historical evidence |
| Previous repeat-2 memory results | Inherit with original identities because normal lifetime policy is unchanged; bridge with fresh CLI cleanup and real request caller |

Do not silently remove the interrupted command from the command inventory, describe every attempted sanitizer command as passed, count the helper as a full-model racecheck, or infer a new current WSL full-suite failure count from its bounded driver subset. The helper must remain supplementary: durable new-option/getter regressions are already committed in `native/tests/volta/pipeline.cpp`.

Once the still-planned applicable executions complete and the helper refinements are checked, this evidence chain is sufficient for the requested changed-area final-sync verification. It does not waive CONTRIBUTING requirements, grant permission to post a PR, or establish merge readiness.

## Refined helper and bounded-stop identity review

Reviewed the refined helper source, SHA256 `2e201e02aa9e5f71bd3372707d1a4a9df995c16410d8a43f1de5da4144f00cb8`. It now independently tests `(null engine, valid data output)` and `(valid engine, null data output)`, verifies the getter-named global error, counts all encode/sample/block/X0/decode/done work stages, and checks the `bounded indexing` error class for oversized geometry. Both concrete refinements above are resolved. The corresponding independent null-pointer cases are already durably present in fixed upstream/candidate `native/tests/cpu/latent_upscaler_cpu.cpp:382–390`; the supplement supplies the actual SM70-library execution of those same API boundaries. There is no remaining helper-source blocker.

The refined helper is compiled as a distinct `api_boundary` binary; final `api-boundary-*` run records must bind its hash and must not be conflated with an earlier helper binary. The source still only exercises admission/getter/error/flag/free behavior. Passing its four GPU-tool invocations cannot be presented as a full-model racecheck or real-work cancellation test.

The remote `bounded-sanitizer.json` now records that SIGINT did not terminate the owned instrumented full-request target, so the primary agent verified that target's PID/executable and stopped only it with SIGKILL. The actual `sm70-racecheck-request` record has exit code **9**, wall **1689.4897744940245 s**, and partial log SHA256 `ef4033c06e7bcf7046dc5a8e48646decc671e4c0508e7705b08996284b6e07f7`. Its outcome is **NOT COMPLETED**. That explicit outcome controls even if any surrounding tool wrapper reports a different or zero status. No new candidate source edits were made.

Exact-flags qualification: the six-suite memcheck commands include `--leak-check full`, while the recorded full-request memcheck command does not. The latter proves its actual memory-access check, not an unrun full-request CUDA allocation-leak check. Retained repeat-2/fresh CLI cleanup evidence remains separately identified; host LSan claims require the actual enabled settings and observed results.

## Final execution reconciliation

At the completed fixed-base validation, full request synccheck, host ASan/UBSan/LSan request caller, default SM70 host-sanitizer CTest8/8, and all four refined real API-boundary tool checks have passed. The earlier pending statements describe the audit/stop time and are retained as history. The boundary helper executes no model kernels and is not queued-cancel/retry proof; those paths have separate completed caller checks. The interrupted full-request racecheck remains exit9 / NOT COMPLETED, never Pass. Final observed upstream857a995 is unvalidated and has six new namespace/API-related conflicts, so Draft posting remains HOLD. Numerical source, original oracle/mutation identities and candidate1c02110 are unchanged. See artifact-review.md and the main verification ledger for final execution hashes.
