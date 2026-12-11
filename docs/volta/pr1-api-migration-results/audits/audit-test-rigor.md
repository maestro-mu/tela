# API migration test-rigor audit

Audited source: candidate `6b3d9166bce353e1746ba210826c9a701accc5b6`, fixed upstream `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, historical candidate `1c02110bad18a7e6bd49c61b697b4c7642a7779b`.

Instruction provenance: fixed upstream `docs/CODING_STYLE.md` sections 5–6 and 8 and the current task were read. `857a995` has no `docs/HOUSE/AUDITOR_TEST_RIGOR.md` entry; the repository-local preparation-branch House file referenced by the user's AGENTS instructions was read instead. This is not a claim that the House file belongs to fixed upstream.

**Bounded source/test and completed local-runtime evidence verdict: APPROVE, 9.2/10.** The review below verifies the coordinator's completed local checks and one paired latency observation. The explicitly missing hardware/asset/platform gates remain pending; modern strict-spill and zero-warning gates remain failed. No builds, tests, mutations, downloads, or external actions were launched by this audit seat; it only read existing sources, manifests and logs.

## Coverage and selected reruns

The migration classification contains 106 contribution paths: 92 exact after the explicit rename, eight upstream-context, two documentation, two build-ownership, one admission-only, and one regression-test path. The complete dense pipeline class and resource policy are unchanged after renaming; the new SM70 behavior is an early refusal of the upstream's unsupported packed ControlNet tensor. This supports a bounded rerun, rather than repeating historical numerical exploration or four full native renders.

| Evidence | Selected scope | Valid claim / limit |
|---|---|---|
| Modern Release | Fixed base and candidate, identical CUDA12.9/GCC14, default86/89/120 and compiler-selected specialization, all registered CPU tests | Fresh build and CPU regression results; no modern GPU execution claim. Compare existing warnings and complete spilling records, preserving failures. |
| SM70 Release | Fresh closure, install, all eight registered default tests | Fresh 2-CPU/6-GPU suite results. Count zero skips explicitly. |
| Host ASan/UBSan/LSan | Each revision: core_arena, engine_options, engine_request, model_controlnet, concurrency, engine_serve, engine_output_name, model_nvfp4_cache | Fresh eight-test subset only, with leak detection and no suppressions. Historical complete Linux suites keep old identities and totals. |
| Host TSan | Same eight selected tests per revision plus concurrency, engine_serve, engine_output_name, model_nvfp4_cache ×5 per revision | 40 extra stress executions across the two revisions; not five fresh full-suite runs. Existing real concurrency tests exercise multiple worker threads and deterministic synchronization. No new mutable state is introduced. |
| SM70 host ASan | Eight default tests plus actual request caller | Host-instrumented renamed source and actual failure/unwind/ownership bridge, not device race instrumentation. |
| SM70 kernel tools | a16, component, integration, trajectory, text, video_ops under memcheck/initcheck and repo racecheck/synccheck | Six real production-kernel suites under each tool. Require completed zero-error/hazard results; memcheck uses full device leak checking. |
| Actual request | Normal, memcheck, initcheck, synccheck, with a two-step small persisted fixture through all 50 blocks | Real cancellation, retry, captured-control refusal and latent ownership. It bypasses full prompt encode/video/audio decode, which have separate evidence. No full-request racecheck is scheduled. |
| Admission-only caller | All four CUDA tools using actual public C API | Real parse/admission/getter/failure/free contracts with no model kernels. A racecheck pass here is boundary evidence only. |
| Installed CLI | One exact approved full toy-boat render, original models/prompt/knots/seed/geometry/quantization | Full-process and stage times, cleanup/resources, every decoded frame and MP4-decoded PCM compared with old measured media. It is not a statistical speedup test or a raw-native-PCM oracle rerun. |

The coordinator compiles and runs the registered current `TELA_TESTS` targets. The selected host sanitizer tests cover the modified shared arena boundary, current option parsing/capability refusal, persisted request reader, new upstream ControlNet schema, and the unchanged concurrency/resource owners most exposed by recompilation. No new C++ synchronization implementation requires a fresh full-concurrency redesign.

## Changed-boundary assertions

`native/tests/volta/pipeline.cpp:117–138` uses real request serialization and the public API. A valid 96-float control tensor must be refused with the specific unsupported-features error before any block, preview, completion, or result publication. Removing it permits the existing cancellation test and successful retry, with two previews, 100 block events, no codec events, and exactly 96 output floats. A later failed ControlNet setting must preserve all saved engine-owned latent values. This is stronger than a no-crash assertion and avoids rerunning full native generation solely for output ownership.

The same test checks model-only, media-only, combined control options, and disabled defaults. The separate admission-only harness checks the exact canonical unsupported-capability error for model-only and media-only cases; a failure for a missing media file is not accepted as equivalent early capability rejection. Getter tests initialize sentinels and check data/count/rank/all dimensions are cleared, including null optional output pointers and invalid required pointers. Existing bad geometry, caps, wrong codec schema, failed configuration, free, and retry assertions remain real production-code calls.

## Minimal meaningful mutation plan

Each mutant needs a passing unchanged baseline, a successful compile and link, an identified alternate library actually loaded by the caller, and failure at the expected regression assertion. Compilation failure, linker failure, timeout, missing model, or unrelated driver/tool error is not a killed mutation.

1. **Packed-control admission:** remove only `!request.control_latent.empty() || ` from `pipeline_dense.cpp::check_request`. Run the unchanged `test_volta_pipeline` with its existing `--request-only` arguments. It must fail the `packed ControlNet is refused before sampling or publication` assertion: the mutant would otherwise silently produce an unconditioned captured-request latent. The fixture is small and fixed, and no rendered-quality claim is attached to it.
2. **Canonical option gate wiring:** remove only the generator-path `validate_control(next, primary_spec, true)` immediately before `target->validate` and `resolve_and_validate_upscaler` in `engine.cpp`; keep the standalone-upscaler call intact. Run the unchanged actual `api-admission` harness. It must fail `ControlNet is not supported by SM70` (or its exact capability-error assertion), because the SM70 family parser otherwise carries these new common option fields through configuration. This tests the real canonical call site without duplicating validation inside the dense implementation.

Use ignored alternate objects/libraries so measured source, baseline archives and installed libraries retain their recorded hashes. Read the actual build's compile/link commands. Recompile the affected host source with identical definitions/includes/PIC/standard flags and link a separate `libtela.so`. For the engine mutant replace only its direct object input; for the pipeline mutant either replace its member in a copied archive or place its object before the ordinary non-whole-archive pipeline archive so the old member is not extracted. Verify `ldd` under the mutant `LD_LIBRARY_PATH` selects the exact mutant library and inspect the expected 21 exports. Record full original/mutant source, object, library, executable, command and log hashes. Do not modify kernel flags or numerical tolerances.

These two fresh mutations bridge the only new admission behavior and its shared API integration. Historical 90 plus five mutations keep their original revisions, binary/test identities and original counts. Do not aggregate them into a claim that 97 mutations were freshly run.

## Carryforward and proof limitations

- Existing TE/VAE numerical oracles, full two-repeat memory/resource evidence and prior mutation evidence are historical. The current rename map and normalized source/test identities establish their scope; changed raw source hashes are not described as byte-identical. Source equivalence does not imply binary identity after recompilation.
- The old full-request racecheck ended with exit 9 and remains interrupted. Its partial zero-hazard output is not a pass. Kernel race proof comes from the completed six focused suites; admission and request instrumentation have their own scopes.
- MP4-decoded PCM-f32 is decoded AAC output, including codec padding. It proves exported-media equality, not fresh equality of pre-mux native C API float buffers. Historical raw PCM/oracle evidence and the full installed-CLI media comparison must be labeled separately.
- `--repeat 1` profile data is a fresh one-process cleanup/resource observation. It does not replace the historical same-engine warm repeat-two/host-cap/write proof, whose numerical and lifetime owners remain unchanged after renaming.
- Modern SM86/SM89/SM120 runtime, official golden/canonical assets, full-model CFG1/2 graph, native Windows/MSVC, Nsight/SOL, owner audiovisual acceptance and CLA remain unperformed/pending unless separately completed. Source audit and local passes cannot waive those gates or justify a merge-ready claim.

The table above records the selected design scope and acceptance bars. Completed local results were subsequently reviewed as follows.

## Completed local execution evidence

Reviewed `summary.json`, `runs.json`, `prebuild-runs.json`, `mutations.json`, `abi.json`, the actual CTest and sanitizer logs, and the two remote mutation test/loader logs. The main coordinator records 106 commands and completion. All 125 local files in its log manifest match their recorded SHA256; no unexpected failed command is listed. The separate prebuild coordinator is complete with every command exiting zero. Source manifests bind 1,029 fixed-base and 1,098 candidate files with zero mismatches. A bounded machine-readable review snapshot is retained as `test-rigor-reviewed-results.json`.

| Gate | Observed local result | Scope retained |
|---|---|---|
| Modern Release CPU | Fixed base 68/68, candidate 69/69; zero failures/skips | Whole currently registered CPU suite, not GPU execution. |
| Fresh SM70 default CTest | 8/8, zero failures/skips | Two CPU and six GPU default suites. |
| Host ASan/UBSan/LSan | Eight selected CPU tests per revision, zero failures/skips and zero runtime diagnostics | Leak detection enabled, `LSAN_OPTIONS` empty, no suppression. This is a fresh subset, not a current full-sanitizer matrix pass. |
| Host TSan | Eight selected CPU tests per revision plus all 40 additional stress executions; zero runtime reports | Four selected concurrency/cache/server targets ×5 ×2 revisions. |
| SM70 host ASan/UBSan/LSan | Default eight tests and actual request caller exit zero; no sanitizer diagnostics | Explicit host instrumentation and leak detection, separate from device tools. |
| Focused GPU racecheck/synccheck | 12/12 completed, zero skips/failures; six zero-error synccheck and six zero-error/zero-warning hazard summaries | The six selected production-kernel suites, not full-request race proof. |
| Focused GPU memcheck/initcheck | All 12 completed runs exit zero with zero error summaries | Six suites for each tool; focused memcheck commands enable full device leak checks. |
| Actual request caller | Normal, memcheck, initcheck, synccheck and host-ASan runs exit zero; completed device-tool summaries zero | Includes captured-control rejection, actual 50-block/two-step cancellation/retry, failed-set ownership, getter and free. |
| Admission-only caller | All four tools exit zero with zero summaries | Actual public API; zero model kernels, so its racecheck result remains boundary evidence only. |
| Fresh mutations | 2/2 detected at the intended unchanged real assertions; compile/link exit zero | See exact identities below; historical 90+5 remain separate. |
| New C ABI | Six C11 shared/static consumers agree with fixed base: ABI5, seven struct sizes/alignments, all 104 member offsets; all 21 installed exports match declarations | Linux compiled evidence; Windows macros reviewed as source only. |
| SM70 strict spills | PASS, 200 kernel/architecture entries, zero hot spills, one allowlisted cold record | Same strict tool, no tolerance changes. |
| Modern strict spills | **FAIL** on both revisions: 17 hot and 18 cold; all 35 complete normalized spilling records equal, zero additions/removals | Baseline equality does not turn failure into a pass. Arches 86/89/120/120f compiled. |
| Compiler warnings | Modern Release 2/2, selected host-ASan builds 61/61, selected TSan builds 3/3; normalized record sets equal | These remain zero-warning-gate failures. SM70 Release has zero host warnings; its host-ASan build has 19. No-op later build logs are not used to hide actual prebuild diagnostics. |

The raw focused racecheck script reports `12 passed, 0 skipped, 0 failed`. Its suite-measured interval and the coordinator's larger wall interval are orchestration/timing records, not render-performance evidence. All selected ASan/UBSan/TSan CTest and stress logs were scanned for runtime sanitizer reports, with none found.

Both mutations used alternate libraries while the measured baseline remained intact. Packed-control compile/link succeeded; the unchanged request executable exited 1 with `volta_pipeline FAILED: packed ControlNet is refused before sampling or publication`. Its test log SHA256 is `30e037b5263362eb18a123bf8d7162b19756f0f0fbbd4930e9991d4368f39d25`. Canonical-callsite compile/link succeeded; the unchanged admission executable exited 1 with `api_admission FAIL: ControlNet is not supported by SM70`. Its test log SHA256 is `aaa3f560fe651ba4bda23657964c862682c2599fabcf184fb4ab1234520a3d97`. The auditor read these existing remote logs and confirmed the corresponding `ldd` output points to each exact alternate `mutants/<id>/libtela.so`, matching the mutation manifest. These are intended assertion failures, not compile errors, timeouts or driver failures.

The actual runtime results close the bounded local test-execution items above. Paired latency was pending at the first runtime review; its completed result is reviewed separately below. No new claim of modern GPU execution, official oracle completion, full-model graph parity, native Windows, owner audiovisual acceptance or waived spill/warning gates follows from this review.

## Latency-comparison addendum

The coordinator reports the first fresh installed CLI at `6b3d916` produced identical MP4, all 141 decoded RGB frames, and MP4-decoded PCM against historical `1c02110`; peak VRAM remained 27,454 MiB with zero observed leak. Its process time is 463.6208 seconds versus historical 452.8088 seconds, an observed increase of 10.8120 seconds (2.388%). Encode was 12.230 versus 4.929 seconds, DiT 414.861 versus 413.267 seconds, and decode 34.309 versus 32.302 seconds. Measured reads were 28,114.18 versus 5,260.35 MiB. These are coordinator-reported measurements pending the final log/identity manifest, not independent measurements by this audit seat.

The first run supports output and resource preservation. It does not resolve the requested latency non-degradation check: the historical cache state is uncontrolled, and the recent builds could have changed model-file residency. The larger read count and encode interval document a confound; they do not establish that I/O caused the slowdown or that the implementation has no latency regression.

**Bounded recommendation: one additional paired ordinary installed render, old `1c02110` then new `6b3d916`, is necessary and sufficient as the next measurement step.** This is a focused resolution of an observed comparison problem, not an optimization experiment or a repeat of the full test matrix. Do not start it until all heavy builds and sanitizer runs have finished. Use one shared GPU lock covering the pair's prewarming and renders; use the same profiler script hash, options, process boundary, exact approved inputs and model files, ordinary installed entrypoints, and output validation for both revisions.

Before each process, sequentially read and verify the same exact four model files in the same order. If an already available `fincore`/`mincore` facility permits it, record their resident-page counts immediately before each render. A sequential hash read defines a reproducible cache procedure but alone does not prove that every model page remains cached; if the working set does not fit, describe that limitation rather than call it a fully warm-cache comparison. Also warm the known executable/shared-library/tokenizer/prompt files or explicitly limit the cache-state claim to the four model files. Do not read unrelated private output trees. Do not drop OS caches, install tools, change driver/GPU clocks, alter inference code, or loop until a preferred number appears.

Record both runs' model/source/binary/tool identities, cache procedure/residency, pre-run available memory and GPU state, full process and stage intervals, reads, peak VRAM/RSS, cleanup/leak/orphan checks, and exported-media hashes. Preserve the first measurement in the report; do not replace it with the favorable pair or relabel the historical measurement as fresh. Predeclare the pair's order and disclose that one pair cannot remove order effects or provide a statistical confidence interval.

If the paired measurements support it, the precise conclusion is “no observed slowdown in this matched pair,” alongside the actual delta. Do not infer causality from stage timings, invent a percentage tolerance after seeing the result, or claim proof that all small regressions are absent. If the new revision remains slower or cache conditions cannot be matched, report the remaining latency uncertainty transparently and stop performance experiments. The namespace/API compatibility work can be complete with an explicitly unresolved latency gate; it must not be labeled an all-gates performance pass.

## Completed paired-latency evidence

The single predeclared old-to-new pair is now complete. The auditor read `matched-pair.json` (SHA256 `95a05a9c6feb3a491b7928d7234f5a7c33543ed5d3e954b5540b4b46092d10cd`) and its existing two raw logs and memory reports. Both logs match the receipt: old `988684a63f85c01e2be5a75fba41c25f8dfc80a4452dc5bbefd86b631d585924`, new `78f0db56c4d8968d604eba6999eb1932b9ddd5bbbfe911b02922c76a13901c91`. No further pair, test, render or experiment was launched by this audit.

The measured revisions are historical `1c02110` and candidate `6b3d916`. Before each run, all four exact model files were streamed and SHA256-verified in the same order; `fincore` records show every model page resident immediately afterward. Both measured processes report zero physical read MiB and zero major faults. Known executables, loader/shared libraries, tokenizers, presets and the common prompt/profiler were prewarmed using the same procedure. The one GPU lock covers prewarming and both runs, after completion of the task's builds/sanitizers. Exact render arguments are equal apart from executable and output paths. The shared profiler SHA256 is `7527c377001eba69198c10b96e6094c570a7924fdf6af31564749e0f79d2b187`. The old installed program is bound to its historical build hash with equal `.text` and `.rodata` sections; install RUNPATH changes are not represented as code differences.

| Metric | Fresh old `1c02110` | Fresh new `6b3d916` |
|---|---:|---:|
| Full installed CLI process | 451.4941 s | 451.2675 s |
| Encode | 2.690981298 s | 2.682610513 s |
| DiT | 414.614831007 s | 414.307326043 s |
| Decode | 31.964874680 s | 31.984818316 s |
| Peak PID VRAM | 27,454 MiB | 27,454 MiB |
| Peak RSS | 19,988.21 MiB | 19,988.08 MiB |
| Physical reads | 0 MiB | 0 MiB |
| Measured writes | 4.72 MiB | 7.98 MiB |
| Swap / VRAM leak / orphan processes | 0 / 0 / 0 | 0 / 0 / 0 |

The independently recomputed total delta is −0.2266 seconds (−0.0501889%). **No end-to-end slowdown was observed in this matched pair.** Decode is 0.019943636 seconds longer in the new sample, and measured writes differ as shown; neither is hidden or assigned an unmeasured cause. One ordered pair provides no statistical speedup claim, confidence bound, or proof that every small regression is absent. GPU temperature and host-load observations are recorded and are not claimed identical.

Both paired containers match the first fresh container and historical media byte-for-byte: SHA256 `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`. The earlier complete RGB/decoded-PCM comparison therefore applies to the exact same exported bytes. The initial fresh 463.6208-second run remains separately reported with uncontrolled cache state and its higher read count; the pair neither replaces that observation nor proves its slowdown was caused by I/O. Historical raw-native PCM/oracle evidence keeps its own original identity.

This closes the bounded requested local latency comparison at the stated observation scope. It does not close modern GPU/official-asset/native-Windows gates, waive warnings or spills, or substitute for owner audiovisual acceptance. The receipt explicitly allows zero additional pairs, and no further performance exploration is required.
