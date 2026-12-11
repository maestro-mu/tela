# API migration maintainability audit

Scope: fixed upstream `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` into the submission candidate whose previous head is `1c02110bad18a7e6bd49c61b697b4c7642a7779b`. This audit covers migration changes and the affected production callers. It does not repeat the historical numerical investigation or waive any hardware gate.

Read first: fixed candidate `docs/CODING_STYLE.md`, `docs/PERF_ENGINEERING.md`, `docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md`, task specification, C API declarations/implementation, engine state transitions, dense pipeline, tokenizer resolver, resource owners, and real C API tests.

## Preliminary findings while merge is in progress

1. `native/src/models/h3/pipeline_dense.cpp::check_request`: upstream adds persisted `Request::control_latent` and a schedule. The shared request reader accepts a correctly shaped control tensor, but the old dense admission test does not reject it and the dense sampler ignores it. This would silently turn a conditioned request into unconditioned generation, contrary to Coding Style sections 1 and 6. Add the new tensor to the existing unsupported-features refusal and a real persisted-request test proving refusal before block execution, then successful retry without that tensor. No sampling or numerical change is needed.
2. The shared `engine::validate_control` is already the canonical option refusal. `Family::probe` and `DensePipeline::spec` retain `supports_controlnet=false`, and `engine::detail::set` calls validation before `Family::validate` and configure. Do not duplicate this guard. Test `controlnet`, `control`, and their combination against the public API; test explicit disabled defaults remain valid.
3. The request-only test produces a small successful latent after cancellation/retry and can cheaply bridge failed-set ownership by snapshotting its 96 floats, attempting unsupported `tela_set`, and checking the old result remains readable before free. Its existing full-video branch has the ownership assertion, but that branch need not be rerun solely to bridge a public-symbol migration.
4. `codecs.cpp`'s merge conflict reintroduces the old private tokenizer finder next to the extracted canonical `tokenizer_path.cpp` owner. The extracted finder is identical to fixed upstream after root-namespace and `TELA_ASSETS_DIR` normalization. Preserve one owner shared by modern and SM70 builds; do not retain both definitions.

## Ownership trace

- C API functions stay an exception-catching boundary; `guarded` stores failures and prevents exceptions crossing C. `tela_get_audio_latent` clears every optional output on an empty result, allows null optional output pointers, and rejects null required engine/data pointers.
- `engine::detail::set` validates and stages options before the same-family pipeline configure. Dense configure stages a new encoder, tokenizer, and GPU-name string before moving them into live state. A failed checked configuration leaves the old pipeline and result alive. Resource-owning object construction unwinds local unique pointers.
- `engine::detail::render` clears the caller output before executing the pipeline. Result vectors remain local until successful return and are moved into `last_result`; failures publish no partial caller result. The cancellation reset guard detaches the flag and clears it during exception unwinding. The dense pipeline checks cancellation during queued block work, after decode, and before final publication.
- `free_vram` selects the engine device, synchronizes around release, and clears `last_result`. Engine destruction releases the pipeline, drains teardown work, destroys the stream, and uses existing move-only owners. This migration must preserve this ordering.
- A captured request bypasses encode/decode, so its successful retry proves actual model-step cancellation and latent ownership, not full text/video/audio decode. Full CLI generation and historical two-repeat resource evidence have separate scopes.

## Evidence discipline

Old raw source hashes will differ under renaming. Carryover requires the original revision, binary/test/environment identities, and explicit normalized comparison using the upstream-derived identifier map. The old full-request racecheck exit 9 remains interrupted and cannot support a pass. New focused kernel checks and the actual changed API boundary receive separate completed runs. Historical TE/VAE oracles and repeat-two memory results remain historical measurements.

## Final source verdict

**PASS** for the bounded migration at `6b3d9166bce353e1746ba210826c9a701accc5b6` (tree `8b6cce6b9647501f5bb6ae23fccfa06e53d718bc`). The normal merge has parents `1c02110bad18a7e6bd49c61b697b4c7642a7779b` and fixed `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`. All four initial issues are resolved. No additional lifetime, atomicity, or concurrency defect was found in the migration. This verdict covers source, not completion of hardware or runtime merge gates.

### Resolved findings

- `pipeline_dense.cpp:95` refuses nonempty packed `control_latent` at the existing admission boundary. `pipeline.cpp:117–124` writes a real, valid-size captured control tensor, requires the exact unsupported-features error with zero blocks/previews/completion, clears it, and retries the same persisted request. The refusal changes admission only; sampling equations, memory planning, layouts, launch shapes, and rounding remain unchanged.
- `pipeline.cpp:187–198` exercises control model alone, control media alone, their combination, and disabled defaults using the actual public C API. Production option refusal remains solely in upstream `engine::validate_control`; dense `ModelSpec` keeps its unsupported default.
- `pipeline.cpp:125–138` exercises real final-X0 cancellation, success on retry, and failed-control-set preservation of the engine-owned 96-float latent. The test uses the small existing safety fixture and does not pretend to prove full text/decode behavior.
- The tokenizer extraction is one canonical `tela::engine::find_tokenizer` definition. Modern `codecs.cpp` removes its private duplicate, both closures compile `tokenizer_path.cpp`, and `TELA_ASSETS_DIR` is consistent.
- The initially overbroad qualifier transformation was corrected. `models::h3::` and family `"h3"` survive, while the root and public C names use `tela`. The final source has no `models::tela` or old root namespace in these owners.

### Independent identity checks

The auditor computed `maintainability-normalized-identity.json` and `maintainability-nonmechanical.patch` by reading Git blobs from the old candidate and final merge, using the upstream-derived identifier map with root-only qualifier matching. No source files were edited and no test or build was launched by this seat.

Of 14 selected ownership/compute owners, 12 are byte-equal after the explicit rename. They include `Arena`, `Ring`, pointer checks, CUDA RAII, trajectory, dense forward, FP16 video decoder, FP32 encoder, tokenizer, `c_api.cpp`, and `engine_internal.h`. The complete `DensePipeline` class and family registration are also byte-equal after the rename. Its sole nonmechanical file delta is the early packed-control refusal. `engine.cpp` differs from old normalized source only by the two upstream `validate_control` calls before configure; against fixed upstream it retains only the previously reviewed include and quantization capability check. The new C API implementation and internal engine owner equal the fixed base exactly. The public header differs from fixed base only in its descriptive list of supported quantization labels, without declarations or layout changes.

An upstream `Options`/`Request` now has ControlNet fields, but the normal SM70 path leaves them empty and rejects active values. This is an internal type update, not a new precision mode or residency policy. Runtime proof remains necessary for the compiled renamed objects.

### Maintainability matrix

| Concern | Source result | Reason / runtime boundary |
|---|---|---|
| Single source of truth | PASS | Canonical shared option capability check; one tokenizer resolver; root namespace and model family kept distinct. |
| Atomic state and RAII | PASS | Dense staging and complete pipeline lifecycle normalized-equal; no changes to Arena/Ring/decoder/encoder ownership. |
| Fail-fast and boundaries | PASS | New packed ControlNet rejected before sampling; option-level validation precedes configuration; C getter/reset contracts preserved. |
| Concurrency and CUDA safety | PASS | Cancellation atomic order and unwind guard preserved; no new shared mutable state, streams, events, or thread access policy. |
| Debuggability | PASS | Real C API retains guarded exception reporting; exact rejection reason asserted; existing telemetry preserved. |
| Durable production tests | PASS (source) | Real persisted request and public API assertions added for the changed failure class; execution and mutation results remain separate. |

### Required runtime evidence, not inferred from this review

Execute the renamed real request caller for active/disabled ControlNet options, captured-control refusal, queued cancellation, retry, failed-set ownership, empty audio latent and free. Mutate away the new refusal once and require the new assertion to fail. Run the scoped CPU/GPU sanitizer and spill/build/ABI checks specified by the task and verify a fresh installed CLI video against the old measured candidate. Exact normalized source identity supports retaining historical two-repeat resource and numerical oracle evidence with its original identities, but does not turn them into fresh measurements. Modern GPU hardware, official assets, native Windows, full-model graph/oracle and owner audiovisual acceptance remain explicit pending gates unless independently completed.
