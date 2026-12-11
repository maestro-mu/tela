# PR1 extensibility audit

Audit role: `AUDITOR_CODE_EXTENSIBILITY`. Read-only review on 2026-12-11 JST of
the candidate worktree `/home/mune/tela.worktrees/volta-sm70-t2va`, including its
staged and unstaged changes against upstream
`33e2ec1f4055d247b93fad6ae9064147fcc39a1e`. This is a moving-tree review;
the preparation report must bind the final result to the committed candidate.

Read `docs/CODING_STYLE.md` before `AGENTS.md` and the House persona. Inspected
the complete diff file list and numstat, CMake source closures, both registries,
the current engine/Family/ModelSpec/C ABI boundaries, shared extractions,
hardware capability selection, model options and the Dense adapter, and
dependency/license/install paths. No candidate file was edited by this auditor.

## Verdict

**BLOCK at the reviewed snapshot**: the scoped source closure is a reasonable
bounded first implementation, but the candidate still used the nonexistent
`ModelSpec::spatial_divisor` member in two initializers, and its Windows CLI
target had not retained the upstream application manifest. Both are small
integration fixes; neither requires Ref2VA, a new backend framework, or a shared
pipeline rewrite. Several earlier concrete findings were already corrected by
the implementation agent during this audit, as recorded below. Re-check the
final tree and clean builds before treating this verdict as cleared.

## Findings and disposition

1. **Compile blocker, pending at audit snapshot** —
   `native/src/models/h3/pipeline_dense.cpp:130` and `:305` use
   `.spatial_divisor=32`. Latest upstream `engine::ModelSpec` calls that member
   `spatial_multiple`. Replace the field name in both designated initializers.
   This is a current API integration error, not a request to alter the ABI.
   Rule: CODING_STYLE §§2–3, typed boundaries and one owner of metadata.

2. **Windows parity, pending at audit snapshot** —
   `native/cmake/VoltaPipeline.cmake`, `h3-cli` target, omitted the existing
   modern target's `if(MSVC) target_sources(h3-cli PRIVATE
   apps/tela/tela.manifest) endif()`. Preserve that source on the Volta target
   as well. Windows execution/build remains Not run until a Windows
   CUDA12.9/MSVC machine verifies it; source review is not proof of portability.
   Rule: CODING_STYLE §8 and Extensibility cross-platform invariants.

3. **Fixed during audit: honest support metadata** — Both positional
   `ModelSpec` initializers inherited latest upstream's
   `supports_image=true` default, although `check_input()` rejects
   single-frame H3-Image. Doctor and render catalog consume this field.
   Current working tree changes these to designated initializers with
   `.supports_image=false`. Keep the same declaration in `spec()` and `probe()`;
   cover doctor/catalog capability output with the final build.

4. **Fixed during audit: license material in install tree** —
   `VoltaDense.cmake` originally only copied dependency notices under
   `build/notices`; `VoltaPipeline.cmake` did not install them and the top-level
   third-party notice did not list the new dependency. The current tree adds
   fixed revisions and scope to `THIRD_PARTY_NOTICES.txt` and installs Tela's
   LICENSE, the third-party notice and both full BSD license files under
   `share/tela/licenses`. Verify actual install contents in a fresh prefix.

5. **Fixed during audit: install aliases** — The Volta early-return source
   closure bypassed upstream's `libtela.so` / `tela.dll` install aliases.
   The current `VoltaPipeline.cmake` retains the corresponding Unix/Windows
   install block. This is install compatibility, not a changed C ABI layout.

6. **Fixed during audit: partial product with a success message** — An SM70
   configure with neither dependency root formerly succeeded and printed
   “native Dense pipeline” while producing no ordinary `tela`/`libh3`.
   Current `Volta.cmake:28` requires both explicitly supplied pinned roots.
   Keep missing roots and mismatched/dirty roots as configure-time errors.

## Architecture and compatibility assessment

| Stress case | Source-review result | Required proof / limitation |
|---|---|---|
| Existing modern families | Preserved: modern registry still lists H3, SeedVR2 and RelayVSR; Volta registry substitution occurs only in the separate SM70 build | Independent same-toolchain upstream/candidate build, CPU suites and actual modern GPU A/B |
| New model family | No new model family API, C ABI option, or family-specific branch in the generic engine is introduced; SM70 registry intentionally contains only supported H3 | Maintainer review of the separate registry/source closure |
| New sampler/quant | Existing parser reused; limited adapter rejects unsupported major modes instead of adding another sampler/quant framework | Unhappy-path tests; do not imply that W4A16/Spark/CFG2 work |
| Feature composition | Bounded T2VA adapter, not orthogonal support for every modern feature | Ref2VA/I2V/FL2VA/LoRA/etc. remain outside PR1; explicit rejection is required |
| C ABI stability | Header diff only expands a comment's quant labels; `H3_ABI_VERSION=5`, structures and signatures are unchanged | Export comparison and real C consumer against the final shared library |
| Rule of Two | Qwen configuration, tokenizer discovery, schedule creation, normalization and VAE tiling/blending are extracted to existing owners for real second callers | Verify extracted modern bodies/defaults, not merely API declarations |
| Runtime hardware selection | Runtime `gpu::Facts` checks determine support; CMake describes the compiled source closure rather than GPU model-specific host branches | SM70 actual execution, legal modern architecture builds and unsupported-hardware errors |
| Windows | No new `_WIN32` OS branches found in the new inference sources; existing core resource/I/O owners are used | Manifest fix plus Windows CUDA12.9/MSVC build, UTF8 path and C ABI tests still required |

The small alternate registry implements exactly the current `Family` dispatch
entry points and unsupported quantization/RefMod errors. The separate adapter
reuses the normal generic engine, C API, CLI, cancellation, output ownership and
media path. Replacing it with a speculative backend hierarchy would enlarge
PR1 without proving more supported behavior. The source closure is nevertheless
a review point: the current global build selects one H3 implementation; this
does not provide a single fat binary serving both SM70 and modern GPUs.

## Dependency audit evidence

Read the actual preexisting source roots on sweet without modifying them.
Both tracked status and `git ls-files --others --exclude-standard` were empty:

- 1CatAI/1Cat-vLLM: `d02a050666497ba88c9c048f656f46ae544fc170`.
- NVIDIA CUTLASS: `da5e086dab31d63815acafdac9a9c5893b1c69e2`.

The 1Cat subtree LICENSE is BSD-3-Clause, copyright 2025 D.Skryabin.
`kernel/h3/default_fmha.h`, `fmha.h` and `prefetch_mma.h` additionally carry
NVIDIA BSD-3-Clause notices. CUTLASS LICENSE.txt is BSD-3-Clause with a separately
licensed CuTeDSL directory; the consumed C++ headers do not use that directory.

Historical `tela-phase3b2/build-final` Ninja dependencies for
`CMakeFiles/h3_volta.dir/src/kernels/attn/compat/leaf.cu.o` identify exactly those
three 1Cat headers plus CUTLASS `include/` and
`examples/41_fused_multi_head_attention/`. No tlsneo, Python/CuTeDSL, Torch,
or ATen path appeared in that object closure. This is supporting historical
evidence only. Repeat `ninja -C <candidate-build> -t deps <object>` on the fresh
candidate; retain relative header names and hashes in the bounded manifest.
No source-available tlsneo file was copied by this auditor.

CMake validates the pinned HEAD and tracked cleanliness but does not itself
reject untracked header shadowing. The actual audited roots were clean. For
reproducible builds keep clean-root checks and audit the compiled dependency
closure, rather than assuming a matching HEAD alone proves it.

## Verification performed by this auditor

- `python3 scripts/style_scan.py . --include-tests --strict`: exit 0; zero dirty
  files, existing duplicate/helper report retained. A clean style scanner is
  not a C++ compiler and did not detect the bad designated member name.
- `python3 scripts/perf_lint.py --strict`: exit 0, zero violations.
- Actual source/license/root status inspection and historical Ninja dependency
  inspection described above.

This auditor did not run a GPU test, build, install, render, sanitizer, modern
GPU benchmark, or Windows test. Those results must come from the primary
agent's fresh-run artifacts, and may not be inferred from this review.


## Late upstream advance — compatibility addendum

This is a bounded read-only compatibility assessment, **not a rebase, a merge, or a new build/runtime validation**. The task-start fixed base remains `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`; the submitted candidate remains `189712f14fedaab8d420d2f9d85641d167103660`. Its measured native/scripts bytes and the fixed-base source approval above remain unchanged. **Latest upstream is not validated, and the candidate is not fully merge-ready.**

Latest observed upstream is `d8f1785f81b0cfaa34056107552168c5566c66bc`, tree `632757c64515f9c97e5f1ff094f9f022875a6c6e`. Two commits follow the fixed base, but only the second contributes net source changes:

| Commit | Actual delta from the fixed base |
|---|---|
| `b96b9b5fb209040c171694e03d65118b8a8bf193` — preset/LoRA replay fix | **0 files**: its tree and `33e2ec1`'s tree are exactly equal, both `7e261f766ced2804cae32adf6da1f1afc8041f88`. The auto-preset boundary events, universal same-file LoRA deduplication and active-preset metadata described by its commit message already exist in the fixed base and candidate. |
| `d8f1785f81b0cfaa34056107552168c5566c66bc` — latent upscaler/SelfLift | Net **39 files, +3663/-241**: adds the latent-upscaler model/staged render path, latent-only/stop/resume controls, audio-latent output API, related CMake/kernel/CLI/tests. |

CONTRIBUTING, AGENTS, CODING_STYLE, PERF_ENGINEERING and the PR template have no delta across this advance. The commit message alone was not treated as proof that another preset fix had to be ported.

### Exact merge probe and limits

The auditor ran:

```bash
git merge-tree --write-tree --name-only 189712f14fedaab8d420d2f9d85641d167103660 d8f1785f81b0cfaa34056107552168c5566c66bc
```

It returned **exit 1** and exactly these textual conflicts:

1. `native/src/models/h3/options.h`.
2. `native/src/models/h3/pipeline.cpp`.

The candidate working tree and branch refs were not changed. All other reported auto-merges are only a textual result, not evidence that the combined code builds or behaves correctly. In particular, option parsing, CLI latent-output behavior and the additive C API require semantic integration even where Git reports no conflict.

### Minimum future compatibility work

These are follow-up requirements, **not extra PR1 features being implemented now**:

1. Prepare a separate updated candidate from the newly chosen upstream base; preserve the saved implementation branches and this measured submission point. Resolve the two conflicts by retaining both upstream's latent-upscaler declarations/modern guard and PR1's explicit FP16 precision/schedule extraction. Keep current modern behavior and its new CMake/tests intact; do not add the modern upscaler kernels to the SM70 source closure.
2. Extend the existing single SM70 admission boundary to reject an **active `latent-upscaler`**, **`stop-after-step > 0`**, **`resume-step > 0`** and **`decode=off`** before expensive loading/encoding. Defaults/inactive values remain allowed. Reject a nonzero packed-request `stop_after_step` where that field can reach the adapter. Upstream's new parser must not make the restricted backend silently ignore these requests. Add production-path regressions proving rejection and unchanged T2VA output; do not implement SelfLift/upscaling/resume as part of this compatibility fix.
3. Preserve the existing auto-preset replay boundary events, LoRA same-file resolution/deduplication and active-preset reporting. They are already present at the fixed base, so no separate cherry-pick of the tree-equivalent `b96b9b5` is required.
4. Preserve the new additive `h3_get_audio_latent` API when updating the generic engine/C API. The public **ABI version remains 5**, and function declarations increase **20 → 21**. The new `RenderResult` audio-latent fields and ownership/normalization/reset semantics must be respected. Rebuild both libraries, compare actual exports against the new upstream baseline (expected **21** `h3_*` API exports), and update the C consumer/API tests. Do not reuse the old “20 exports preserved” result as proof against the newer API.
5. Build/test the actual combined revision: independent updated-upstream and updated-candidate modern/SM70 builds, CPU/L0 and affected new upstream tests, strict lint/spill/sanitizer gates, C ABI/install/UTF8 checks, and supported canonical/lifecycle/memory/quality gates with exact new base/head IDs. The new generic GN/3D-conv, geometry/pack and CLI changes require this rebuild even though restricted SM70 rejects the new feature. Repeat changed supported-workload proof and keep unavailable mandatory modern/Windows/official-asset checks open.

No latest-upstream build, render, benchmark, export measurement or conflict resolution was performed in this addendum. Existing candidate results remain valid only for their recorded fixed-base source; they do not close the integration work above. `upstream-advance.json` stores the bounded identities and probe result.


## Final test-only follow-up — `55bb9b5`

**Fixed-base production source/packaging approval remains APPROVE.** The initcheck finding required a real test correction; no sanitizer success is inferred from source inspection. The parent is rerunning the affected Release/ASAN/component/memory/race/initcheck gates. Their actual completed evidence, including any remaining failures, must determine gate status.

The final candidate is `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`, whole tree `1af75253dc973e5b1a7e26bd0d34dd98d6e286fa`, native tree `513a54df9d3ddd07759185994ccbe92657ebdb6f`. The binary diff against `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` has SHA256 `3040e723784b8fc26f4fb58927d44e8920c4863526a7b0073dae1ba88d38e3d7`. Its size remains **106 files, +8943/-816, net +8127**. This fourth commit changes exactly one test line relative to `189712f`; it does not rewrite the preceding three logical commits.

| Delta file | Verdict | Final SHA256 | Review |
|---|---|---|---|
| native/tests/volta/component.cpp | CLEAN after correction; GPU revalidation pending | `899b701e0da6ce457cf3a7cb04395941b42cfe1d90fa90d4fb372cb6208e4c16` | Line 81 allocates exactly the output span declared at line 182; removes the fixture-only two-thirds padding previously copied to the host. |

### Padding proof and all-caller review

The auditor reviewed `Fixture`, its `upload()`, `Device::download()`, `component_oracle.h::layout()`, and **every output use in component.cpp**, including normal/negative/numeric-policy cases, graph poison/replay, BF16/FP16 outputs and the alias-rejection case.

For positive Q, both admitted output layouts have batch stride `Q*H*Dv`. Kind 0 has row/head strides `H*Dv, Dv`; kind 1 has `Dv, Q*Dv`. Both have maximum valid index `B*Q*H*Dv-1`; input-only padded kinds 2/3 are mapped to output kind 0. Output upload only binds the base pointer and adds no offset. The negative test's sole replacement output aliases the input and is required to be rejected before launch; it does not consume the removed allocation. Empty-query downloads use count zero. The minimum Arena allocation does not increase the logical download count.

Previously, `Device::download()` copied all `3*B*Q*H*Dv` allocated elements, while kernels were only asked to write the first logical third. The parent's reported initcheck offset **17408 of 52224 bytes** is exactly that logical boundary. This source inspection supports the test-padding diagnosis; it is not a replacement for examining the rerun's device diagnostics.

The correction adds **no initialization of first-run output**. Therefore initcheck can still expose any unwritten logical output. Existing graph poison/comparisons now operate on the declared logical extent. The real sanitizer run is the general regression gate; a second test that merely asserts the allocation expression would not add meaningful coverage.

### Exact retained production identity and coverage

The auditor independently ran:

```bash
git diff --exit-code f0a96dd0db002b396234f011c3c82c7bb6d3484a 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3 -- native/src native/apps native/cmake native/include native/CMakeLists.txt native/tests/cpu scripts
git diff --check 33e2ec1f4055d247b93fad6ae9064147fcc39a1e 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3
```

Both exited zero. Thus **production/CMake/public headers, modern CPU tests and scripts retain exact measured-source bytes**; the complete native subtree no longer equals the old measured tree because this one test changed. Hardware evidence for the prior test binary must not be represented as a run of the corrected test. The existing 106/106 coverage remains complete by replacing only the component.cpp hash/verdict with the row above; no new path or LOC category was introduced.

The auditor also repeated the read-only merge-tree probe using final `55bb9b5` against latest observed `d8f1785`: exit 1, exactly `native/src/models/h3/options.h` and `native/src/models/h3/pipeline.cpp` conflict. The preceding compatibility requirements are unchanged. `b96b9b5` remains exactly tree-equal to the fixed base; **only d8 contributes new net source**. No latest-upstream integration/build/runtime validation was performed. **Final fixed-base source approval does not mean latest-upstream compatibility or full merge readiness.**
