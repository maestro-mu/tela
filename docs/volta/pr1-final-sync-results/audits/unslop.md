# BIG_CHIEF_UNSLOP — final PR1 synchronization audit

**APPROVE the bounded synchronization source and submission packaging: the 106-file implementation diff is justified, with 0 further cuttable LOC (0.00%); merge readiness remains REQUEST_CHANGES until the explicitly open verification gates are closed.**

This is a read-only source audit. It supports an owner decision about an explicitly incomplete Draft; it does not waive CONTRIBUTING's applicable pre-PR gates and does not attest to runtime work performed by another agent.

## Identity and complete coverage

- Reviewed at: 2026-12-11T10:17:49.972266+09:00 (JST).
- Fixed new upstream: `78240f65a14f3ca046b8333a3e483870b4f462c7`.
- Old validated candidate: `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`.
- Old fixed base: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
- Reviewed candidate: `1c02110bad18a7e6bd49c61b697b4c7642a7779b`.
- Candidate whole tree: `8b5ea3227b7af38ea24efc7a4286ddf2805da222`.
- Native tree: `76abba1e99bd5d8647e20502e5ae2803c9e45e22`.
- Scripts tree: `2dc48815424e89ebe2377ea6b89e2009521d596e`.
- Binary diff SHA256 against fixed new upstream: `30f4eff1ca1e47dbf489983624db91b545880f5434d681c5b45d2d3869cec502`.
- Checkout was clean at identity capture. The auditor did not fetch, change refs, edit production sources, build targets, run GPU work, or post externally.
- Read CODING_STYLE first, then the current PERF_ENGINEERING, AGENTS and BIG_CHIEF_UNSLOP instructions. Earlier Simplicity inspection covers the same merged owning paths; the final one-line cancellation follow-up was separately read in context.

Every one of the 106 submitted paths is accounted for below with a current full content hash and concrete verdict. This is a bounded re-audit using prior completed source evidence, as required by the final-sync task, rather than claiming that unchanged files received a new implementation review or runtime run. The evidence chain is:

1. The accepted prior full audit at `docs/volta/pr1-results/audits/unslop.md`, including its 106-path packaging and `55bb9b5` fixture-correction addenda, supplies the source findings and owning-call review for the old candidate. That report is retained unchanged; its SHA256 is `92333a2973f7a7e3a4ba1b3df762f62f3c462a2c76fbde21e7e2199e1ea89898`.
2. **92/106 current file blobs exactly match the old candidate**, independently verified using `git show` bytes. Their source-specific verdicts carry over directly; per-file notes and identities are retained below.
3. **11/106 files overlap the upstream update.** Each was read in its merged owning context. The PR's added/deleted lines are exactly equal to its prior patch after stripping only diff/hunk headers from `--unified=0` output. The merge preserves upstream changes while retaining the previously reviewed contribution.
4. **3/106 files have intentionally changed PR patches:** `docs/SM70.md`, `pipeline_dense.cpp`, and the Volta pipeline integration test. These were read in full delta context, including the final getter assertion immediately after cancelled diagnostic rendering.
5. **All 60 upstream-only changed files are byte-identical to fixed upstream.** None is accidentally dropped, overwritten, or changed by the submission. The 71-path upstream inventory is therefore covered by those 60 exact files plus the 11 explicit overlap reviews. Their runtime correctness remains upstream baseline plus fresh integration evidence, not an inferred pass from byte equality.

The comparison algorithm operated on complete local Git inventories; it used no GitHub compare pagination or filename cap.

## LOC breakdown

Counts are Git diff lines against the new fixed base. Categories are disjoint: model-owned `kernels/` files count as Production kernels; seven explicit schema/checkpoint/configuration/weight owners count as Loaders; tests include the racecheck shell harness regression. Generic core/engine/GPU/public headers and CMake count as Wiring. Remaining model/NN/plan/app files count as Models. This category policy is stated here because the earlier audit grouped plan extraction under Wiring.

| Category | Files | + | - | Net | % of + |
|---|---:|---:|---:|---:|---:|
| Production kernels | 21 | 1995 | 37 | 1958 | 22.22% |
| Models / nn / apps | 40 | 2933 | 495 | 2438 | 32.67% |
| Loaders/exporters | 7 | 354 | 257 | 97 | 3.94% |
| Wiring/core/CMake | 17 | 549 | 7 | 542 | 6.11% |
| Tests | 18 | 3009 | 20 | 2989 | 33.52% |
| Docs/CI | 3 | 138 | 0 | 138 | 1.54% |
| **Total** | **106** | **8978** | **816** | **8162** | **100.00%** |

The old submission was +8943/-816; the updated PR is +8978/-816. Net synchronization-specific growth is **35 lines**: 2 guard lines, 27 net API-test lines, and 6 support-document lines. The imported upstream feature implementation is part of the base and is not counted as a new SM70 feature contribution.

## Line-numbered structural and bug assessment

No unresolved, reproducible source defect was found in this synchronization. The following are the concrete checked boundaries; they are not invented violations.

| Location at reviewed head | Rule / failure class checked | Result and root-cause treatment | Required cut / replacement |
|---|---|---|---|
| `native/src/models/h3/options.h:110` and `options.cpp:743` | §1.6 canonical helper ownership; duplicate default schedules after merge | CLEAN: both modern and SM70 use the single shared schedule definition. The upstream parser declaration remains separate and available. No duplicate anonymous implementation survived. | 0; retain current owner. |
| `native/src/models/h3/pipeline.cpp:163` and `:880` | §1.7/§6 admission and side effects; losing one side of the conflict | CLEAN: upstream resolver has `emit_log`; validation resolves silently; native-only FP16 refusal and upstream upscaler guards both remain before loading. Modern upscale handoff/decode/audio-latent behavior is retained. | 0; retain both checks and current signature. |
| `native/src/models/h3/pipeline_dense.cpp:29` | §1.3/§6 explicit unsupported features; silently ignoring new base options | CLEAN: the single cold boundary rejects latent upscaling, stop/resume and decode suppression before model/codec loading. It adds neither a backend feature nor per-step policy branches. | 0; retain the early guard. |
| `native/tests/volta/pipeline.cpp:60`, `:120`, `:173` | §6 actual production API tests, cancellation ownership and semantic coverage | CLEAN: getter verifies all empty outputs and nullable optional pointers; real `h3_set` covers unsupported modes and supported defaults. The final line 120 adds the missing immediate post-cancel observation, before retry can overwrite state. | 0; retain the general invariant helper and assertions. |
| `native/CMakeLists.txt:160`, `native/cmake/VoltaPipeline.cmake:2` | §2/§3 isolated source closure; importing modern-only upscaler ISA into SM70 | CLEAN: early SM70 return and explicit existing SM70 source list are retained. Upstream modern upscaler targets and CPU/L0/L1 test registrations remain in the modern branch. | 0; no new framework/split. |
| `scripts/racecheck.sh:85` | §6/§7 complete sanitizer gate; dropping added upstream coverage | CLEAN: modern latent-upscaler test remains before the previous isolated six-test Volta substitution. Missing binaries still fail; regression passes in this audit. | 0; retain fixed suite selection. |
| `docs/SM70.md:69` and `:79` | §7 honest scope and packaging | CLEAN: new unsupported flags and documented getter empty-result behavior are explicit. No new full-model quality, speedup, Windows or canonical-gate claim is introduced. | 0; retain precise scope. |

All W8A16/W16A16 math, attention prepare/leaf/component paths, FP32 state math, trajectory, native TE and native video/audio decoder computational owners are unchanged from the accepted candidate. Their established component/oracle evidence may be inherited only with original measured identities. Shared packing/geometry and generic API changes require the fresh integration evidence being produced by the primary agent. A new binary is not automatically identical to an old binary just because its math source is unchanged.

## Before / after LOC target

| Item | Before synchronization | Reviewed final state | Required target |
|---|---:|---:|---|
| Submitted files | 106 | 106 | Keep scope bounded. |
| Added / deleted lines | +8943/-816 | +8978/-816 | Current size justified. |
| Net contribution | +8127 | +8162 | No speculative cuts. |
| Sync-specific production guard | absent | 2 lines | Retain explicit early refusal. |
| Sync-specific API regression growth | absent | +27 net lines | Retain semantic/cancel/free coverage. |
| Sync-specific support clarification | absent | 6 lines | Retain supported/unsupported contract. |
| Additional cuttable LOC | — | 0 (0.00%) | Fix demonstrated defects only. |

## Verification and open proof

| Check | This auditor's result |
|---|---|
| `python3 scripts/style_scan.py . --include-tests --strict` | PASS, exit 0; no dirty files. Existing informational clone output is not claimed as zero informational duplicates. |
| `python3 scripts/perf_lint.py --strict` | PASS, exit 0; 0 violations. |
| `git diff --check` | PASS, exit 0. |
| `python3 scripts/test_racecheck.py` | PASS, one actual shell regression checking incomplete/full suites. No GPU sanitizer is impersonated as hardware proof. |
| 106-path content inventory / old-new PR patch comparison / 60 upstream-only byte checks | PASS, complete local Git inventories, recorded current hashes below. |
| Fresh Release builds, CPU CTests, spill/warning/WSL baseline comparison | Not executed by this auditor; use completed primary-agent artifacts with new base/head identities. |
| SM70 fresh render, decoded old/new equality, stage/memory/cleanup, affected API sanitizers and mutation | Not executed by this auditor; source approval does not supply these passes. |
| Actual SM86/SM89/SM120 runtime, canonical/goldens, full-model CFG1/CFG2 graphs, native Windows and human audiovisual review | Existing environment/asset gaps remain explicit unless independently closed by completed evidence. No waiver or fabricated pass. |

The prior fixture-padding issue is already corrected in `55bb9b5`; the final component test blob remains unchanged and its old verdict carries over. Upstream hot spills, host warnings and WSL LSan failures must be remeasured against the new baseline. This audit does not assert the old numeric counts still hold. The overall merge verdict remains REQUEST_CHANGES while mandatory missing/failing gates persist, even if all locally available integration checks pass. Draft posting remains an owner decision; no PR, comment, CLA signature or media upload was performed.

## Complete 106/106 file verdict table

`CLEAN` means no unresolved source-specific defect established at the reviewed head. It does not mark an associated runtime/quality/portability gate as passed. Identity evidence is **same blob** (carried source review), **merged owner** (retained PR patch plus upstream integration read), or **fresh delta** (new synchronization contribution read). All hashes are full SHA256 of committed file content. Prior unchanged notes are retained for specific ownership/caller reasoning.

| File | Verdict | Identity evidence | SHA256 | Concrete note |
|---|---|---|---|---|
| `README.md` | CLEAN | same blob | `70d80f1367728e071c279521ba0e4f545cc0250b4d682aa3fe6837a006587b40` | Adds a discoverable relative link to the separate SM70 requirements/support document, without altering modern build instructions. |
| `THIRD_PARTY_NOTICES.txt` | CLEAN | same blob | `8912e67bb6e6a9d30bbb4e390c611842a031849a6eac25c7e34a219452363800` | Pinned BSD header scope and installed license paths; no weights bundled. |
| `docs/SM70.md` | CLEAN | fresh delta | `ca1d1b9017fb5bd8fa82901a7b6c40f04569b194c8a0f1c38a11ef16417cbe0b` | Reviewed +6-line support/API clarification: rejects new latent upscale/stop/resume/decode flags; documents the existing getter empty-result contract, with no new inference feature. |
| `native/CMakeLists.txt` | CLEAN | merged owner | `ddd2e0aeac6a4cefe96deda11c8bf305f215e855a3d84e49922cec0e91f4d59d` | Retains prior isolated SM70 closure and all upstream modern upscaler targets/tests; original PR added/deleted lines match old candidate. |
| `native/apps/tela/doctor.h` | CLEAN | merged owner | `2b153a0b6f3060c91dbf057d1517541db06461af53b280d32d6b21fb4819ccf9` | Prior capability admission composes with upstream expanded doctor fields and reporting; original PR patch retained. |
| `native/apps/volta/codecs.cpp` | CLEAN | same blob | `1815c9dcd13f114225718c95f593401f89b96f77981975519b964c3b59316c09` | Bounded latent/schema checks and explicit diagnostic output; device 0 diagnostic. |
| `native/apps/volta/text.cpp` | CLEAN | same blob | `32e6b62b64f2c454ac76aed4507de91f5fc0305896ca29f026557dfb3d2e7a1f` | Native token/TE diagnostic; no runtime Python dependency. |
| `native/apps/volta/trajectory.cpp` | CLEAN | same blob | `090642585b3f2d35d1473166b35e29c13c3547a138cf44c945055ba0dd8f4ef7` | Explicit diagnostic parameters and timing scope; no automatic fixture download. |
| `native/cmake/Volta.cmake` | CLEAN | same blob | `741ca34ec8160c06c6be72e252bfbc8a4c97e2405faf98bc05f03fc84c80f27f` | Full SM70 target closure; both pinned roots required; explicit tests. |
| `native/cmake/VoltaDense.cmake` | CLEAN | same blob | `cfc00f274174f8bea69150fd108a0a412d69f85a3e9e5cba87f8e8c66f4e7ce4` | Pinned HEAD/clean checks, isolated include roots and copied BSD texts. |
| `native/cmake/VoltaPipeline.cmake` | CLEAN | same blob | `2e4e66615f45e65963847a0991743b32466a65e495c1a153a0e3b3d655d38b58` | Normal CLI/shared engine; manifest, aliases and full licenses installed. |
| `native/include/h3/engine.h` | CLEAN | merged owner | `565d5d7df7b5c99729218d7eb38544d1782f6b1c2c78f09f870f1a4e937d0517` | Only PR-specific quant-label comment differs from new base; upstream additive h3_get_audio_latent remains unchanged with ABI layout retained. |
| `native/src/core/arena.h` | CLEAN | same blob | `975a122383fa8b96398e6c32729f79578e32a3d00d3e565895696e2c2e031184` | Slots moved to canonical owner with overflow and atomic-allocation guards. |
| `native/src/core/check.h` | CLEAN | same blob | `611066f0a3af8314537f651435d07c0c4214ef4991484391cf9edb1c281adb76` | One checked device-pointer ownership primitive. |
| `native/src/core/ring.cpp` | CLEAN | same blob | `e0b6213e0abc4411bc067a2fddf6410bb70ec473ed46710aa3ca50b0c4a51920` | Optional trace events preserve upload/FIFO ownership; absent traces stay empty. |
| `native/src/core/ring.h` | CLEAN | same blob | `3c961dd4149287f725d78f4a1bef0dc0af962800104282a4bddf5e59b0d99552` | Non-owning trace spans have explicit constructor extent contract. |
| `native/src/engine/banner.cpp` | CLEAN | same blob | `560eaafa7a8072078c7277f496216264c235872e6e7e99dae1027cd14dec8885` | FP32/A16 label derived from profile state. |
| `native/src/engine/engine.cpp` | CLEAN | merged owner | `f16f299858e01693919856b658357b0a9a5ad89669cedc0127b31c4a09002e35` | Prior compiled-backend quantization guard retained; upstream preset/logging/telemetry/audio-latent reset changes preserved. |
| `native/src/engine/registry_dense.cpp` | CLEAN | same blob | `001e7ef453fb8b00197ae598667ad758b07ca9b331605d9c7891e7429dcb1d1e` | Small build-selected registry with unsupported operation errors. |
| `native/src/gpu/capability.cpp` | CLEAN | same blob | `d590f6c9cc89c022f22d0545ad1c0ded58ae2307e121bc92c5becbc3c18279a2` | Runtime hardware plus compiled-ISA admission; no modern family removal. |
| `native/src/gpu/capability.h` | CLEAN | same blob | `ea355d2ee078b25f9d5c9eeb1a43c18e88539dc20295a9382cc52c9ac922155d` | Typed build/capability and closed block policy; historical stage flags retained. |
| `native/src/gpu/profile.cpp` | CLEAN | same blob | `2dc87aada6818f47b1216bb5ed892921ece2ff429a2fbc58085e57ae0746e37f` | Modern default math retained; SM70 profile rejects unsupported overrides. |
| `native/src/gpu/profile.h` | CLEAN | same blob | `c4d2ff083831c912030b93c01c5f95e2a455532a96f82109f1a9882ed8e25dfe` | Additive internal FP32-state metadata. |
| `native/src/kernels/attn/compat.h` | CLEAN | same blob | `979c6aadc7934d898f5b053082fb69933ec801bf85a326cea1973ac7f0bfce6c` | Typed views/topology/status API; explicit counts/strides and move-only component. |
| `native/src/kernels/attn/compat/component.cpp` | CLEAN | same blob | `4428debb539f98c1db7ce698b4786f39022630ca506d47fea7dabdf682f1f00d` | Host plan validates spans, aliases, device and immutable stream binding. |
| `native/src/kernels/attn/compat/component.h` | CLEAN | same blob | `138391f6ca159130679480b1d056bc65d3f52bd4cf9744aa501184ac87901267` | Bounded component scratch and launch data; no family dimensions. |
| `native/src/kernels/attn/compat/kernel.cuh` | CLEAN | same blob | `ec0170f7278a403bf43011ee0e9f77aa668a0a5b033b0ee765c5a742123655c9` | Small external BSD kernel instantiation and FP32 output contract. |
| `native/src/kernels/attn/compat/layout.h` | CLEAN | same blob | `2accc383afd9f5cff8743d171d05fed737540e6d8bcd2fee2f0eca5ebbe780f3` | Overflow-safe stride/span checks before launch. |
| `native/src/kernels/attn/compat/leaf.cu` | CLEAN | same blob | `3f8960a483f1a7531360a0909a62c44614e31e1eff018c2df6494b08b581fbfd` | Separate fast/general hot kernels; FP32 softmax/output; sanitizer/spill proof required. |
| `native/src/kernels/attn/compat/numeric.cuh` | CLEAN | same blob | `e358884151158d7c2d500ff3825f5b5bd9871f1865bf73e99e5f8f442c9d4692` | Canonical scale/admission helpers inside device leaf. |
| `native/src/kernels/attn/compat/prepare.cu` | CLEAN | same blob | `62488f998a8e2acbdd84bd6bdd676e6aba4f49ebac56113e7d26d2ed629f4488` | Transform/narrow/restore and error flags stay distinct; empty inputs guarded. |
| `native/src/kernels/common/numeric.h` | CLEAN | same blob | `3fbdcad0c591fc2e77cd45fa88f0c6880eb989d5d02c647db56f6d5cb47ecc79` | Shared closed numeric policy; no model-specific literals. |
| `native/src/kernels/common/regions.h` | CLEAN | same blob | `abf7612a3cb8d33d56fc8500ebe7f98b0aac3656930131c285ce70a74b08e002` | One canonical checked alias/alignment primitive for kernel callers. |
| `native/src/kernels/linear/compat.h` | CLEAN | same blob | `5819d6118f59c66f0a867245910928e5d0ae683255ef3556df065255769effa7` | Bounded shape and optional timing event views. |
| `native/src/kernels/linear/compat/a16.cu` | CLEAN | same blob | `1740eddc74e4b0f6d1f495b76ce2de996e87f4d383e5603749321695b8024960` | Prepared immutable snapshot, version/device checks and chunked FP32 outputs. |
| `native/src/kernels/linear/compat/a16.h` | CLEAN | same blob | `6f667873034d8b23c85930d53711297af9cbea1ba4878597aeff287ee7941513` | Typed plan/prepared/binding separation; explicit scratch extents. |
| `native/src/kernels/linear/compat/layout.h` | CLEAN | same blob | `8f89706c3d95beaaac2565540240347a0518afbf80a7d7d4e06ffe3f3c852c87` | Positive shapes, byte-overflow and trace-count checks. |
| `native/src/kernels/norm/f32.cu` | CLEAN | same blob | `b6481b266ae5dda1d55941549836dfa41c57619985aef36e850ec64ee439c883` | Writable output/status disjoint from row/range metadata and shift/scale/dual before launch. |
| `native/src/kernels/norm/f32.h` | CLEAN | same blob | `50a85d40b86c02e41c2c88351a6d8ccd313b156b655cd914aae66e31ce81dd71` | Explicit row/modulation topology and numeric status interface. |
| `native/src/kernels/norm/norm.cu` | CLEAN | same blob | `4f30f5287deddb9f78b314a3738efb686b2ae9e9c25019be3f23fc2c95cdfbb2` | Original vectorized AdaLN body retained; only upfront input guard added. |
| `native/src/models/common/checkpoint.cpp` | CLEAN | same blob | `b028fea3e96e733370711a043979be7737139623c56555391e1f725d7d385330` | Shared ConvRot/BF16 schema owner for actual DiT and TE callers. |
| `native/src/models/common/checkpoint.h` | CLEAN | same blob | `8185d1ad02f633a3a5c912a8c301c72bf3d7e39bbac65626a48738bc6ab72959` | One narrow checkpoint-format query API. |
| `native/src/models/h3/audio_vae.h` | CLEAN | same blob | `8d5a74bb6266748f552953a7b6b04906852486fa695b793d5f15d67876dfef73` | Adds model-owned decoder schema validation entry. |
| `native/src/models/h3/audio_vae_weights.cpp` | CLEAN | same blob | `48193530e685f53d11fc126ee05de05597a346668d195c12e0f985516e50ae60` | Single decoder visitor shares schema/load order; modern loader traversal retained. |
| `native/src/models/h3/checkpoint.cpp` | CLEAN | same blob | `e28d75cd2c558ea3f5c24eabdf82cf93c5e49292805b963f3a20ad3a36f779c5` | H3-only BF16-rounding contract for AdaLN bias. |
| `native/src/models/h3/checkpoint.h` | CLEAN | same blob | `ff096e7b8237dd5c042b4fc823677e3681d52beadb5f2e82110222d1c83daef4` | Family-owned bias conversion declaration. |
| `native/src/models/h3/codecs.cpp` | CLEAN | same blob | `ceb3b1ea8e1849660ca79cff8c990873dc706111057fd0b7084470f7a142d181` | Tokenizer search extracted; FP16 label exhaustive. |
| `native/src/models/h3/dense.cpp` | CLEAN | same blob | `bbf7a86750f8fc7b2e569565551f3019573a483d658c64ad50f0e371629ab7d4` | Shared workspace leases, immutable graph bindings and sticky status. |
| `native/src/models/h3/dense.h` | CLEAN | same blob | `27254c9f4b2a6d44e5218d9aefbfa03bb0929707ac03e590c29045de6d64c7d8` | Explicit source/version/generation and move-only block ownership. |
| `native/src/models/h3/dit_sampler.cpp` | CLEAN | merged owner | `0b640844ec448bc260e42a4c6545f55a31195ad48b4df61b772c980a12847bd9` | Only PR-specific Slots deletion remains; modern early-stop/progress/result-source implementation is preserved from fixed upstream. |
| `native/src/models/h3/kernels/dit_embed.cu` | CLEAN | same blob | `32c2094f772eac02230d049ff19d38828637057b42a14c2faf090bccf23e49b3` | FP32 overloads/rounded legacy defaults; modern codegen needs hardware proof. |
| `native/src/models/h3/kernels/dit_embed.h` | CLEAN | same blob | `38e56c14ed257dd8e540160c2faf847cb8e172802406827f9dd3603b525fc15c` | Legacy default rounding retained; FP32 overloads explicit. |
| `native/src/models/h3/kernels/video_vae_kernels.h` | CLEAN | same blob | `653f6995a5c889ddcd78b6d9c5ee5a3065fa4bdbbefe308431ef679b4bcb6bb1` | Explicit native FP16 decoder operation interfaces. |
| `native/src/models/h3/kernels/video_vae_patch.cu` | CLEAN | same blob | `561d09873f1822ab6aecb2ab710f3ef6485b64643be53cce058d841234dd8b73` | FP16 path plus alias/bounds checks; modern quantized instantiation retained. |
| `native/src/models/h3/options.cpp` | CLEAN | merged owner | `a3fdeaea0b04bd161d6a692c9324114d72433d2a0a1e9fc9d4b8c9d0cb9caeaf` | One schedule owner and precision extraction retained; upstream latent-upscaler parser, stop/resume admission and logging signatures intact. |
| `native/src/models/h3/options.h` | CLEAN | merged owner | `caf86fed1a1c71a9aac8883b38b617cdd4297f47b67fa258be472c31f80a2955` | Conflict resolved by retaining both shared schedule declaration and upstream upscaler parser/types, with explicit decoder precision state unchanged. |
| `native/src/models/h3/options_precision.cpp` | CLEAN | same blob | `00cdc270081cf37d0e9e2a5056b242b782b14975a4599df35413d20a53e7dac4` | Modern precision discovery moved intact into independent owner. |
| `native/src/models/h3/pipeline.cpp` | CLEAN | merged owner | `dda0dde5c0836483591a8efedb094a6782bbcce52e9cda44d7a29e9d67045238` | Canonical shared schedule plus both modern FP16 refusal and upstream upscaler guards; current resolver logging and modern upscale handoff retained. |
| `native/src/models/h3/pipeline_dense.cpp` | CLEAN | fresh delta | `2c31bd9f27f08fc80b6b6d178653e53d3925f59cdcd7a1d6ab8f95be10b2e31d` | Two-line cold guard rejects unsupported new options before model/codec loading; remainder byte-identical to old candidate. |
| `native/src/models/h3/prompt_encode.cpp` | CLEAN | same blob | `2d75ea87424261bfa8098d433fdf658fa3f434f45a9b8be205df13f99645d8ff` | Encoder-dependent format overloads separated without duplicate implementation. |
| `native/src/models/h3/prompt_format.cpp` | CLEAN | same blob | `a3aab190f63cf9b29d46af2943d9fdd4eaa9da4e7ebeed8a1d85ee4ba5c03e12` | Tokenizer-only formatting remains in the common source closure. |
| `native/src/models/h3/stages.h` | CLEAN | merged owner | `ba2b9d8516e40f60bdb105fc092d9c7cbe09e9ab1ab08fe2f92c583194bdd450` | Prior tokenizer declaration plus upstream canvas-audio, locked-latent and resume settings retained. |
| `native/src/models/h3/tokenizer_path.cpp` | CLEAN | same blob | `4fac2006cd26f81861753e29f42b253428a5faa35a37fb8897044ef083df22d6` | Existing ordered search and UTF8 asset path conversion retained. |
| `native/src/models/h3/trajectory.cpp` | CLEAN | same blob | `cd309cc388683d3c62492ca548528ac3a0fae2895c8cfd07a27e0f857b1df469` | Typed input extents, residency/stream validation and RAII run lifetime. |
| `native/src/models/h3/trajectory.h` | CLEAN | same blob | `7810f038387a35061a963338e454f7f6193d3c174008399a0da04379128fbd4c` | Model-owned trajectory options/results; diagnostic overload distinguished. |
| `native/src/models/h3/video_vae.cpp` | CLEAN | same blob | `fe153afe8fda272d8967fda748688eecab24626f97f0303c67f65b3a5567a81e` | Modern tiling/L2/default overlap retained through extracted plan. |
| `native/src/models/h3/video_vae.h` | CLEAN | same blob | `f623f927f0205b344281a254b6c6aa9c721e64030ff9c8fda423d0c1fa1eda85` | Internal additive FP16 precision enum; modern decoder rejects it. |
| `native/src/models/h3/video_vae_blend.cpp` | CLEAN | same blob | `d936b06e0f07a1388bbbc1632d730a2f2a4eef7427d90a3c8659cfc5250de5ac` | One canonical spatial blend implementation for both decoders. |
| `native/src/models/h3/video_vae_fp16.cpp` | CLEAN | same blob | `1cb813a2b0b3aeba6d473a0392e5bdf4a3ab40be3650534233aba5b8da72b003` | Bounded full decoder, stage-scoped weights, finite-before-clamp checks. |
| `native/src/models/h3/video_vae_fp16.h` | CLEAN | same blob | `c96c2a64587a210607952132e4452aa5206ba8d32b881356ea42c936e2e45708` | Move-disabled state owner and explicit device/budget API. |
| `native/src/models/h3/video_vae_plan.h` | CLEAN | same blob | `71f77e51f6e389928c6de41376c899da1b47e6db61fec6a3d13e3664b1cfb73a` | Pure tiling/frame plan reused; native shape cap separate from modern policy. |
| `native/src/models/qwen3vl/f32.cpp` | CLEAN | same blob | `853a79381affe51e93e670c6277f3647c3523eafb190553da06a47be49b3e50f` | LM-only loader and bounded TE; release/reload, stream and vocabulary guards. |
| `native/src/models/qwen3vl/f32.h` | CLEAN | same blob | `a3820b02e66217c08a0f0a993ba9c49dafbba597d2e0e739c5e1fe1000b0b000` | Private implementation resource ownership; no new virtual hot-path API. |
| `native/src/models/qwen3vl/qwen3vl.h` | CLEAN | same blob | `79a8f74acad425183424ea9fd4abfcede379fde83e12fc439142fbe9d649cf4d` | Shared configuration/prefix declaration extracted for second caller. |
| `native/src/models/qwen3vl/qwen3vl_config.cpp` | CLEAN | same blob | `daa168280d81d2f51aa474a46cf925982b77b9eaab4c6bcf874639865cb30345` | Checkpoint-driven current configuration body extracted intact. |
| `native/src/models/qwen3vl/qwen3vl_weights.cpp` | CLEAN | same blob | `4a83017a8f615577ab81c8689ff7f79912f428f50dff389c8a41ba053d34453d` | Duplicate configuration owner deleted; existing weight loader remains. |
| `native/src/nn/bounds.cpp` | CLEAN | same blob | `48e990183f24ddd2b84033647fe4a6d63de6dc316feb84b5dbaefa36e76cc934` | Existing bounds error functions isolated from modern numeric implementation. |
| `native/src/nn/f32/linear.cpp` | CLEAN | same blob | `2c4815c7f315c8cabf1684fac02eca10c3b33d87efdf9ace6563802c9fec9066` | One production forward for input types; measured scratch and status accumulation. |
| `native/src/nn/f32/linear.h` | CLEAN | same blob | `c66a553a55748b5436cc813f21176663667345452c9a13c22a451b75cfb87235` | Explicit execution binding/status with plain weight/shape state. |
| `native/src/nn/f32/mlp.cpp` | CLEAN | same blob | `dcb0e60894f4f589aa113a2d58ee82c43c44cd3b904a9d61b15e88cb5c0978b7` | Chunked AdaNorm/MLP/gate forward with scoped scratch lifetime. |
| `native/src/nn/f32/mlp.h` | CLEAN | same blob | `04a3389173b1fd40366042730745eb584ac430a44dbfb53a6fe82ba4ea17d633` | Plain two-projection MLP definition, no speculative hierarchy. |
| `native/src/nn/f32/norm.cpp` | CLEAN | same blob | `95179a99c794d15dc6f087586c7e211d5e36a4ca867cf0544f0df7ed98b99b6c` | Typed shape validation and canonical norm/gate kernel calls. |
| `native/src/nn/f32/norm.h` | CLEAN | same blob | `0a06d5600419851e330a999ca6334a762b38dce567c4ba4dae0ca68a2bb474c2` | Plain typed modulation/row map boundary. |
| `native/src/nn/norm.cpp` | CLEAN | same blob | `608edc4b6e7fc5d76c5970f1f2ed97b28ba61b2766824d23a3a2f20189420010` | Duplicated layer methods removed; unrelated primitive bodies retained. |
| `native/src/nn/norm_layer.cpp` | CLEAN | same blob | `af80b3a2b81f04f0b5ec62324099ba9546c22373d0a2fea5433bc0b142bb2006` | Same canonical norm layer implementations compiled by both closures. |
| `native/src/plan/make.cpp` | CLEAN | same blob | `50bf2cbc8abe8afcabcb1507e323959110e01791d212c8ae2ce990b6d374d0a4` | Option parsing removed from CUDA/model plan construction owner. |
| `native/src/plan/options.cpp` | CLEAN | same blob | `4e3b1241b764b5cfe445f6899d2ed71e16b53ec1d4028fe3108221f9377ece6f` | Latest upstream parser including cuda-graph and swiglu-quant retained. |
| `native/tests/cpu/core_arena.cpp` | CLEAN | same blob | `7c531f5af912eceeac9c1f1c0f3ccadeaae1d379bba8baf0318edcc5c1b69049` | Real Slots fault/overflow test; allocation failure leaves zero state. |
| `native/tests/cpu/engine_options.cpp` | CLEAN | merged owner | `732d34e2f45c30e5358359352816b77ead0b09d26fe581f26529156ca54204d2` | Original PR FP16 parse/modern pre-load refusal regression retained alongside all upstream parser regressions. |
| `native/tests/cpu/gpu_pick.cpp` | CLEAN | same blob | `b7fcfe30084522a5b816f52baba24b50a6184adc7fc9e24a8a5c0afc5a33b43f` | Synthetic build facts separate policy tests from actual binary ISA coverage. |
| `native/tests/fixtures/volta_t2va.txt` | CLEAN | same blob | `c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5` | 424-byte verbatim existing CC0 boat; SHA256 checked against prior PROMPT; no media/reference. |
| `native/tests/volta/a16.cpp` | CLEAN | same blob | `be2c89c2eeddf4fc2d8ac235db3c1d119feb8a4f6db8ce3934f1aecdf090c7f1` | Real GEMM FP64 oracle, dynamic range, graph/status and recovery cases. |
| `native/tests/volta/component.cpp` | CLEAN | same blob | `899b701e0da6ce457cf3a7cb04395941b42cfe1d90fa90d4fb372cb6208e4c16` | Line 81 allocates exactly the output span declared at line 182; removes the fixture-only two-thirds padding previously copied to the host. |
| `native/tests/volta/component_oracle.h` | CLEAN | same blob | `5759f029d14ba5f5a9f085106ee4b8e139d66320808e289cbe091ccc11a93e26` | FP64 transform/softmax oracle is test-only and per-row/head bounded. |
| `native/tests/volta/contract.cpp` | CLEAN | same blob | `818701e4317a7427abfe361cd23a87da6d5d3a4c63bcb90245c33fbbe6eaf5bf` | Adds real prelaunch regressions for output/metadata and status/input alias classes. |
| `native/tests/volta/integration.cpp` | CLEAN | same blob | `26a70bf07e25edea240034723e21153ecba2b7f324b0b5a0efe61c49fd374be6` | Real DiT block/Ring sequence, sticky status, graph and exception recovery. |
| `native/tests/volta/integration_oracle.h` | CLEAN | same blob | `1fbf54a2b818b09da4ff04b951ba77450d8c56d5472b534c7875f8249e7468b1` | Independent test-only full-row/column/key reference. |
| `native/tests/volta/pipeline.cpp` | CLEAN | fresh delta | `d18afc15ade616ce9a61d86c24e0a3aa63005efb1ae904911be9079df0919141` | Actual C API unsupported-option/default tests and getter ownership invariant across render/cancel/retry/free; final diagnostic cancellation call reviewed at line 120. |
| `native/tests/volta/text.cpp` | CLEAN | same blob | `164c60e899bfe8c1cf8511f38e3adcf0bb8dc5b2daf676d7382bf05c1830edde` | Two-layer real production TE versus independent FP64 all-output oracle. |
| `native/tests/volta/trajectory.cpp` | CLEAN | same blob | `ba520b3b06dcc9cf45a3d2d4fba20235c733f05bff0ec1d835f45fad132f9e5e` | Full-width projection/head oracle, scheduler and sticky finite flags. |
| `native/tests/volta/trajectory_api.cpp` | CLEAN | same blob | `0da6c62c8ff833b9009eabdfd6b05df3fc793280ea5292fa5860df5ccb4769fe` | Full production trajectory graph/stream/cancel/retry and release checks. |
| `native/tests/volta/trajectory_repeat.cpp` | CLEAN | same blob | `5c02f3fe8a125c97190f85535782a9976a063d7b0f7045c1d86b0848e82da1e6` | Complete repeated graph/stream latent equality and allocation-release assertions. |
| `native/tests/volta/video_ops.cpp` | CLEAN | same blob | `e6057dd11eba7657688c2d3ffe2b134df0cbc4fb355bdb0e536a67013db65652` | Real FP16 decoder operations vs FP64 plus bounds/alias rejection. |
| `native/tests/volta/video_plan.cpp` | CLEAN | same blob | `319711c624163c49a1107c57c09df94b6cbbcd6c920fdc3ab1cf0631bcf7705b` | Real schema/temporal/tiling plan; native limits do not change modern still plan. |
| `scripts/racecheck.sh` | CLEAN | merged owner | `9497e51d83e53fb5ee58fa4fe40bfa1ada14226c483f30bbce867b7837ac4a62` | Upstream modern latent-upscaler target retained; prior mandatory six-binary SM70 suite and missing-binary failure semantics unchanged. |
| `scripts/test_racecheck.py` | CLEAN | same blob | `20f7c7d99fdca2e007ad26283b0eaf0c91e59909a40a5c165b32a389826a097d` | Actual shell gate test fails every incomplete Volta suite; executed successfully. |

## Final execution reconciliation

At the completed fixed-base validation, full request synccheck, host ASan/UBSan/LSan request caller, default SM70 host-sanitizer CTest8/8, and all four refined real API-boundary tool checks have passed. The earlier pending statements describe the audit/stop time and are retained as history. The boundary helper executes no model kernels and is not queued-cancel/retry proof; those paths have separate completed caller checks. The interrupted full-request racecheck remains exit9 / NOT COMPLETED, never Pass. Final observed upstream857a995 is unvalidated and has six new namespace/API-related conflicts, so Draft posting remains HOLD. Numerical source, original oracle/mutation identities and candidate1c02110 are unchanged. See artifact-review.md and the main verification ledger for final execution hashes.
