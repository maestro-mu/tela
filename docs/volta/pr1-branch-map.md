# PR1 branch and source map — final sync

2026-12-11 JST. Publish targets remain only the two requested fork branches.

| Ref / role | Fixed SHA / treatment |
|---|---|
| Saved implementation `feature/volta-sm70` | `38a2566ca4577f383fe3019eaaa85592d1e5df2f`, untouched local/fork |
| `feature/volta-ref2va` | Same saved SHA, untouched; no Ref2VA development started |
| Preparation task start | `9359fa16db7ead08d781d1c05f3c81e0f3ba3dda` after fast-forward from `ebe5b62` |
| Fixed new upstream | `78240f65a14f3ca046b8333a3e483870b4f462c7` |
| Old upstream / measured candidate | `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` / `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`, preserved in history |
| Old candidate local backup | `backup/volta-pr1-before-final-sync`, points to the same old candidate |
| Actual submission branch | `pr/volta-sm70-t2va` |
| Updated submission SHA | `1c02110bad18a7e6bd49c61b697b4c7642a7779b` |
| Whole / native tree | `8b5ea3227b7af38ea24efc7a4286ddf2805da222` / `76abba1e99bd5d8647e20502e5ae2803c9e45e22` |
| Scripts tree | `2dc48815424e89ebe2377ea6b89e2009521d596e` |
| Preparation/report branch | `feature/volta-t2va-pr`; exact final post-push SHA is in completion reply and local Git receipt |

Final upstream observation: At 2026-12-11T11:35:30.958620+09:00, read-only main HEAD was `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 3 commits / 515 changed paths after the frozen base. The update includes namespace/public-header migration; merge-tree reports six conflicts (CMake, doctor, codecs, dit_embed.cu/.h and core_arena test). This revision is unvalidated and was not integrated. **HOLD Draft posting** for these major new conflicts. All current measurements remain bound to `78240f6`/`1c02110`; this task does not chase the moving upstream. See the [final observation manifest](pr1-final-sync-results/upstream-final.json). Its source header now uses `include/tela/engine.h` and `tela_*` declarations (`TELA_ABI_VERSION 5`); none of that later binary/API compatibility has been tested here. The frozen-base `h3_*` 21-export evidence applies only to the frozen base and this candidate.

The submission uses a normal merge in its dedicated clean worktree. Both old candidate and frozen upstream are ancestors. No rebase, replacement branch, history rewrite or force push occurred. The main refs and saved development branches were not merged or updated. No internal preparation docs, benchmark history, media/tensor/weight/binary or personal workflow entered the submission.

## Review commits and measurement identities

| Commit | Treatment |
|---|---|
| `f98ca4b` | Retained: canonical shared owners and CPU regressions |
| `4d54a81` | Retained: isolated SM70 native closure, real API, tests |
| `189712f` | Retained: minimal English support/build docs and pinned BSD notices |
| `55bb9b5` | Retained: attention fixture logical output extent correction |
| `69aa533` | New normal merge of frozen upstream: resolve H3 options/pipeline, preserve modern features/API/tests, reject newly unsupported SM70 options, real API regression and support docs |
| `1c02110` | Test-only follow-up: inspect empty audio latent immediately after cancelled request, before retry |

The current diff is 106 files, +8,978/-816, with six PR-side commits against the new frozen base. Ninety-two file blobs equal the old candidate; eleven retain precisely their old contribution over upstream context; only the SM70 guard, real API test and support document have changed PR patches (35 net added lines). All 60 nonoverlapping upstream changes equal the fixed base byte-for-byte.

Fresh builds/runs bind directly to `1c02110`; no content-equivalence alias is needed for new measurements. The old measured full-inference revision `f0a96dd0db002b396234f011c3c82c7bb6d3484a` and its preparation correspondence to `55bb9b5` remain historical evidence. Old performance/oracle/mutation and repeat2 measurements keep those original identities. A separate carryforward map explains exact unchanged source/test hashes and affected shared integration paths.

[New source/integration map](pr1-final-sync-results/integration.json), [verification manifest](pr1-final-sync-results/verification.json), [commits](pr1-final-sync-results/commits.json), and [old source map](pr1-results/source-map.json) contain the complete local Git inventories. No truncated GitHub compare response was used.

Preparation commits cannot embed their own final SHA. Normal push results and exact protected refs are therefore checked externally with `git ls-remote`, reported in the completion reply and kept in ignored `work/volta/pr1-final-sync/git-result.json`.

## Ref2VA follow-up — unchanged, no action authorized here

Do not merge this preparation branch or all upstream into the saved development branches. Do not blindly cherry-pick the submission's six commits: Ref2VA already contains the implementation under older owning files. Preserve both the saved implementation and experimental history.

When later authorized, map only individual accepted review corrections and their regressions to then-current Ref2VA owners. Relevant corrections include canonical span/FP32 alias guards, early FP16 decoder bounds, unsupported tuning/option rejection, complete sanitizer-suite enforcement, and packaging metadata. Keep review fixes small and explicitly resolve renamed owners. Do not unconditionally merge branches in either direction.

If upstream squashes PR1, record the accepted SHA, create a fresh Ref2VA candidate from that accepted main, and port only additional reference-input work. Ref2VA/I2V/FL2VA/LoRA/CFG2/W4A16/Spark/upscale development remains outside this task and is not a condition for deciding whether to seek review of PR1.
