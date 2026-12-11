# Final artifact consistency review — Test Rigor and Maintainability

**APPROVE the completed bounded validation evidence chain; make the small documentation corrections below. Draft posting remains HOLD, and merge readiness remains false.** This read-only review ran no builds, GPU jobs, ref changes/fetches or external requests. Candidate source remains the supplied `1c02110bad18a7e6bd49c61b697b4c7642a7779b`; fixed base is `78240f65a14f3ca046b8333a3e483870b4f462c7`.

## Verified consistency

- The report, English evidence, gate ledger, branch map and machine manifest bind measurements to the frozen base/candidate. The final observation of `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` is separately labeled unvalidated/not integrated, with three commits, 515 changed paths, six conflicts and a namespace/public-header migration. HOLD is consistent across the material, without an extra integration loop.
- Release, host ASan/UBSan/LSan and TSan CPU counts are 67/67 base and 68/68 candidate, zero skips; command inventory contains all forty TSan stress executions. SM70 defaults are eight tests. Fresh old-oracle claims are not made: same-input TE/VAE, the original ninety mutations and repeat-2 remain explicitly inherited with original identities.
- Modern warning records independently recompute to Release 2/2, ASan203/203, TSan3/3, with identical normalized base/head entries. SM70 Release has zero host warnings, while SM70 host sanitizer build has nineteen. The prose explicitly rejects a blanket zero-warning claim.
- The full real request's normal/memcheck/initcheck/synccheck and host ASan success are distinct from the intentionally incomplete full-request racecheck. The latter remains exit9/1689.49s/NOT COMPLETED despite the partial zero-hazard summary. Memcheck's actual lack of `--leak-check full` is disclosed; no unrun device-leak mode is claimed.
- The refined API helper is properly restricted to real admission/getter/failed-geometry/flag/free behavior. All four tool records are successful, source SHA256 matches the retained helper, and it is never presented as model-kernel or queued-cancel/retry coverage. Six substantive kernel suites and twelve completed race/sync checks supply that separate device coverage.
- The WSL manifest and summary copies exactly equal the delegated artifacts: each revision has one pass/three matching driver LSan failures/zero skips in four selected tests. No current full-suite ten/eleven count is inferred. The independent driver probe and new upstream latent-upscaler CPU test are correctly separated from a passing sanitizer gate.
- All **130 indexed raw-log SHA256 values** match the retained local logs. All **109 main/parallel-compilation command records** have observed exit codes and matching log-index hashes; none is silently pending. The main nonzero exits are exactly both inherited strict modern spill failures and the explicitly interrupted request racecheck. The final source identity's source-manifest hash matches the retained file. WSL summary/manifest copies match byte-for-byte. The public-review copy replaces full comment text with linked summaries, which is intentional bounded packaging rather than a hash-chain error.

## Exact documentation corrections

1. `pr1-draft-en.md` has two links that do not resolve from the stored preparation-document location: `docs/SM70.md` and `THIRD_PARTY_NOTICES.txt`. Replace their targets with stable submission source links, e.g. `https://github.com/maestro-mu/tela/blob/1c02110bad18a7e6bd49c61b697b4c7642a7779b/docs/SM70.md` and the same prefix plus `/THIRD_PARTY_NOTICES.txt`. Other local Markdown links checked in the five primary documents resolve. This also makes the future PR-body source independent of relative-link interpretation.
2. Replace draft wording `all 21 current upstream exports` with `all 21 h3_* exports of the frozen 78240f6 base`; replace evidence wording `The current ABI remains v5` with `The frozen-base h3_* ABI remains v5`. The later observation already correctly says the `tela_*` ABI migration was not built or tested. These small qualifiers avoid temporarily implying that current-main binary compatibility was measured.
3. English evidence says the PR body contains the `exact installed CLI reproduction command`, but the reviewed draft uses `build-sm70/tela` after build only. Either add `cmake --install build-sm70 --prefix "$PWD/install-sm70"` and render with `install-sm70/bin/tela`, or change that evidence sentence to distinguish identical render parameters from the exact installed invocation in `commands.json`. No new run is needed for this wording fix.
4. Preserve audit reports and `bounded-sanitizer.json` as historical records of their review/stop times, but append a final reconciliation for the audit statements that caller synccheck/host ASan/helper runs were still pending. Those executions are now actually completed; do not rewrite the interruption-time reason as if the later results already existed. The closure paragraph below can be used as the final addendum.

## Completed-execution reconciliation for the bounded review

The execution conditions from the earlier Test Rigor scope review are now satisfied for this frozen candidate: full request synccheck, host ASan/UBSan/LSan request caller, default SM70 sanitizer CTest and all four refined API-helper GPU-tool checks completed successfully. The helper has no remaining source blocker. The deliberately interrupted full-request racecheck remains NOT COMPLETED and no new full-model race/graph/modern-GPU/Windows claim is made. The overall Draft-posting HOLD for unvalidated later upstream conflicts remains in force.

| Completed or explicitly incomplete command | Exit | Log SHA256 |
|---|---:|---|
| `sm70-synccheck-request` | 0 | `3588efc4af341d21311c5533b7a5c48d0511518ba5dc9eabbdc6f5d972e3b595` |
| `sm70-asan-request` | 0 | `09d9dd00c6cdf8c927b3185531173c89e6c5b9db3dd7ea51fad6d6a057c5c966` |
| `sm70-asan-ctest` | 0 | `05924257e9d61f2c657e51a1450ed933ffda109e3ee82e57c6360ac5030fb8a1` |
| `sm70-racecheck-request` | 9 | `ef4033c06e7bcf7046dc5a8e48646decc671e4c0508e7705b08996284b6e07f7` |

## Reviewed document snapshot identities

These hashes identify the files as read for this review, before any final wording/link corrections. Regenerate only documentation identities after applying those edits; numerical/test/source evidence does not require rerunning.

| Document | SHA256 |
|---|---|
| `docs/volta/pr1-final-sync-report.md` | `dcaf6d87929d99f6dfce5a3d30f787976e3e004039d2f44d987e236fa6bca1cc` |
| `docs/volta/pr1-draft-en.md` | `4fe38c45d2120425fdbe0aff058f317e62f043b2ac32dfb1f5fd709e93fae7a2` |
| `docs/volta/pr1-evidence-en.md` | `24dd6a7ced7771003d39b463dffb532155078d521b3b9fafb917d4632cbd9c7a` |
| `docs/volta/pr1-gates.md` | `0301277defe984fdfbdaa2f7735941f4ef1e6473a0f4928dacb314cdf66365d4` |
| `docs/volta/pr1-branch-map.md` | `f53cafe47c4d4b1ab0d406be64a7533a5170e0df02d5cf69fea3a743c617ddaa` |


## Documentation correction receipt

The primary agent applied all four requested corrections: immutable source links at1c02110, explicitly frozen h3_* ABI wording, installed CLI command including install step, and execution-closure addenda. Documentation hashes after these wording changes are recorded separately in ../document-identities.json; no numerical source or test result changed.
