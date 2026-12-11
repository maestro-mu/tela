# Bounded API-migration artifact review

Reviewed source candidate `6b3d9166bce353e1746ba210826c9a701accc5b6` against fixed base `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`. Scope: `draft-template.md`, `evidence-template.md`, `report-template.md`, `gates-template.md`, `branch-template.md`, and `finalize.py`, checked against actual summary/ABI/packaging/classification/source records. Read-only review; no build, test, fetch, rendering, code or document modification performed by this auditor, apart from this report.

## Resolved artifact finding

1. **RESOLVED: preserve the existing proposed title explicitly.** The initial five templates omitted the prior proposed title required by the task. Root added `Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference` as top metadata in `draft-template.md`, as an explicit Japanese report statement, and as the verification manifest's `pr_title` field in `finalize.py`. All three corrections were read and confirmed. No implementation change was required.

No other contradiction was found in the reviewed namespace/API/build/ABI claims.

## Publication dependencies already enforced

- `matched-pair.json` and `upstream-final.json` did not yet exist in the local review snapshot. Performance and final-upstream placeholders are therefore intentionally pending. Do not publish numeric conclusions before those final records are copied and inspected. `finalize.py` requires a complete two-run pair and substitutes the observation prose; it rejects unresolved uppercase placeholders.
- Keep the first unmatched new render `463.6208 s` versus historical `452.8088 s` (`+2.3877628%`) as a separate actual record. The templates/finalizer do this correctly. The fresh matched pair must retain its newly measured old and new timings rather than borrowing either historical number.
- The finalizer conditionally states that a positive matched wall-time delta leaves strict latency non-regression unresolved. Retain that branch if it applies; source/compatibility completion is not evidence that every requested performance gate passed. The no-slowdown branch is explicitly limited to the single measured pair and does not claim statistical proof.
- The three-container equality claim depends on both matched outputs passing `matched-pair.py`'s exact SHA check against the initial fresh container. The pair script asserts those checks before status becomes `complete`. The initial media comparison independently establishes all-frame RGB24 and decoded-PCM equality. No additional decoded-comparison run is needed if the containers are exactly equal.

## Claims checked against actual records

| Claim | Evidence and result |
|---|---|
| Fixed scope and history | Source HEAD `6b3d916`; 106 changed paths, +8,987/-816, seven commits after fixed base; previous `1c02110` and both protected refs retain their correct identities |
| New public names | Templates use `include/tela/engine.h`, `tela_*`, `TELA_TESTS`, `TELA_VOLTA_*`, `tela-cli`, shared `tela`, static `tela_engine`; meaningful h3 model/schema/environment/external paths remain distinct |
| Build and install commands | SM70 Release command selects CUDA12.9/GCC14 and both actual pinned TELA_VOLTA roots, installs CLI/shared/header/resources, rejects mixed arches; no invented API/install alias |
| Static consumer | Correctly uses `TELA_STATIC` and build-tree archives; shared consumers use installed `-ltela`; the installed Windows import library is not claimed to be a static SDK |
| Current ABI | Actual `abi.json`: three configurations × shared/static = six consumers; all 21 engine exports match installed declarations; ABI5 and all seven sizes/alignments plus 104 offsets match. Legacy-artifact arrays are empty |
| Whole current CPU suite | Actual summary: base 68/68, candidate 69/69, skips0; the finalizer derives these counts rather than copying old67/68 |
| Sanitizer scope | Actual selected eight CPU targets per revision; 40 TSan stress executions; SM70 defaults/request separate. Templates do not call the selected host subset a full fresh sanitizer matrix |
| GPU tools | Focused six-suite memcheck/initcheck plus script racecheck/synccheck, actual request normal/memcheck/initcheck/synccheck, admission-only four tools have distinct scopes; old full-request racecheck exit9 remains interrupted |
| Baseline failures | Modern hot17/cold18 strict spills fail in both builds with complete equal records; warning comparison modern2/2, ASan61/61, TSan3/3. No zero-warning/universal-zero-spill claim |
| Old evidence | Prior452.809s, same-input TE/VAE/audio oracles, 90+5 mutation and repeat2/WSL data remain historical with carryforward identities; renamed source is not claimed raw-hash identical |
| New behavior | Source classification and tests support one new packed-ControlNet refusal, with existing shared option capability validation and real failed-set ownership/cancel/retry tests; supported inference math/memory policy unchanged |
| Modern packaging | Actual version/help/ldd checks and both modern standalone W4A4 export records passed; policy files/interface match fixed base. No native Windows execution or portable-release publication is inferred |

## Requested review posture

The English maintainer-assistance paragraph correctly links the actual PR #235 maintainer note and asks whether SM86/SM89 L0/spill/graph/canonical help is possible. It neither invents an agreement nor claims their hardware results. The checklist leaves CLA, all-target spills, and applicable modern runtime/graph/canonical requirements unchecked. Source approval is separated from pre-PR/merge gate completion.

All five templates retain the frozen-base scope and intended stopping rule: later main changes receive read-only observation, no automatic additional pre-submission sync, and future follow-up ordinarily occurs during PR review. The report keeps owner audiovisual acceptance and CLA pending, and no upstream PR/comment/signature/public-media upload is claimed. Latest-HEAD equality is not manufactured as a new posting condition.

## Final reviewed template identity

Source remains `6b3d9166bce353e1746ba210826c9a701accc5b6`. After the title correction, the reviewed working-artifact SHA256 values are:

| Artifact | SHA256 |
|---|---|
| `draft-template.md` | `5d8b88218b82c97e2229faa328adefbb4e7c5e45fb5eccf4f85523872e85cb42` |
| `evidence-template.md` | `2cecfd27c9232462a89e4a1772e6835836cee5f060969ce1676ef230dee88c3d` |
| `report-template.md` | `cfede1a140641ccb899931099f80519b10a5dc4dd26b84282b0bfe3463d68798` |
| `gates-template.md` | `a2378887860966b8f197e5b361f73b81c2580687a17e673ddd38aeb876eccac5` |
| `branch-template.md` | `f0fe12ce5d626e6f1e5d31482cedbe08df4881b27da7ad990e1dbfb6c84c7746` |
| `finalize.py` | `e6bc0073e6895388e7186c217131199a8184598cb6ba9b425e4ea9af75907a58` |

**Final bounded template/policy verdict: PASS; unresolved artifact findings: none.** The matched-pair and final-upstream records are still pending execution inputs and must be filled/inspected before final publication; this audit supplies no advance numerical or latest-main conclusion. No broad redesign or further frozen-source change is requested.
