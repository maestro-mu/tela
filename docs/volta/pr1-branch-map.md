# PR1 branch and source map

2026-12-11 JST. Only the two requested fork branches are publish targets.

| Ref / role | Fixed SHA / treatment |
|---|---|
| Common completed implementation | `38a2566ca4577f383fe3019eaaa85592d1e5df2f` |
| `feature/volta-sm70` | Same SHA; local and fork head preserved |
| `feature/volta-ref2va` | Same SHA at start; fork ref preserved, no development started |
| `feature/volta-t2va-pr` starting head | `8324b5460d144141c42f51b24373baea581b2c11` |
| Preparation/report branch | This document's branch; final remote head is reported in the completion reply and local `work/volta/pr1/git-result.json` |
| Fixed upstream main | `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` |
| Later upstream observation, not measured | `d8f1785f81b0cfaa34056107552168c5566c66bc` (two new commits; read-only merge conflicts in H3 options/pipeline) |
| Submission `pr/volta-sm70-t2va` | `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3` |
| Submission whole tree | `1af75253dc973e5b1a7e26bd0d34dd98d6e286fa` |
| Submission native tree | `513a54df9d3ddd07759185994ccbe92657ebdb6f` |
| Submission scripts tree | `67546486ec70fecd77f74fc0867405a6529e2058` (verify against manifest/Git) |

The preparation branch's final commit cannot contain its own SHA. Its exact
post-push SHA is therefore verified externally against `git ls-remote` and
included in the completion reply/local Git receipt. The other refs are fixed
above, and [source-map.json](pr1-results/source-map.json) records complete
per-file identities rather than relying on a branch name.

## Four review commits

| Commit | Purpose | Saved-source correspondence |
|---|---|---|
| `f98ca4b` | Canonical shared owners: bounded Slots, NN norm/bounds, option parser, Qwen config | Moves/reuses existing saved implementation, adapted to current upstream parser/config contracts; CPU regression retained |
| `4d54a81` | Isolated SM70 closure, A16/Dense/math, trajectory, native TE/VAE, ordinary engine/CLI/C ABI, tests | Necessary production dependency closure from the completed saved branch; retired proxies/direct-leaf prototypes removed; current upstream fixes retained; new admission and sanitizer-gate defects fixed |
| `189712f` | Minimal English build/support docs, pinned dependency/notice distribution, CC0 smoke prompt and README link | Internal task/report/benchmark files excluded from the submission |
| `55bb9b5` | Bound the attention test output to its declared extent | Initcheck exposed a fixture-only unused tail in whole-buffer downloads; production unchanged; affected GPU tests rerun |

The initial implementation/fix work was consolidated into three commits
locally before the first push; a fourth test-only correction follows it. No
existing remote branch was rewritten or force-pushed. Measured local source
revision `f0a96dd0db002b396234f011c3c82c7bb6d3484a` and final submission have
**identical production, modern CPU test and `scripts/` content**, independently
checked by the auditors. The only native delta is one SM70 component-fixture
allocation line; that GPU test is rebuilt/revalidated separately. The other
content changes are the README link and manual dependency acquisition docs.
Measured native tree was `075b999836713d8a9791f65ca26cf9eeb9c4e439`; the final
tree is listed above. Binary hashes and actual source identities are retained;
this content equivalence is not a new full inference run.

The source map includes upstream, saved and candidate blobs, SHA256, line
counts and exact saved-source equality for every submitted file. Full original
log/stat/numstat/name-status inventories are retained locally under
`work/volta/pr1/original-*`; no GitHub compare truncation was used.

## Ref2VA follow-up plan — no action in this task

Do not merge the preparation branch or all of current upstream into the saved
development branches. Do not blindly cherry-pick the four submission commits
into `feature/volta-ref2va`: that branch already contains the completed native
implementation under its older owning files.

The reusable corrections identified here are the canonical span owner and
FP32 read/write/metadata alias guards, pre-encode FP16 shape admission,
unsupported tuning rejection, complete sanitizer-suite enforcement, and
packaging/metadata corrections. When Ref2VA work is authorized, map these
individual changes to its then-current owners and carry their CPU/API/mutation
regressions with them. Retired experimental probes need not be deleted from
the preserved development history merely to match submission cleanup.

For subsequent upstream review fixes, keep each fix in a small commit after
the submission head, list its changed owners and required tests, and apply
only that fix in a dedicated Ref2VA worktree when compatible. Resolve renamed
owners explicitly and rerun the corresponding tests; do not unconditionally
merge the branches in either direction.

If upstream squashes PR1, record the accepted upstream SHA, create a fresh
Ref2VA submission candidate from that accepted upstream state, and port only
the additional reference-input work. Preserve the old experimental branch as
provenance. Nothing in this preparation starts Ref2VA/I2V/FL2VA, LoRA, W4A16
or Spark implementation.
