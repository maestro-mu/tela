# PR1 branch map — frozen Tela API migration

2026-12-11 JST.

| Role | Ref / exact identity |
|---|---|
| Protected saved SM70 | `feature/volta-sm70` = `38a2566ca4577f383fe3019eaaa85592d1e5df2f`, unchanged |
| Protected Ref2VA | `feature/volta-ref2va` = same saved SHA, unchanged |
| Preparation branch start | `feature/volta-t2va-pr` = `879e0ec24fe81e4a7fb4b29d4eff0a0fe17d4190` after fast-forward |
| Frozen integration target | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| Previous candidate / base | `1c02110bad18a7e6bd49c61b697b4c7642a7779b` / `78240f65a14f3ca046b8333a3e483870b4f462c7` |
| Saved previous candidate | `backup/volta-pr1-before-api-migration` and existing public history |
| Actual submission branch | `pr/volta-sm70-t2va` |
| Migrated candidate | `6b3d9166bce353e1746ba210826c9a701accc5b6` |
| Whole tree / native tree | `8b6cce6b9647501f5bb6ae23fccfa06e53d718bc` / `7fad3cf156af81b74f253e47bbf6a7a92963f0dd` |
| Scripts tree | `8f29a4758b5ada8e26e99279e0e465fd3479f629` |
| Reports branch | `feature/volta-t2va-pr`; final docs commit cannot embed its own SHA, so exact pushed SHA is in completion reply/local Git receipt |

The candidate uses one normal merge. Both old candidate and fixed new upstream remain ancestors; no rebase, force push or replacement branch was used. The fixed-base diff remains106paths,+8,987/-816,seven PR-side commits. The new merge adapts all contribution owners to Tela names and refuses unsupported packed ControlNet input with real API regressions. Numerical computation and memory policy remain unchanged.

The six prior commits remain in history (`f98ca4b`, `4d54a81`, `189712f`, `55bb9b5`, `69aa533`, `1c02110`). Current measurements belong to `6b3d9166bce353e1746ba210826c9a701accc5b6`; earlier measured revisions (`1c02110`, `55bb9b5` and their original measurement correspondence to `f0a96dd`) retain their own identities. Rename normalization is explicit and never called raw hash equality.

Final read-only upstream observation at 2026-12-11T13:26:12.716102+09:00: main `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 0 commits / 0 changed paths after frozen `857a995`. Virtual merge is clean. Main still matches the already integrated and validated frozen base. No additional automatic pre-submission follow-up is started; future follow-up is ordinarily during PR review. Latest-HEAD equality itself is not a posting condition.

Preparation records and ignored review media are not part of the actual submission. [Classification](pr1-api-migration-results/classification.json), [source/binary identities](pr1-api-migration-results/final-source-identity.json), [carryforward](pr1-api-migration-results/carryforward.json), [verification](pr1-api-migration-results/verification.json) and [all-file Unslop audit](pr1-api-migration-results/audits/audit-unslop.md) bind the full local Git inventory.

[Actual upstream comparison](https://github.com/sfumato-ai/tela/compare/main...maestro-mu:pr/volta-sm70-t2va?expand=1). Main can move; the frozen SHAs above define this proof.

## Later Ref2VA work

No Ref2VA development is authorized by this compatibility task. Do not merge the preparation branch, all current upstream, or all seven PR commits blindly into saved implementation branches. Map individual accepted review corrections and regressions to their then-current owners when later authorized. Preserve both saved implementation and experiments. If upstream squashes PR1, record the accepted SHA and create the later Ref2VA candidate from accepted main, porting only the additional reference-input work. Further upstream follow-up is ordinarily part of PR review, not an automatic new pre-submission task.
