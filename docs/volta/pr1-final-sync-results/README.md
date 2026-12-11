# Final-sync verification artifacts

All records bind frozen upstream `78240f65a14f3ca046b8333a3e483870b4f462c7`
and submission `1c02110bad18a7e6bd49c61b697b4c7642a7779b`.
The old [verification](../pr1-results/verification.json) and
[preparation report](../pr1-preparation-report.md) remain unchanged.

- `verification.json`: bounded result ledger, source/binary identities and open gates.
- `commands.json` / `log-manifest.json`: actual commands, environments, exit codes,
  times and raw-log hashes. Raw logs remain in the dedicated ignored work area.
- `integration.json` / `commits.json`: requirements fingerprints, conflicts,
  all submitted file blobs and preserved ancestry.
- `carryforward.json`: unchanged numerical/test owners and repeat2 rationale;
  old measurements retain their original SHA and limitations.
- `spill-comparison.json`: freshly measured complete spilling records, including
  full demangled signatures and resource/local-load/store fields. Only the
  compiler-generated anonymous namespace is normalized.
- `abi.json` / `abi.c`: current header/exports, seven public struct sizes,
  shared/alias/static C11 consumers and additive getter checks.
- `mutations.json` / `mutate-sync.py`: five independent new guard/getter mutants;
  they compile isolated object copies and never overwrite production files.
- `performance-comparison.json` / `media-comparison.json`: exact full CLI
  parameters/timing/memory, decoded-frame/PCM hashes, finite/nonblank checks and
  local playable-media paths. No binary, media, tensor or weight is committed.
- `audits/`: refreshed House source reviews, explicit inherited review identity
  and separate source/merge-readiness judgments.

Use the portable build/runtime commands in [the gate document](../pr1-gates.md)
and [the PR body](../pr1-draft-en.md). The supplied Python files are recorded
Linux task harnesses, not installed application features. To replay them,
copy `check-abi.py`, `mutate-sync.py` and `abi.c` into an isolated task root
containing `base/` and `candidate/` archived from the exact commits, with
`build-modern`, `build-sm70` and corresponding `install-*` directories as
recorded in `commands.json`. Use only the existing approved model/fixture paths
or adapt those explicit local roots without changing prompt/seed/shape/modes.
All CUDA-linked execution uses the shared V100 lock. The media script is run
inside the dedicated mandarin work directory and references the approved old
candidate's local smoke. These harnesses do not download assets or publish.

The new ordinary CLI is compared to the actual old candidate's decoded output,
not to a substituted upstream/Comfy workload. Historical single-sample timing
and different I/O counters do not establish a statistical speedup. Unrun modern
GPU/golden/canonical/Windows/owner-review gates and actual baseline failures
remain open; the ledger never treats a missing test as a pass.

`api_admission.cpp` / `api-boundary.json` record the refined real public API boundary under four tools; no model kernels execute in that harness. Full request normal/memcheck/initcheck/synccheck and host ASan cover the separate queued-cancel/retry path. `bounded-sanitizer.json` retains the intentionally stopped full-request racecheck as NOT COMPLETED, with the original termination error. Its partial zero-hazard summary is never a pass. `doctor.json` preserves the actual `untested` support tier. `upstream-final.json` and the read-only merge-tree record the later namespace/API migration and six conflicts; posting stays on hold.
