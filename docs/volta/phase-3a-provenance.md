# Phase 3A provenance

2026-12-11 JST。対象branchは `feature/volta-sm70`。

- 作業開始local: `a95e86921ddf92207c3d1c7090209c80d958cb94`。
- 同期後base: `5a43f0f753320f5c8e004c862550cc54c6e4e80a`。
- 実装・試験・報告終了snapshot: **`9ea84eefd1097bc7d7d57c9a93a5173884c92950`**。
- 最終[manifest](benchmarks/phase-3a-manifest.json) SHA256: `54ef263c6741c86324823056d9b0ef6c8a3077e854dc43c8fd2ef67506eeb31b`。
- この文書を加える後続commitはprovenance文書と報告のlinkだけを変更する。実装source、測定値、binary/input/source hashは変更しない。配布HEADは `git rev-parse feature/volta-sm70` で確認できる。

実装snapshotは66file、+11,637/−127行（大半はbounded JSON証拠）。simplicity/UNSLOP、maintainability、extensibilityの3監査は必須指摘0。全既存記録source hashと8 subordinate artifact hashを最終treeで照合した。各測定runのsource/binary hashと最終source hashを区別し、測定済み記録を再実行したように上書きしていない。

[報告](phase-3a-report.md)と[verification](benchmarks/phase-3a-verification.json)に試験件数、失敗履歴、未実施gateを記録した。50block×8stepの実行、有限な両latent、resident/graph/streaming bit一致と局所oracle成立を、同一Comfy参照に対するVideo15.754896%/Audio12.158109% relL2差および最終品質未認定から分ける。旧独自barの承認済み保留と本家必須gateは変更しない。

sweetの専用reference server/試験processは終了済み。GPU lockを解放し、最後のGPU utilizationは0%。既存dirty worktree、model、venv、service、driver/toolkitを変更せず、raw tensors/巨大traceは専用build領域に保持した。main/upstream merge/rebase、force-push、外部PR、Phase3B decode/TE/VAE実装、動画・音声生成は行っていない。
