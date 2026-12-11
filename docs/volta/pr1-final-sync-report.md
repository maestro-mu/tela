# PR1 最終追従・投稿準備報告

2026-12-11 JST。作業開始時に固定した最新upstreamを一度だけ通常mergeし、提出候補と英語資料を更新した。本家へのPR投稿・コメント・CLA署名・公開メディアuploadは行っていない。

## Base・候補と競合解消

| 項目 | 固定値 |
|---|---|
| 作業開始時upstream | `78240f65a14f3ca046b8333a3e483870b4f462c7` |
| 提出候補 | `pr/volta-sm70-t2va` / `1c02110bad18a7e6bd49c61b697b4c7642a7779b` |
| 候補tree / native tree | `8b5ea3227b7af38ea24efc7a4286ddf2805da222` / `76abba1e99bd5d8647e20502e5ae2803c9e45e22` |
| 旧候補・保存先 | `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`、local `backup/volta-pr1-before-final-sync` と既存Git履歴に保持 |
| 準備ブランチ開始点 | `feature/volta-t2va-pr` / `9359fa16db7ead08d781d1c05f3c81e0f3ba3dda` にfast-forward同期 |
| 提出差分 | 新baseに対して106 files、+8,978/-816、PR側6 commits（旧4＋merge＋test追補） |
| 変更禁止の2ブランチ | `feature/volta-sm70` / `feature/volta-ref2va` とも `38a2566ca4577f383fe3019eaaa85592d1e5df2f` のまま |

開始時fetchしたSHAでbase・候補・検証を固定した。途中のupstream更新は統合しない。旧候補から専用worktreeで通常mergeし、rebase・force push・新規候補への置換は行っていない。準備branchには資料のみを加え、保存版の実装やmainを追従mergeしていない。

実際の競合は `native/src/models/h3/options.h` と `pipeline.cpp`。optionsでは共有schedule関数と新latent-upscaler parserの両宣言を保持した。pipelineでは共有scheduleへの集約を保ちながら、新upstreamのログ抑制付きresolver、modern upscalerの検証と、既存FP16拒否を両方残した。競合を旧版全体で上書きしていない。

auto-mergeされたCMake、doctor、公開header、engine、sampler、options、stages、CPU tests、racecheckも実callerまで確認した。upstreamの71変更path中、重複11ownerを監査し、残り60fileは固定baseとbyte一致する。preset replay、latent upscaler/SelfLift、追加CLI option、preview/serve/output、VRAM、group norm/conv、Windows LoRA fixture修正、seppia更新を保持した。

PRの106file中92fileは旧候補blobと一致し、11fileは上流周辺変更に対して元のPR追加/削除行を保持する。今回の独自差分は3file、35行増だけである。SM70の単一admission境界にlatent upscale・stop/resume・decode offの明示拒否を追加し、実C APIの回帰と英語support説明を加えた。追加機能・最適化・新kernelは実装していない。

公開ABIは新baseから導出したv5・21 exports。追加 `h3_get_audio_latent` は保持し、SM70では仕様どおり空のoptional latentを返す。decoded stereo PCMは従来どおり出力する。旧20 exportsの値を新baseの期待値に流用していない。

## 再生成・品質・性能

入力は依頼書のexact toy boat（既存CC0 prompt、Eros INT8、640x1152、141f、24fps、8step LCM、CFG1、shift 12/3、指定knots、seed702026、Dense、参照/LoRAなし）。4つの既存modelファイルのSHA256を再取得し、旧manifestと全件一致した。promptも同一である。

| Metric | Old candidate (historical) | Updated candidate (fresh) |
|---|---:|---:|
| Full process | 452.096 s | 452.809 s |
| CLI render/output interval | 451.539 s | 452.190 s |
| Text encode | 2.907 s | 4.929 s |
| DiT | 414.064 s | 413.267 s |
| Video + audio decode | 32.337 s | 32.302 s |
| Peak PID VRAM | 27,454.000 MiB | 27,454.000 MiB |
| Peak RSS | 19,991.980 MiB | 19,992.010 MiB |
| Measured reads | 1,120.030 MiB | 5,260.350 MiB |
| Swap / VRAM leak / orphan processes | 0 / 0 / 0 | 0 / 0 / 0 |


MP4自体・全141frameのdecoded RGB24・全PCM-f32が旧候補とbit一致した。RGB/PCM hashは旧receiptとも一致し、全frame非blank・動きあり・PCM有限を確認した。品質差の修正は不要。静止strip/cropは確認済みだが、native全編の本人視聴はPendingで、旧stock-VAE版の視聴承認は代用しない。

計測前にfresh Release buildを完了させ、計測中に検証buildを開始していない。GPUは専用lockで直列化した。host全体の雑音・OS cache coldを保証しておらず、単発測定を統計的な速度改善とはしない。旧452.096秒や別算術/RNG/境界のComfy1569.344秒を新実測へ付け替えていない。

## 今回のゲートと旧証拠の継承

| Gate | Current result |
|---|---|
| Same-configuration modern Release build | Base/head PASS; CUDA12.9/GCC14, default86/89/120 plus compiler-selected120f specialization |
| Release CPU CTest | Base 67/67, candidate 68/68, skips 0 |
| SM70 fresh build / install / CTest | PASS, 8/8 (2 CPU, 6 L0), skips 0 |
| C ABI / CLI / shared / alias / static | Frozen-base `h3_*` ABI v5; all 21 exports and seven struct sizes match; nine C11 shared/alias/static consumers PASS; installed CLI/doctor/licenses verified; doctor keeps the existing support=untested tier |
| Strict style / perf / diff | PASS, no violations; all 106 submitted paths and source identities audited |
| SM70 spills | PASS: hot 0, existing allowlisted cold 1, 198 kernel-arch entries |
| Modern strict spills | FAIL on both: hot 17/cold 18; all 35 complete spilling records identical, newly spilling records 0 |
| Modern Release host warnings | Both 2; normalized warning records identical; zero-warning gate not passed |
| SM70 GPU sanitizers | 6/6 suites under memcheck/initcheck plus 12/12 racecheck/synccheck PASS; full real request normal/memcheck/initcheck/synccheck PASS; errors/hazards/skips 0 in completed runs |
| Changed API boundary | Real-engine admission/getter/failed-geometry/free harness passes all 4 tools; it executes no model kernels and is not queued cancellation/retry proof |
| Extended full-request racecheck | NOT COMPLETED, intentionally stopped after an oversized unchanged-compute run; exit 9 and tool termination error retained, never Pass despite zero displayed hazards. Kernel proof comes from exact-source/fresh six-suite evidence; changed boundary and actual cancel/retry receive separate completed checks |
| SM70 host ASan/UBSan/LSan | Fresh default 8/8 plus changed request caller PASS, leak detection enabled, no suppressions |
| Linux CPU ASan/UBSan/LSan | Base 67/67, candidate 68/68 PASS, skips/runtime reports 0 |
| Linux CPU TSan | Base 67/67, candidate 68/68 plus 4 stress targets  × 5 runs per revision PASS, diagnostics/skips 0 |
| WSL ASan/UBSan/LSan | WSL bounded 4-test subset: each revision 1 Pass/3 LSan Fail/0 skips; all failures (including new upstream latent_upscaler_cpu) match the fresh driver-only 49,785-byte/4-allocation signature, candidate-specific delta 0. This is not a current full WSL suite count. |
| Fresh mutation proof | 5/5 detected: each new refusal term and empty getter; original90 retained with original identities |
| Full native CLI / decoded preservation | 452.809s; MP4 container and every decoded RGB24/PCM sample bit-exact to old candidate; finite/nonblank/moving checks PASS |
| Same-input TE/VAE oracles / repeat2 | Inherited with source/test/binary hashes and scope rationale; no relabeling as new measurements |
| House review | Refreshed Simplicity/Maintainability/Extensibility and Unslop106/106; source APPROVE; merge gate gaps remain |
| Modern GPU / official golden / full-model graph / canonical A/B / native Windows / Nsight | NOT RUN: required hardware/assets/toolchain unavailable; no waiver |
| Full-native owner audiovisual acceptance / CLA | PENDING owner; no posting, signature or public media upload |


compiler warningはReleaseがbase/headとも2件、ASan/UBSan buildが203件ずつ、TSan buildが3件ずつで、構成ごとに正規化recordが一致した。modern strict-hotはhot 17/cold 18の全35recordが一致し、追加spill0でもFailのまま。WSLは選択4試験で各1 Pass/3 LSan Fail、同じ49,785 bytes/4 allocations、抑制なし。旧10件を新全suiteの失敗数にしていない。広すぎたfull-request racecheckは1689.49秒・exit 9で中断し、partial logのhazard0をPassに扱わない。計算部の証拠は同一source/testと完了済み6 suiteに対応付けた。変更境界の実API harnessは4 toolsで通過したがmodel kernelを実行せず、queued cancel/retryやfull-model raceの証拠ではない。実requestのnormal/memcheck/initcheck/synccheckとhost ASanは別途通過。full-request memcheckに --leak-check fullは付けておらず、メモリアクセス検査として表示する。リーク/cleanupはfresh CLI、6 suiteのfull device leak check、host LSanと旧repeat2の対応付き証拠で示す。 SM70 Releaseのhost warningは0、fresh host sanitizer buildは19件で、zero-warning達成とはしていない。

変更のないW8A16/W16A16、head別Dense、FP32 state、native TE/video/audio VAEの数学とtest blobは旧候補と一致する。元の測定SHA・binary/test hash・数値基準を保持し、同一conditioning TE relL2 .00012548343594/cos .99999999257、同一latent video74.13001647dB/SSIM .99998751176、audio relL2 1.1310e-6、既存90 mutation等を継承した。これらを新候補で再実測したとは表示しない。

通常SM70のDensePipeline classとlifetime policyは不変で、shared engineの追加空vectorは新機能として使用しない。Maintainability監査でも重要な全pipeline寿命変更なしと確認したため、旧profile_mem repeat2（全生成計4本、64 GiB cap、warm writes 12.68/12.71 MiB、VRAM leak0）を元のidentityで継承し、fresh CLI cleanupと実request cancel/retry/freeで統合差分を検査した。変更理由なく全実験を反復していない。

Simplicity/Maintainability/Extensibilityを並列に再監査し、BIG_CHIEF_UNSLOPで全106fileのreview identityを確認した。source/packaging APPROVE、未実施hardware等によるmerge判定は別でREQUEST_CHANGES。旧raw/row/LSE探索保留・公式oracleの基準も維持した。誤差・spill・sanitizer許容値を緩めていない。

## 最終upstream観測・投稿判断

2026-12-11T11:35:30.958620+09:00 のread-only HEADは `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`。固定baseから3 commits / 515 changed paths進み、namespace/public header移行を含む。merge-treeではCMakeLists.txt、doctor.h、codecs.cpp、dit_embed.cu、dit_embed.h、core_arena.cppの6競合。重大な新規競合のため **Draft投稿推奨は保留**。新revisionのbuild/実測・適合性は未検証で、このタスクでは再統合していない。開始時の固定SHAで区切り、無限追従しない。詳細は `pr1-final-sync-results/upstream-final.json`。 最新source headerは include/tela/engine.h、tela_* declarations、`TELA_ABI_VERSION 5`へ移行している。今回のh3_*21 exports/ABI5の実測は固定baseと候補だけに適用し、857a995とのbinary互換性を主張しない。

**推奨: 投稿保留。新upstreamの重大6競合とnamespace/public API移行を未検証のまま投稿しない。固定baseのレビュー資料は整備済みで、次回の追従範囲は本人判断とする。追加機能の開発は条件にしない**

レビュー判断用の候補・本文・証拠・視聴素材は揃った。CONTRIBUTINGの適用pre-PR gateはDraftでも自動免除されない。sm_86/sm_89/sm_120実機、公式H3_DATA/golden、必要canonical LoRA/assets、full-model CFG1/CFG2 graph、native Windows/MSVC、Nsight/SOL、不合格のspill/warningとWSL LSan、本人視聴・CLAは残る。利用可能環境だけで実施し、課金GPU・toolchain導入・大容量model download・外部連絡は行っていない。追加Ref2VA等の完成を投稿条件にしない。

## 提出物・照合

- [英語PR本文](pr1-draft-en.md)、[英語検証資料](pr1-evidence-en.md)、[ゲートと再現CLI](pr1-gates.md)、[branch map](pr1-branch-map.md)。タイトル案は従来どおり `Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference`。
- [機械可読manifest](pr1-final-sync-results/verification.json)、差分全件source map、旧証拠対応、監査記録、実行command/log hash。旧準備報告・manifestはそのまま保持。
- mandarin `work/volta/pr1-final-sync/review/index.html` にMP4/WAV、左右比較、5frame strip、1:1 crop。実path・hashはmedia manifest。Gitへ媒体・raw tensor・重み・binary・巨大logを含めていない。
- [本家mainとの比較](https://github.com/sfumato-ai/tela/compare/main...maestro-mu:pr/volta-sm70-t2va?expand=1)。headはforkの実提出branch。比較ページは本家mainが後で進むと変化するため、固定SHAとsource mapを併記した。

CLI/shared/static/install/alias/doctorとライセンス同梱を確認した。差分全件の秘密・巨大file・個人設定・内部path監査は検出0。1Cat/CUTLASSの固定revision、tracked clean状態とBSD3 notices、BUSL/CLAの扱いを維持する。CLA本人確認事項は原著性・第三者権利・勤務先の権利と再ライセンス等の契約条件であり、本人の判断と署名を残す。

候補と資料は指定fork branchへ通常commit/pushし、remote SHAと保護refを照合する。準備資料commitは自己SHAを内包できないため、push後の正確なSHAは完了返信とignored `work/volta/pr1-final-sync/git-result.json` に記録する。本家への投稿・コメント・CLA署名・公開媒体uploadは行わない。

doctorの実記録は [doctor.json](pr1-final-sync-results/doctor.json)。正常終了しSM70 model capabilityは利用可能だが、既存profileのsupport表示は `untested` のまま保持した。これを全機能のsupport昇格とはしていない。
