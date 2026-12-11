# PR1 Namespace / public API移行 — 投稿前の限定作業

2026-12-11 JST。依頼者は前回最終追従の結果を承認し、今回のNamespace・公開API移行に限定した対応を承認した。**これを投稿前の最後の互換性作業とする。** Draft PR投稿、コメント、CLA署名、公開媒体uploadは別途本人承認。SM86/89の実機検証はまず本家側に協力をお願いする方針で合意済み。課金GPUを借りない。

## 1. 固定点と範囲

- 検証済み候補 `pr/volta-sm70-t2va`: `1c02110bad18a7e6bd49c61b697b4c7642a7779b`、旧base `78240f65a14f3ca046b8333a3e483870b4f462c7`。
- 今回の統合対象を **`857a995cb65c48ee4844c1ce7ee79fb9facc63ad`** に固定する。旧baseから3 commits / 515 changed paths。依頼書作成時にmainと一致確認済み。開始時にさらに新HEADが存在しても今回のbaseを動かさない。終了時はread-only観測のみ。
- 保護ref `feature/volta-sm70` と `feature/volta-ref2va`: `38a2566ca4577f383fe3019eaaa85592d1e5df2f`、変更禁止。
- 作業記録: `feature/volta-t2va-pr`。
- 旧証拠: [最終追従報告](pr1-final-sync-report.md)、[英語本文](pr1-draft-en.md)、[英語証拠](pr1-evidence-en.md)、[ゲート](pr1-gates.md)、[最新観測](pr1-final-sync-results/upstream-final.json)。

今回のゴールは本家の命名移行に適合したSM70 T2VAを保全し、レビューを開始できる状態にすること。追加機能、数学変更、性能最適化、過去の探索・全実験の再実行を禁止する。Ref2VA/I2V/FL2VA、LoRA、CFG2、W4A16、Spark、upscalerは後続開発。

## 2. 移行

専用worktreeで旧候補を保存し、固定857a995を通常mergeして競合解消。広範なrenameと旧独自追加の衝突により適切なら固定baseから新branchを作り必要差分のみ移植（旧branch保持・理由記録）。force push/rebaseによる既存公開履歴書換え禁止。merge-treeで報告済み6 conflict: native/CMakeLists.txt、native/apps/tela/doctor.h、native/src/models/h3/codecs.cpp、native/src/models/h3/kernels/dit_embed.cu/.h、native/tests/cpu/core_arena.cpp。これに限定して自動mergeを正しいとは仮定せず、全重複ownerと追加ファイルを検査する。

- 本家の実diffから正確なrename mapを作る。root namespace h3→tela（モデルfamily h3等の意味のある名前は保持）、include/h3→include/tela、public h3_*→tela_*、H3_*→TELA_*の該当定数・macro・build option・target・library名・export map・test/harness。checkpoint schema、H3_DATA等の正規環境変数/互換alias、モデル名・family、ファイルパスを無差別置換しない。本家の変換と新しいCMake/CI/release規約を読む。
- 固定baseの public include/tela/engine.h、TELA_ABI_VERSION 5、tela_* declarations、tela_w4a4等を正本とする。engine C API全exports/struct size/offset/alignment、C11 consumer/shared/static/install/doctor/CLI、Windows export macroをbaseと比較する。旧h3_*21 exportsの証拠は旧revisionのもの。新baseから実値を導出し、勝手な旧API aliasや新ABI bumpを加えない。本家が維持するaliasのみ保持。SM70未対応entryの安全な拒否・optional audio latentの空値・decoded PCM・cancel/ownershipを維持する。
- CMakeの現行TELA_TESTS等に合わせ、SM70専用closureとCUDA12.9制限、依存固定SHA/clean checks/BSD3 noticeを維持。旧H3_VOLTA_*等の新規optionの名称も本家規約に合わせて一貫させ、docs/CLI/harnessを更新。既存H3_DATA等の意味ある環境変数は本家に従う。SM70とmodernの混在buildを無言で認めない。
- FP32 state/A16 GEMM/head別Dense Attention、共有Arena/Slots/Ring、TE/Video/Audio VAE、samplerの数学を維持。rename以外のアルゴリズム変更なし。必要な互換修正は最小限。正規化rename mapによる比較で計算式・tensor layout・launch形状・rounding・precision・memory policyが保存されたことを確認。生source hashがrenameで変わるため旧kernel evidenceを単純hash一致と称さない。差分の実分類（mechanical rename / ownership / actual behavior）を報告。
- 現行upstreamのCONTRIBUTING、AGENTS、CODING_STYLE、PERF_ENGINEERING、PR template、House、CLA/noticeを固定版で読む。旧sm70成果保存、内部記録・個人設定の提出除外、third-party権利・秘密・巨大file監査を維持。

## 3. 再検証を絞る

すでに旧1c02110で452.809秒、VRAM27,454MiB、旧候補MP4/RGB/PCM全bit一致、SM70 CTest8/8、CPU base67/head68、Linux sanitizer/TSan、旧90＋新5 mutation、spills SM70 0 hot/modern base=head17 hotを取得済み。旧数値は歴史的証拠として元identityを維持する。

今回の必須:
1. 固定新baseと候補のmodern同条件Release build（CUDA12.9/GCC14）、CPU CTest、SM70 fresh build/CTest/install、CLI/doctor、C11 API consumer/export/struct、strict style/perf/diff、全target arch spill（同base比較）、必要な警告比較。現行test名・cmake optionを使用。新baseの既存Failを勝手にPASSにしない。
2. 変更箇所の実API admission/ownership/failed set/free/cancel/retryと対応するCPU/GPU regression、必要なASan/UBSan/LSan・TSan、multi-warp kernelのracecheck/synccheck/memcheck/initcheck基本suite、変更した境界のmutation。機械renameでtestが落ちていないことを確認。過去のfull-request racecheckは中断exit9であり合格ではない。長大な全モデルracecheckを再び漫然と回さない。必要な場合は小さい実callerで対象を絞る。旧証拠を引き継ぐ際は元source/binary/test/環境とrename同等性・適用範囲を示す。
3. 通常installed CLIで公開toy boatを1本再生成（固定Eros INT8、640x1152、141frames、24fps、LCM8、CFG1、shift12/3、exact knots、seed702026、Dense、参照/LoRAなし）。旧1c02110とのMP4/RGB24/PCM-f32全比較、finite/非blank/非frozen、全process/TE/DiT/decode・VRAM/RSS/cleanup、実SHA/hashを報告。旧実測を新実測へ付け替えない。性能/品質が非劣化なら追加性能探索をしない。新native本人視聴が未承認ならPending。
4. House監査は今回の変更・最終提出差分の確認に限定。実source reviewとmerge gateを分離。旧公式oracle/Block49保留を保持。大規模な共通コード整理に着手しない。

modern実機sm86/89/120、公式golden/locked canonical assets、full-model CFG1/2 graph、Windows/MSVC、Nsight/SOL等の未実施は従来通り明示。新たな課金GPU、モデル/LoRA、system/toolchain導入はしない。pre-PR gate自動免除なし。現行本家方針とPR #235の経緯を確認し、既存modern GPU非劣化を本家のAmpere/Ada環境で検証してもらえるか丁寧に依頼する英文を用意する。協力の保証・合意を捏造しない。全gate完了/merge-readyと称さない。

## 4. 今回で投稿準備を区切る

終了時に最新mainのSHA、固定baseからの進展、merge-treeをread-onlyで観測する。新たな更新を理由に自動で別の追従作業を開始しない。固定857a995への移行を完了したかを評価し、最新との差は透明に開示。今後の追従はPRレビュー中に行う方針。新たな重大互換性問題や現行CONTRIBUTING違反の可能性がある場合も、具体的なリスクと投稿可否を本人に示し、勝手に投稿・gate免除・無限追従しない。最新HEAD一致そのものを投稿条件にしない。

準備branchの成果物:
- docs/volta/pr1-api-migration-report.md（固定base/head、rename map、競合解決、数学非変更、実測、検証、残gate、投稿判断）
- 更新した pr1-draft-en.md / pr1-evidence-en.md / pr1-gates.md / pr1-branch-map.md、旧資料はGit履歴・旧manifestに保持。
- bounded machine-readable manifestと変更分類、source/test対応、ABI/export、media/perf比較。必要最小限の再現command。
- 英語PR本文: タイトルは従来案、正確な新TELA API/CLI/build command、T2VA限定、Ref2VA等別PR、実測、未完gate、固定baseと最新観測、PR #235を参考にsm86/89の試験協力をお願いする短い段落。未達をチェック済みにしない。
- mandarin専用ignored review素材・本人視聴入口と添付予定一覧、実提出branchのcompare URL、CLA本人確認事項。本人承認まで本家への投稿・コメント・CLA署名・公開uploadはしない。

環境: mandarin/sweet専用worktree、GPU lock /tmp/tela-volta-phase2a.lock、既存OS/driver/venv/model/service/dirty treeを変更しない。公開fixture専用生成物のみ。私的output/history/chat/workflow/認証情報を閲覧しない。指定fork branchのみ通常commit/push、remote SHAと保存ref照合、force禁止。今回の作業終了後は次の機能開発や追加追従に自動続行せず、投稿判断に必要な結果を報告する。
