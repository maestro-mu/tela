# PR1 最終追従・投稿準備依頼書

2026-12-11 JST。依頼者はPR1準備の成果を承認し、最新upstreamへの一度限りの追従と投稿直前の再検証を承認した。
前提: [準備報告](pr1-preparation-report.md)、[英語本文](pr1-draft-en.md)、[英語証拠](pr1-evidence-en.md)、[ゲート](pr1-gates.md)、[branch map](pr1-branch-map.md)。

## 1. 目的と範囲

現在のNative SM70 T2VAを早期にDraft PRとして提示できる状態にする。Ref2VA、I2V/FL2VA、LoRA、CFG2、INT4/W4A16、Spark、latent upscaler/SelfLift等の機能追加を行わない。新upstreamで追加された未対応機能は明示拒否し、既存modern動作を壊さない。機能追加・全体再設計・追加最適化で投稿を遅らせない。

保存点:
- feature/volta-sm70 および feature/volta-ref2va: 38a2566ca4577f383fe3019eaaa85592d1e5df2f（変更禁止）。
- 検証済み提出候補 pr/volta-sm70-t2va: 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3（旧実測452.096秒、106files、+8943/-816、4 commits）。
- 旧固定upstream: 33e2ec1f4055d247b93fad6ae9064147fcc39a1e。
- 依頼書作成時の最新upstream: 78240f65a14f3ca046b8333a3e483870b4f462c7（旧baseから5 commits）。
- 準備報告branch: feature/volta-t2va-pr。

開始時にupstream/mainを一度fetchして実SHAを固定し、変更点を棚卸しする。そのSHAで今回の作業・baseline・検証を完結する。途中のupstream更新を追い続けない。終了時にはread-onlyで最新HEADと差/競合の有無を確認し、未検証更新を報告するだけ。重大な新規競合がある場合は投稿判断を明示的に保留する。無限追従ループ禁止。

## 2. 追従作業

専用worktreeで旧候補SHAを保護し、pr/volta-sm70-t2vaへ固定upstreamを通常mergeする（履歴書換え・force push禁止）。mergeが不適切なら新規クリーン候補branch pr/volta-sm70-t2va-refresh を固定baseから作成し、旧4コミットの必要差分を移植する。既存候補を消さず、採用したbranch・理由・base/headを報告。提出差分には内部資料を混ぜない。

作業前に最新版CONTRIBUTING、AGENTS、CODING_STYLE、PERF_ENGINEERING、PR template、House、CLA、LICENSE、noticesを再確認。既知issue #71、PR #235、SM70/Volta/V100関連公開PRを確認するが、競合開発者を非難しない。先行コードの無断転載禁止。

特に以下を検証する（前回報告の2競合はd8f1785時点のみ。最新で競合が2件に限定されるとは仮定しない）。

- native/src/models/h3/options.h、pipeline.cpp、options.cpp、dit_sampler.cpp、stages.h、CMakeLists.txt、engine.cpp、doctor.h、engine.h、racecheck.sh等の実diff/merge-tree。auto-mergeも意味論を確認。
- upstreamのlatent upscaler/SelfLift、preset replay、追加CLI option、engine/public C API追加、preview/serve/output、VRAM、group norm/conv、seppia更新等を保持。SM70の未対応upscale等を無言で無効化しない。現行公開ABIバージョン・struct・全exportsを新baseと比較し、以前のABI v5/20 exportsをそのまま期待値に固定しない。
- modernのupscaler等をSM70 source closureに混入させず、CLI/shared/static/install/alias/doctorを現行baseに合わせる。新しいpublic entryの未対応時エラー、option validation、cancel/ownership/geometry/pack/graph/precision/defaultを実APIで検査。新baseのtests/CMake/racecheck対象追加を落とさない。
- 既存W8A16/W16A16、head別Dense Attention、FP32 state、共有Arena、Native TE/VAEの数学は維持。旧独自raw/row/LSE保留と本家oracleを保持。新たな数値問題が発生した場合のみ最小修正し、原因を記録。
- 既存固定1Cat/CUTLASS/BSD3 notices、BUSL/CLA、source ownership、minimal docsを維持。差分全件の秘密・巨大file・個人設定・内部pathの再監査。upstream main/fork mainは変更しない。

## 3. 必要最小限の再検証

旧候補で十分な試験を実施済みである。今回の変更に応じた再検証を行い、既存証拠の無条件使い回しも全実験の漫然とした再実行も避ける。

- 固定新baseと更新候補のmodern CUDA12.9/GCC14 build（同arch・同構成）、CPU CTest、SM70 fresh build/CTest/install、ABI C consumer/exports、style/perf/diff check。新baseでの既存hot spills/host warnings/WSL LSan等を再計測し、同一recordで比較。以前の17 hot/10 LSanを新baselineと断定しない。
- 変更に関わるSM70実caller、unsupported option/新API、C API failure/cancel/retry、memcheck/initcheck/racecheck/synccheck、ASan/UBSan/LSan/TSan、mutationを実行。全新/変更multi-warp kernelに適用gate。変更のない旧証拠は対応するsource/binary/test hashと適用理由を示す。旧結果の実測SHAを書き換えない。
- 更新候補から実toy boat（CC0、Eros INT8、640x1152、141f、24fps、8step LCM、CFG1、shift12/3、exact knots、seed702026、Dense、追加LoRAなし）を通常CLIで再生成し、旧55bb9b5のdecoded RGB24/PCMと比較。全process wall、TE/DiT/decode、peak VRAM/RSS、cleanup、有限性を記録。bit-exactでない場合は差の原因・局所oracle・視聴素材を報告。実全pipelineの重要lifetime変更があればprofile_mem repeat2/連続renderを再実施。旧452.096秒は比較対象であって新実測ではない。別条件のComfy 1569.344秒を同品質速度比と称さない。
- House BIG_CHIEF_UNSLOP、Simplicity/Maintainability/Extensibilityは更新差分を再監査し、具体的な問題を解消。全diffのreview identityを確認。投稿可能性とmerge-readyを分ける。

sm86/sm89/sm120実機・公式H3_DATA・canonical LoRA/assets・native Windows/MSVC・Nsight等の不足は既存pr1-gates.mdに記載済み。今回は利用可能な環境だけで検証し、課金GPU、toolchain導入、大容量download、外部連絡をしない。実機未検証をPassにしない。本家pre-PR要件はDraftでも自動免除されない。最新の適用ルールと未達を本文・gate表で明記し、メンテナーにレビュー開始を求めるかを依頼者が決める。

## 4. 提出パッケージの更新

準備branchのみで以下を更新し、旧報告・計測は履歴として保持する。
- docs/volta/pr1-final-sync-report.md: 新base/head、全競合と意味論解決、新規/旧gate、再実測、最終upstream観測、残blocker、Draft投稿可否の推奨。
- pr1-draft-en.md、pr1-evidence-en.md、pr1-gates.md、pr1-branch-map.md: 最新候補の実SHA/測定/依存/ABI/正確な再現CLIへ更新。旧資料への参照を保持。タイトルは既存案。T2VA限定、Ref2VA等別PR、未検証・既存Failを明示し、world first/fastest等を主張しない。
- 最小の再現manifest、差分/テスト/監査記録、新旧の対応表。提出候補branchにはproduction/必要tests/英語docs/noticesだけを置く。
- 比較用MP4/WAV、5-frame strip、1:1 crop、hashと実pathをmandarinの専用ignored work領域へ保存。本人視聴が未完ならPending。3B.1視聴承認はnative DiT＋stock VAEのtoy boatのみであり、新native視聴を代替しない。旧候補と出力bit一致なら視聴素材再利用の根拠も記載する。
- 本家比較URL（base main / head maestro-muの実提出branch）、投稿用英語本文、添付予定資料一覧、CLA本人確認事項を完了報告に揃える。PR作成・コメント・署名・公開uploadはまだ行わない。

## 5. 環境・完了

mandarin編集、sweet V100、専用worktree/build、GPU lock /tmp/tela-volta-phase2a.lock。既存OS/driver/venv/service/model/dirty worktree変更禁止。公開fixtureと専用成果物のみ使用。私的output/history/workflow/chat/認証情報の閲覧禁止。公開repoへ媒体/生tensor/重み/巨大log/個人設定を入れない。指定fork branchへ通常commit/pushしremote SHAを照合。feature/volta-sm70/feature/volta-ref2va/mainは変更しない。

完了報告冒頭: (1) 新base/候補SHAとbranch、(2) 実際の競合・解決内容、(3) 新native生成/旧候補一致/時間/メモリ、(4) 手元gateと未実施/既存Fail、(5) 本文・視聴素材・比較URL、(6) Draft投稿推奨と残merge gate。追加機能の完成を投稿条件にしない。途中の上流更新に追従し続けず、一度の固定base統合で区切る。投稿は依頼者の明示承認後。

以上。
