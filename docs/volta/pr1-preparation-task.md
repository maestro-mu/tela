# PR 1準備依頼書 — Volta SM70 / native T2VAを先行提出する

2026-12-11 JST。依頼者承認: PR準備を先行、Ref2VA等の追加機能は別開発。**本家への投稿・コメント・CLA署名はまだ行わない。**

## 1. ブランチと作業目的

共通の保存点: `38a2566ca4577f383fe3019eaaa85592d1e5df2f`（Phase 3B.2完了後の feature/volta-sm70 HEAD）。
- `feature/volta-sm70`: 成果保存・従来の実験履歴。変更しない。
- `feature/volta-t2va-pr`: 今回のPR準備・報告用。依頼書はここに置く。
- `feature/volta-ref2va`: 同じ保存点から分岐済み。Ref2VA開発用。今回変更しない。別承認後、並行開発可。
- `pr/volta-sm70-t2va`: 今回Codexが作成する実提出候補。最新の固定upstream mainをbaseとし、必要なproduction変更・関連テスト・利用者向け最小docs/noticeだけを載せる。作業記録や個人環境を提出しない。既存branchがあれば上書きせず内容とSHAを報告。

本家の実装・レビューに早く参加することを優先する。Ref2VA/I2V/FL2VA、Vision/Encoder、LoRA、W4A16、Sparkの完成をPR1開始条件にしない。PR1の範囲は実証済みDense CFG1/LCM T2VA SM70。PR2以降は参照入力、INT4、Sparkを別々にする。PR1の設計修正はRef2VAに必要な分だけ後から反映し、両branchを相互に無条件mergeしない。

目標: **早期にレビュー可能なDraft PR候補を用意し、必要な証拠・未検証項目・英語PR本文を揃える。** merge-readyとdraft-readyを明確に分ける。必須ゲートを勝手に免除しない。未実施のhardware testのために追加機能開発を始めず、依頼者が投稿可否を判断できる状態で報告する。

参照: [3B.2報告](phase-3b.2-report.md)、[native pipeline](native-pipeline.md)、[3A報告](phase-3a-report.md)、[3B.1報告](phase-3b.1-report.md)、[数値契約](numeric-contract.md)、[Prior Art](prior-art.md)。

## 2. Upstream First / 最新の提出条件

依頼書作成時のupstream mainは `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`。開始時に再確認して固定する。上流のCONTRIBUTING.md、AGENTS.md、docs/CODING_STYLE.md、docs/PERF_ENGINEERING.md、docs/HOUSE、BUILD（実path）、.github/pull_request_template.md、CLA.md、LICENSE、THIRD_PARTY_NOTICES.txt、canonical_scenes.mdを実際に読む。ルールの版・SHAを記録する。

- V100/SM70/Volta関連issue・PR・fork、既知issue #71、PR #235（SM75）、tlsneo、1Cat等を確認する。別実装やPRの現状、重複する設計・差分・メンテナーの要求を簡潔に報告。検索で見つからないことを競合不存在の証明としない。
- 本家の新しい変更との衝突、必要なABI/registry/CMake/allocator/kernel/Windows修正を確認。最新upstreamを丸ごとfork開発branchへmerge/rebaseしない。保存点は維持し、新しい提出候補だけに適用。
- 既存modern GPUへの影響を最小化。HouseのCode Judo、canonical ownership、typed boundary、runtime hardware dispatch、device ISA guard、atomic plan/commit、RAII、hot-loop disciplineを守る。今回の別source closureが妥当か、共通engine/pipelineとの重複を実コードで調べる。大規模抽象化・機能追加でPRを遅らせない。

## 3. 差分整理（最重要）

現在の開発branchには多数の実験、JSON、依頼書、ローカル設定がある。その全履歴をPRにしない。git log/diff --stat/--numstat/--name-status をローカルで完全取得（GitHub compare APIの300file制限に依存しない）。

1. 保存点を動かさず、upstream固定SHAから専用worktreeで提出候補branchを構築する。必要な変更を論理単位で移植し、不要な履歴・ファイルを持ち込まない。source/shared helperの移動と実ロジック変更を分離し、review可能な少数commitにする。
2. 候補の論理単位: (a) 共有ownerの抽出・build/SM70 capability、(b) A16 GEMM/norm/Dense Attention、(c) DiT/Slots/Ring/graph、(d) Native TE/VAE・engine adapter、(e) 適用test/利用者向けdocs/notice。実依存関係により変更可。移植結果の同等性を検証する。
3. 提出対象外: docs/voltaの内部依頼書・全量benchmark JSON/失敗履歴、個人用通知workflow・topic/secret・.vscode/ローカル設定、絶対home path、raw log/tensor/video/weight/binary、私的情報、使われないprobe/退役prototype。必要な再現harness・集約表・fixtureは最小化して相対path/環境変数を使用する。内部証拠は準備branchと専用localで保持し、消さない。
4. LICENSE/CLA/third-party: 本家BUSL-1.1を保持。1Cat/CUTLASS固定SHA・BSD3/notice/依存の取得方法・header closureを監査。旧tlsneo等のsource-availableコードを無断転載していないことを確認。THIRD_PARTY_NOTICES.txtへの必要追記、再現可能なclean checkout/build、無断downloadなし。GPL/LGPL静的link等の禁止を確認。CLAは依頼者本人が読む・署名すること。代理署名しない。
5. 開発用docs/voltaを排除した結果として必要なuser build手順・SM70条件/サポート表・unsupported errors・性能注記が失われないよう、最小英語docsへ移す。CUDA12.9までのSM70対応toolchain、Windows未検証、別buildの制限、固定外部依存を明示する。
6. git diff --check、秘密/個人環境/巨大file/外部権利の監査、source-to-candidate対応表、差分統計、reviewerが見る重要箇所を報告。force push禁止。候補branchはforkへ通常pushし、remote SHAを照合。

## 4. 先行PRのサポート範囲・技術的監査

PR title案: `Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference`

現在の3B.2では通常tela render/ABI v5 libh3.so、Eros INT8、Dense CFG1 LCM8、generated audio、Qwen3-VL text W8A16、native Video VAE FP16/Audio FP32が成立している。実証していない機能は明示拒否。Ref2VA/I2V/FL2VA、vision、video encoder、prefix/KV、LoRA、CFG2、別sampler/shift、forced/reuse audio、H3-Image、Spark/INT4/NVFP4/DWD、24GiB全pipeline等をサポート済みと称さない。限定T2VAのbranchで参照系の実装を始めない。

現行 `pipeline_dense.cpp`、`VoltaPipeline.cmake`、`gpu::capability`、registry/engine、typed trajectory/TE/decoderを重点レビューする。
- 同じfamilyで異なるbuild/registryを選ぶ構成とruntime device dispatchが本家のarchitectureに合うか。既存modern default/source/ABI/API/export/precision/presetを変更しない。必要以上に別pipelineを複製していないか。共通ownerの抽出によりmodern behaviorが変わっていないか。
- invalid option/unsupported featureの事前拒否、明示指定を無言で変更しないこと、raw input/packed request/shape/byte validation、device/stream/engine isolation、thread/concurrency、cancel/cleanup、C ABI例外封じ込め、graph cache/lifetime/sticky status、progress/reportingの正確性を実callerで検証。
- 現状の通常pipelineは50resident固定、TE全LM常駐、24GiB fullは拒否。3Aの47/35resident実績を統合版の成功と称さない。大きな新機能は延期し、未対応を安全に拒否できるか検査。
- 新nativeの映像/音声について依頼者の視聴承認はまだ取得していない。3B.1で承認済みなのはnative DiT＋stock VAEのtoy boat。新full-native動画は既存3B.2の視聴媒体を保持し、提出候補で再生成して比較する。

## 5. Draft-readyとmerge-readyの二段階ゲート

本家CONTRIBUTINGは適用pre-PR gatesを実行するよう要求する。Draftだから免除とはしない。未達/未実施は開示し、本家方針に従って依頼者が早期draft投稿可否を判断する。完了報告に投稿を阻む事項とmerge前残gateを分ける。

### 5.1 今回手元で必ず実施する

- 最新upstreamと候補を同じ利用可能toolchainで独立build。CUDA12.9/GCC14、SM70 SASS、modern sm86/89/120のbuild可能範囲（archのtoolchain合法性を確認）、通常CLI/shared library/install/C ABI consumer/exports、CPU CTest全件、SM70 L0/L1該当test。既存failure/skipを記録し増分を検査。
- strict style_scan/perf_lint、check_spills --strict-hot、compute-sanitizer memcheck/racecheck/synccheck、ASan/UBSan/LSan/TSan、profile_mem（repeat2/warm SSD writes/RAM cap/VRAM leak/oom/orphans）、既存mutationと実caller回帰。3B.2の85mutation、Volta10/10、CPU54/54等を出発点とする。既存modern hot4 Fail、WSL libcuda startup LSan10 Failは実upstream同条件baselineと比較して区別し、勝手に緩和/抑制しない。
- House BIG_CHIEF_UNSLOP、Simplicity/Maintainability/Extensibilityのレビューを実施。指摘を修正して必要test再実行。未解決の必須指摘を隠さない。
- 候補branchから通常tela renderで同一公開toy boatを完全native生成。既存の固定checkpoint、640x1152、141f、24fps、8steps、LCM/simple相当のexact knots、CFG1、seed702026、shift12/3、追加LoRAなし、Denseを使用。保存点の出力とのbit一致または差の根拠、RGB/PCM、TE/VAE oracle、実時間/VRAM/RSS/出力hash、連続2本/cancel/retry。新native視聴素材をmandarinへ安全に届ける。再現済みの旧数値を新候補実測と称さない。
- 目標500–600秒・品質。3B.2全process450.6637秒（OS cache warm）、TE2.699/DiT413.815/decode31.975秒、観測VRAM27.455GiB。旧Comfy1569.344秒は別run・乱数/precision/測定境界差あり。候補の実測と既存同一checkpointの比較を正確に提示する。本家mainがSM70非対応ならBeforeはUnsupportedであり、無限大speedupを主張しない。Comfyは参考比較として分離。TE relL2 .0001254834、同一latent Video PSNR74.13/SSIM .999987512、Audio relL2 1.131e-6は旧3B.2結果であり候補で検証。公式goldenの代替にしない。

### 5.2 別hardware/assetsを要する残gate

- 本家必須: sm86+sm89の同一GPU・before/after・同一canonical scene/seed/quant/LoRAの複数render、PSNR/SSIM/visual（5frame strip＋1:1 detail crop等の現行House要求）、Total/DiT/Encode/Decode、peak VRAM/RAM/SSD、公式Sage/flash/VAE/TE golden、full-model CFG1/2 graph bit-exact、target arch hot spill、sanitizer、Windows CUDA12.9/MSVC build/ABI/UTF8/CPU tests。最新版の適用条件を確認。
- mandarin/sweetで合法に利用可能な実機を先に棚卸しする。現代GPUを保有していると仮定しない。実行できる範囲は今回実施。未保有GPU/Windows/公式assetが必要ならNot run/Blocked、具体的なcommand、必要GPU/driver/toolchain/assets、比較base/head SHA、出力と判定閾値を記載した再現チェックリストを用意する。RunPod課金、新規モデル/LoRA取得、外部連絡は禁止。必要な費用・協力は依頼者の判断事項。
- Voltaの対応scope内smokeと、既存modernのcanonical非劣化を分ける。toy boatは独自CC0 smokeであり公式canonicalではない。Ref2VA未実装を理由に無断でcanonicalからref/LoRAを削らない。Dense比較なら双方Spark offのvariantとして記録。正式なcanonical/dual GPU gateは保持し、本家へのdraft本文に明示。SM70 T2VAの例外的なfixture運用は本家に提案する事項で、こちらで勝手に免除しない。

## 6. 英語PR本文と提出用資料

本家の現行 .github/pull_request_template.md と CONTRIBUTING.md の3必須section（What changed and why / Reproducible CLI & Parameters / Before vs After Proof）に従い、簡潔な英語draftを作る。機能の限定、SM70専用build/依存、modernへの影響、同条件比較の限界、未検証項目、CLA確認、今後のRef2VA/W4A16/Sparkは別PRを明記。PR1の価値を「V100での初のnative T2VA実行」と実績で説明し、他開発者を批判しない。世界初・最速など未確認の主張禁止。

- exact build/CLI command（checkpoint/quant/size/frames/seed/sampler/knots/LoRA none/GPU/toolchain）を再現可能なpathで記載。
- L0数値比較表・同一latent VAE精度、native全生成実測とVRAM、before/after表（SM70 before unsupported、Comfy参考列は別）。測定環境とmethodを明記。
- PRに添付する公開toy boatの動画・5frame strip・1:1 cropを依頼者用専用local/mandarinに保存。公開投稿・外部uploadはまだしない。添付予定素材一覧を明記。個人情報/内部path/ログを公開しない。
- チェックリストは実際にPassしたものだけチェック。既存baseline Failと新規Fail/Not runを区別する。初回draftの可否、merge前必要gate、レビューしてほしいarchitecture論点を簡潔に示す。

## 7. 並行開発と成果物

Ref2VA用branchは保存点から作成済み。今回は変更・開始しない。PR準備とは別worktreeを使う。後にupstream reviewで共通基盤を変更した場合、修正commit・テストを一覧化し、Ref2VAへ反映するためのcherry-pick/merge計画を提示。PRがsquashされた場合は採用後upstreamから新しいRef2VA提出候補を作り、追加機能差分だけに整理する。PR1の採否で既存実装を破棄しない。

準備branch `feature/volta-t2va-pr` の成果物:
- docs/volta/pr1-preparation-report.md: fixed base/head、全差分統計、移植方針、upstream要求、先行実装確認、全gate、未解決指摘、Draft-ready/merge-ready判定、最小残作業。
- docs/volta/pr1-draft-en.md: 本家template準拠の英語本文（投稿はしない）。
- docs/volta/pr1-gates.md: 現行上流規則と実測の対応表、sm86/89/Windows等の具体的な再現手順、証拠への参照。
- docs/volta/pr1-branch-map.md: 共通保存点、準備/提出候補/Ref2VA branchのSHA、候補commit対応表、将来レビュー修正の反映手順。
- 必要なbounded manifest/テスト結果。既存成果・旧reportは保持。
- 提出候補 `pr/volta-sm70-t2va`: upstream baseの上の最小production差分、適用テスト、英語docs/noticeのみ。準備用依頼書・内部reportを含めない。両branchのremote SHA確認。

作業環境: mandarin編集、sweet V100、専用worktree/build、GPU lock /tmp/tela-volta-phase2a.lock。既存dirty worktree、ComfyUI/llama.cpp/venv/OS/driver/toolkit/model/常設serviceの変更・停止禁止。公開fixtureと専用生成物だけを使用。私的output/history/workflow/chat/認証情報・secretの閲覧/公開禁止。新規大容量download、課金、外部連絡、CLA署名、upstream PR作成・コメント・merge禁止。Gitはforkの指定branchのみ通常commit/push、main変更/force push禁止。

完了報告では (1)候補branch/固定upstream SHA/差分件数、(2)手元での実測・gate、(3)未実施とblocker、(4)英語PR本文・添付素材の場所、(5)Draft投稿の推奨可否とmerge前残作業、(6)Ref2VAへの影響を示す。**余分な機能を追加せず、投稿判断に必要な状態で区切る。**
