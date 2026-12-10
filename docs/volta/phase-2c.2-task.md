# Phase 2C.2 作業依頼書 — 実Activationに基づく数値精度契約の再設計

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 2B改報告](phase-2b-rework-report.md)、[Phase 2C.1報告](phase-2c.1-report.md)、[Attention契約](dense-attention-interface.md)、[BF16 bridge](bf16-bridge.md)、[Prior Art台帳](prior-art.md)、[メモリ・性能管理](memory-performance.md)、[性能モデル](performance-model.md)。

## 1. 依頼者の承認・目的

Phase 2B改のGEMM production化、先行比較、メモリ削減の成果を保持する。次のPhase 2D全面統合へ進む前に、実Activationで判明した数値admission拒否を解決する。

依頼者との合意:

- upstreamメンテナーが要求する数値精度、oracle、品質、回帰の条件は厳守する。勝手に緩和しない。
- **我々が独自に設けた誤差閾値は、実測と生成品質に基づき見直してよい。** すべての有限浮動小数点入力で最悪誤差を保証すること自体を目的としない。
- NaN/Inf、実際のoverflow、破損metadata、非対応shape、計算不能な値域等の検出・明示的失敗は維持する。通常の量子化/丸めによる近似誤差と区別する。
- AttentionおよびA16 GEMMの実出力を独立FP64/FP32参照で評価し、独自の過度な拒否条件を診断・厳密試験用policyへ分離する。
- 高精度fallbackの大規模実装は、必要性と容量・性能が実証されるまで作り込まない。
- 最終生成品質はPhase 3で評価する。本フェーズの合格を生成品質合格としない。

目標は「通常の実モデル入力を、必要な精度で、安全かつ高速に計算できるコンポーネント」である。1Catベースの長L Dense Attention、W8A16＋FP32状態、既存reference経路、L≤128の専用最適化不要、Memory–Performance Co-optimizationの方針を維持する。

今回は数値契約の調査、限定的なpolicy/production変更、実Activation検証、必要最小限の予備経路の比較を承認する。全面nn/model統合、full DiT/動画生成、全scheduler、Spark、upstream PR投稿、広範なkernel最適化は範囲外。

## 2. 上流・先行実装の数値精度契約調査（必須）

Prior Art Firstに従い、開始時のupstream main、PR #235、tlsneo、1Cat等の固定SHAと更新状況を確認する。関連ファイルの実コード・テスト・メンテナーの明示要求を根拠とする。

- upstream tela: Attention、BF16/INT8 GEMM、Flash/GQA、norm/RoPE、quantization、CUDA Graph、canonical生成品質テスト。tests/l0、tests/l1等の比較指標、oracle、入力分布、shape、許容値、finite条件、PSNR/SSIM等を確認する。baselineの量子化誤差に対する比較かFP64絶対参照か、bit-exact条件の対象を明記する。
- upstream docs/CODING_STYLE.md、PERF_ENGINEERING、HOUSEの数値・性能・保守要件、PR #235/#71の関連発言。PR作者の独自testとmaintainerの必須要求を混同しない。
- tlsneo W8A16/FP32 Norm/WMMA、1Cat Sm70 FMHA、PyTorch CUTLASS SDPA、ComfyUIの実行経路の値域対策、半精度変換、softmax/PV、runtime guardとtest時oracle。コードで確認できない仕様は未確認とする。
- 我々のPhase 2C.1で追加された各admission bit・数値閾値、Phase 2B改A16 pack/finish guardの来歴・目的・実行費用を列挙する。

成果物に以下の対応表を作る。

| 項目 | 根拠（repo/SHA/file:line） | 適用対象 | upstream必須 / 先行例 / 我々独自 | runtime拒否 / test oracle / 診断 | 今回の扱い |
|---|---|---|---|---|---|

upstreamが明示していない閾値を公式条件と称さない。逆に、明示された既存テスト基準を我々独自として削除しない。異なる演算/量子化/参照の数値基準はそのまま転用せず、Voltaの同等契約を説明する。上流の追加要求が見つかった場合は優先し、満たせないものは残gateとして報告する。今回mainへの無断merge/rebase・外部連絡は行わない。

## 3. 現在の拒否問題を再現

Phase 2B改では公開Eros/ComfyUI、CC0 toy boat、seed702026、640×1152、141 frames、8 steps、LCM/simple、CFG1を使用した。step0/3/7 × block0/24/49のpost Norm/RoPE QKVで、head0・17 query×全keyの実Component admissionは0/9合格だった。

- status80（conversion_loss16＋precision_loss64）8件、status64 1件。
- 全56headのV変換診断max abs 0.0134〜0.24994（診断scaleはactual componentと同一とは限らない）。
- 無guardの独立FP64演算＋half量子化診断のrelative L2は0.00687〜0.03966%。この値はnative kernel出力ではない。
- quantize_values の絶対誤差0.001、narrowのrelative error、error_budgetのQK logit誤差およびV peakとの積、semantic leafのprobability_error等が独自admissionに含まれる。現sourceで正確な式・bit・適用scopeを再確認する。

既存専用build領域の今回生成した9つのcaptureをhashとsource/model/seedで照合し再利用する。存在しない場合は公開固定fixtureの専用ComfyUI実行で再取得する。既存の私的output/workflow/history/chatにはアクセスしない。

変更前の実API、status、poisonを再現する。各拒否理由について入力分布、amax、scale、変換誤差、出力reference誤差、head/query別分布を取得する。診断式と実kernelの実測を混同しない。

## 4. 数値policyの限定再設計

### 4.1 必須の異常検出と近似品質を分離

native/src/kernels/attn/compat/prepare.cu、leaf.cu、component.*、compat.h、およびlinear/compat/a16.*を調査し、typed APIと既存のstatus契約を維持しながら必要最小限の修正を行う。

- hard failure: 非有限の有効入力/metadata、実際の表現・演算overflow、非有限出力、合法でないshape/stride/scale/weight/alias/容量、明示された非対応機能など。既存のmask/padding/空行LSE=-Inf等の合法値を誤拒否しない。
- approximate quality: 有限な半精度丸め、絶対誤差、保守的worst-case bound、極小項消失、相殺やsoftmax近似リスク。出力参照と実分布で評価し、必要ならdiagnostic/warningにする。閾値を超えたというだけで、通常の有限入力を必ずNaN poisonする必要はない。
- 真のrange lossと通常の丸めを区別する。有限raw値のhalf化がInf/NaNになることを放置しない。scaleで回避できない場合は明示失敗または実装・検証済みの合法な予備経路へ移す。
- 旧strict policyをreference/adversarial試験用に保持し、旧失敗fixtureの期待結果を消さない。通常推論向けpolicyとstrict/diagnostic policyの選択、status/warning bitの意味、callerの処理を明文化する。新しい警告を既存のfatal statusと混同させない。
- 数値精度のtest oracleを弱めることと、runtime拒否条件の合理的見直しを区別する。変更前の厳格oracleとupstream必須gateは保存する。
- 通常経路で無条件のFP64全量診断、host sync/download、大きな追加scratchを要求しない。診断モードの費用はproduction予算と区別する。
- 既存1Cat fast full leafとsemantic leafを維持する。QK scaleはsoftmax前、V scaleはPV合算前または共通scaleの出力時に復元する。scaleが必要な場合に高速経路を誤選択しない。
- CUDA Graph、stream、device、scratch/lease、非同期status通知を維持する。警告/失敗の混在、graph replayでのstatus reset、失敗後の再実行を検証する。

実験で確認した近似範囲を超えて「任意の入力の精度を保証」と記述しない。実用的な通常policyを採用する根拠は、上流の契約、実native出力oracle、異常系試験、性能・容量比較の組合せとする。単にguard全削除、全入力clamp、NaNをゼロへ置換する方法は禁止。

### 4.2 実ActivationでAttentionの出力を検証（最重要）

変更前strict、変更候補の通常policy、独立referenceを比較する。9件のcaptureを全件使用し、実際のproduction C++/CUDA APIから正常出力を取得する。旧無guard診断だけを合格根拠にしない。

- FP64 QK/softmax/PV、必要に応じFP32 referenceおよびprepared-half FP64 referenceで、入力変換誤差とkernel演算誤差を分離する。
- 既存head0/17query×全keyの全9件に加え、取得可能なら全56headの層別query（先頭・中央・末尾・wide range・外れ値・音声/動画/テキストを区別）×全keyで比較する。全長のnative Attention実行・全出力finite scan、層別referenceが可能なら実施する。大きなN² scoreをmaterializeしない。
- raw FP32/BF16、post Norm/RoPE捕捉とraw QKVを混同しない。post Norm/RoPEには再norm/RoPEを適用しない。未取得のtensorについては明示する。
- relative L2、max abs、p99、head/row別誤差、near-zero absolute error、LSE、finite/NaN/Inf、admission bit、warning、scaled/unscaled leafの選択を記録する。大きいheadの誤差で小さいheadの失敗を隠さない。
- upstream数値基準と既存oracleに対する結果を示す。未定の新基準は実験前に根拠・判定方法を固定し、失敗を隠すために事後緩和しない。見直しが必要なら旧新の結果と理由を両方残す。
- 9件全てが通常policyで正常・妥当な誤差となることを目指す。実出力が不良なら受入れだけを成功扱いせず、原因を特定する。未解決の場合は限定的fallback案とコストを提示する。

ComfyUI由来のactivationはtela W8A16の全step trajectoryとは異なる。本試験が全DiT・生成品質を保証するとはしない。Phase 3A/3Bに本モデルのactivation/動画・音声品質gateを引き継ぐ。

### 4.3 A16 GEMMのrange guardも先に確認

Phase 2B改で実装したA16 packは変換相対誤差0.001、非有限、scale等を検査する。Attentionと同様の過剰拒否を統合後に発見しないよう、今回取得したGEMM入力統計/利用可能な実tensorで確認する。

- W8A16実重み・FP32/BF16実activation、W16A16に対応する実固定投影を可能な範囲で評価する。主要4投影、代表block/step、全K、層別row/column oracle。
- weight-only FP64/FP32 reference、元W8A8との差、通常/strict policyのstatus、丸め、relative error、finiteを区別する。
- 実tensorが無く統計だけの場合は取得方法を示し、合格と称さない。必要なら公開fixtureの追加hookで代表入力を採取する。
- 実験で過剰拒否が判明した場合のみ、同じ原則で限定修正する。production W8A16、prepared weight/lifetime、FP32 output直接書込みを保持する。新しいGEMM方式や全面nn統合へ範囲を広げない。

### 4.4 高精度fallbackの扱い

まず通常入力の出力精度と失敗頻度を評価する。必要性が確認された場合のみ、head/row/tile等の限定的なFP32 QK/PV、既存reference、細粒度scale等を小規模比較する。N² workspace禁止、32GiBの容量制約、非同期lease/graph、追加時間を含める。

fallbackを実装していない場合は成功を仮定しない。全AttentionのFP32化・常時厳密演算を既定とせず、必要性・品質・追加GiB/秒・発生頻度を提示して次の承認を得る。通常入力が十分な精度を満たすなら大規模fallbackを本フェーズの完了条件としない。

## 5. 検証・性能・メモリ

Phase 2C.1/2B改の既存semantic、FP64 oracle、adversarial、mutation、graph、sanitizerを回帰基準として保存する。従来strictで拒否する相殺・極小値・P underflow等のfixtureを削除せず、通常policyでの実誤差・警告・合法結果/明示失敗も別検証する。

- NaN/Inf、実overflow、異常metadata、無効weight、alias、capacity、mask/prefix/GQA/empty/LSEのhard failure/正常処理を検証。
- strict/normal/diagnostic分離、warningがfatal化しないこと、fatalが警告に降格しないこと、status reset、graph poison/replay、失敗→成功→失敗のmutationを追加する。
- 実C++ API、CPU54、Volta CTest5を出発点とする既存suite、Python、modern build、sm70 SASS/strict spills、memcheck/racecheck/synccheck、ASan/UBSan/LSan、memory profileを対象scopeで実施。modern全体の既存15 spillと新規退行を区別する。
- 前回同じ合成値・実日常4L＋highで、通常/strict/diagnosticの全invocationを比較する。kernel-only、transform/pack、range/admission、attention、finish、extra workspaceを分ける。実activationの異なるshape/scaleが引き起こすsemantic leaf費用を別測定する。L≤128専用最適化不要。
- Memory–Performance Co-optimizationを維持する。数値policy変更による削減/追加GiB、時間、常駐blocks、fallback reserve、診断バッファのlifetimeを比較する。新たな無条件同期や追加巨大bufferによる退行を避ける。
- 旧Q再利用、GEMM FP32直接output、same-stream lifetimeを保持し、変更前後の数値・bit-exact（同契約・同入力で要求される範囲）と容量を確認する。

Phase 2B改の標準margin1GiBの条件付き予算を基準とする。

| workload | 初期推定s | peak GiB | resident/50 |
|---|---:|---:|---:|
| practical-141 | 516.736 | 30.443 | 50 |
| practical-158 | 608.593 | 30.646 | 47 |
| daily-141 | 578.761 | 30.556 | 50 |
| daily-158 | 673.639 | 30.401 | 46 |
| high | 2149.290 | 30.562 | 10 |

実測したpolicy/guard/prepare/attention/GEMM時間とscratchを反映し、旧データ・モデル結果を保持する。退役したGEMM1.2倍・Attention1.3倍仮定を復活させない。実activationのscale/semantic/拒否/fallback頻度の不明部分を明示し、成功時の条件付き予算と未解決の失敗リスクを分ける。Comfy比2倍以上、500～600秒、メモリ制約・Paretoを評価する。Ref2VA/合成activationとEros Comfy実測のcheckpoint・生成品質差を残す。Sparkの未実装効果を加算しない。

## 6. 完了条件と成果物

| Gate | 完了判定 |
|---|---|
| N1 upstream | 数値契約と根拠の対応表、必須/独自を明確化 |
| N2 policy | fatalと近似診断の分離、通常/strict契約、必要最小限のproduction修正 |
| N3 real attention | 実capture全9件の実native出力と独立reference、合否・誤差分布・追加範囲 |
| N4 A16 | 実activation/統計でrange guard評価、必要なら限定修正、未取得範囲 |
| N5 safety | hard failure/semantic/strict回帰、mutation、graph、sanitizer、容量/stream/lifetime |
| N6 performance | 長L・実activation性能、追加/削減GiBと秒、更新予算、未解決事項 |

特にN3で実native出力が正常かつ合理的な精度でない場合は、Phase 2Dへの移行を推奨しない。N4の実入力が取れない場合は具体的な残gateを明記する。未実施・不合格を隠さず、単一fixtureで全モデルを保証しない。

成果物:
- docs/volta/phase-2c.2-report.md
- docs/volta/numeric-contract.md（upstream要求と我々のpolicy、根拠、受入れ・警告・失敗・oracle・残品質gateの台帳）
- docs/volta/prior-art.md、dense-attention-interface.md、bf16-bridge.md、memory-performance.md、implementation-plan.md、test-plan.md、README.md、performance-model.md の必要な追記。
- native/の最小変更と回帰試験、scripts/volta/の再現可能な検証、docs/volta/benchmarks/の比較manifest・source/model/log hash、phase-2c.2-input.json等の再計算可能なモデル。
- Phase 2C.1/2B改の旧strict fixture、旧実activation拒否0/9の報告、既存性能結果を保存する。

## 7. 環境・Git運用

mandarin編集、sweet V100-PCIE-32GB、CUDA12.9/GCC14、既存GPU lock、専用build/process。開始時branch/upstream SHAを記録し、並行commitを保持する。既存ComfyUI/llama.cpp/venv/driver/OS/Toolkit/モデルを無断変更しない。公開toy boat等の今回の専用fixtureのみ使用。私的output/workflow/history/chat/認証情報を閲覧しない。capture tensor、モデル、巨大rawログ、外部source/binaryは公開commitに含めない。サービス停止、clock固定、RunPod課金、大容量モデル取得、upstream PR/外部連絡は禁止。

feature/volta-sm70へreview可能な単位でcommit/push。main/upstream変更、force-push禁止。開始・終了SHA、実行command、数値・性能・容量・試験数/失敗/skip、再現方法を報告する。

完了報告冒頭には、(1) upstream要求と独自閾値の区別、(2)変更した数値policy、(3)実native Attentionの9件と追加実activationの合否/誤差、(4)A16の実入力評価、(5)性能・容量・fallback必要性、(6) Phase 2Dへの推奨判断を記載する。

**Phase 2D以降の全面統合は別途承認を得る。** 数値精度の最終判断は実モデルの品質gateで行う。本家の条件を守りつつ、我々独自の過剰な制約で推論を不可能にしない。

以上。
