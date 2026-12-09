# Phase 2B 作業依頼書 — Voltaビルド基盤とBF16互換演算の確立

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 1](README.md)、[Phase 2A実測報告](phase-2a-report.md)、[性能モデル](performance-model.md)、[実装計画](implementation-plan.md)、[互換性調査](sm70-compatibility.md)、[テスト計画](test-plan.md)

## 1. 目的・優先順位

Phase 2Aを承認し、Phase 2Bを開始する。独立probeで確認したVoltaの能力をtelaの実コードへ接続するための基盤を確立する。最優先はsm70向けビルドと合法なbackend選択、次いでBF16値域を維持する演算境界である。

依頼者からの追加方針: INT8 code-dotにはK方向の分割という暫定的な回避案があるが、性能ペナルティーが大きい。整数厳密性が実際のモデル品質にどこまで必要か、速度とのトレードオフは改めて議論する。**今回はINT8内積精度と性能の追加最適化の優先度を下げる。** 暫定経路の成立確認に必要な範囲だけ実装・試験し、分割サイズの網羅探索や独自の高速融合kernelを作ることを必須条件にしない。逆に、未検証の一括GEMMを既定の互換経路として採用しない。

| 優先度 | 作業 |
|---|---|
| 最優先 | P2-02: sm70向けビルド構成、共通コードとarchitecture固有コードの分離、GPU capability policy |
| 高 | P2-03前半: BF16 storageを保持するrange-aware FP16/FP32演算、数値oracle、scratch契約 |
| 高 | Phase 2Cに向けたDense AttentionのABI・layout・dtype・workspace境界の確定 |
| 中 | P2-03後半: 暫定INT8 ConvRot code-dot経路の最小接続と検証 |
| 低・保留 | INT8内積の追加精度研究、K分割最適化、一括経路の実モデル品質判定 |
| 後続 | Dense Attention本実装、fusion/graph統合、全DiT、TE/VAE、Spark、INT4最適化 |

今回の完了はVolta foundationの成立であり、動画生成や全モデル対応の完成ではない。後続フェーズの数値・性能・品質gateを免除しない。

## 2. 作業環境・規約

- 開始時にorigin/feature/volta-sm70を同期し、開始SHA、作業ツリー、upstream SHAを記録。Phase 2A成果物を保持する。mandarinで編集、sweetの~/telaで実GPU検証を基本とする。
- sweetのTesla V100-PCIE-32GB (sm70)、CUDA12.9/GCC14、driver580.196.07を既存envで再確認する。専用build-voltaを使用し、既存buildとComfyUI/llama.cpp環境を破壊しない。
- upstreamのCODING_STYLE、CLA、test/CI規約を確認する。architecture依存を局所化し、RAII、計測と実行の同一scratch契約、明示エラーを守る。
- 外部コードを取り込む場合は固定revision、license/notice、CLA上の権利を確認する。旧tela forkのコードを無条件にcopy/cherry-pickしない。今回の作業だけでupstreamへ投稿しない。
- 既存モデルはreadonly。新規大容量モデル取得、driver/Toolkit/OS/venvの無断変更、RunPod起動、費用発生、既存service停止は不可。GPU空き枠で試験し、私的output/workflow/history/chat/認証情報を閲覧しない。専用試験出力を用い、公開forkに個人データ・秘密・重み・巨大ログをcommitしない。

## 3. 最優先: sm70ビルドとarchitecture境界 (P2-02)

### 3.1 ビルド

- native/CMakeLists.txtの既定arch、kernel再帰収集、family内kernel、tela_w4a4、Blackwell専用object、test targets、CUDA12.9制約を確認する。
- CMAKE_CUDA_ARCHITECTURES=70等の明示選択でsm70専用構成を再現可能にする。既存sm86/89/120構成と既定値を維持する。CUDA13でsm70をcompileできる前提にしない。
- 共通host/device code、Volta対応TU、modern-only TUを分離する。unsupported ISAをsm70にcompileさせない。共有headerのdevice guardとhost runtime選択を別々に正しく扱う。
- productionのengine/CLIを含むsm70 build/linkを目標とする。後続未実装機能の入口は型・ABIを保ちつつ明示エラーにする最小の隔離境界を設けてよい。no-op、ゼロ出力、trap、空kernelで「実行成功」を偽装しない。
- full CLI/linkがPhase 2C以降の依存により成立しない場合は、無理に大規模移植へ範囲を広げず、独立したfoundation targetの成立、正確な未解決symbol/TU、次の最小変更を示す。その場合full sm70 build gateは未合格と報告する。
- verbose build/gencode、compile_commands、cuobjdumpでsm70 SASSを確認する。sm86構成もCUDA12.9で再buildし、可能なsm89/120 compile checksを区別して報告する。modern実GPU回帰は未実施なら明示し、後続必須gateとする。

### 3.2 Capability policy

gpu::Factsを根拠とする中央のpolicyで、storage format、compute backend、attention path、利用可能feature、buildに含まれるbackendを区別する。

- V100で実際に利用できる経路を選び、未実装のFP8/NVFP4/INT4/Spark/DWD等をmodel load前に拒否する。
- default presetがSpark onであることを考慮する。Voltaの既定は合法なDense候補とするか、未実装なら理由付きエラーとし、明示的なunsupported指定を黙って変更しない。
- doctor/diagnosticに基礎対応と実装済み機能・未実装機能を正しく表示する。CC=70の検出だけでモデル対応済みと称しない。
- sm86/89/120の既定選択やpublic ABIは必要最小限の変更にとどめる。各callerへif(sm70)を散在させない。synthetic Factsを用いたCPU policy testを追加し、選択可能な組合せ・拒否・既定値・build capabilityとの整合を確認する。

## 4. 高優先: BF16値域と互換演算 (P2-03前半)

### 4.1 基本設計

V100にはBF16 Tensor Coreがない。BF16 checkpoint/hidden storageを一律FP16へ変更しない。FP32 accumulatorだけではFP16入力時のoverflowを防げない。

Phase 2Aでは単純half castで有限値6件のoverflow、scale復元でも極小値4件の消失、最大absolute差16.01が報告された。これを再現し、**productionで利用できる数値境界**を作る。

- BF16→FP32の正確な展開、FP32→BF16の丸め・非有限値の扱い、FP16 TCへのrange-aware bridgeを分離して定義する。
- norm、residual、scale、bias、LoRA等のFP32処理とBF16保存を維持する。FP16で表せない値を黙ってclampしない。
- power-of-two scale等の候補を比較する。tensor/row/tileなどの粒度、scale復元の位置、overflow/underflow、極端なdynamic range、相殺を検討する。全体FP32への退避は安全な基準・限定fallback候補とし、性能への影響を測る。
- BF16の全値域を一つのFP16 scaleで無損失表現できるとは仮定しない。何を数値契約とするかを先に定める。意味ある小値の消失や相殺への影響を測り、許容できない場合は明示的な高精度経路または失敗にする。
- AttentionではQ/Kのscaleがlogitとsoftmax温度を変え得る。PVのscaleも含め、GEMMと同じ変換を機械的に適用しない。今回はPhase 2Cへのインターフェースと数値契約を明記し、全Attentionの実装はしない。

### 4.2 実装と検証

既存kernels/linear/blas.*のDenseGemm/algorithm cacheを可能な範囲で再利用し、Volta用leaf・adapterを独立させる。まずBF16固定projectionなどの基本GEMM入口で、FP16 TC + FP32 accumulation/復元または明示されたFP32経路を成立させる。

- 既存FP32/FP64基準、BF16丸めを考慮した誤差基準を最適化前に固定する。極端値を含む人工fixtureだけでなく、入手可能なら既存非プライベートの試験用tensorを用いる。
- zero、subnormal、±65504、±65520、±200000、さらに広いBF16有限値、符号相殺、scaleのoverflow/underflow、NaN/Inf、tail、alignment/stride、invalid dims、alias/scratch契約を検査する。
- 全出力のfinite/NaN/Inf、max abs、相対L2、p99、ゼロ近傍absolute error等を報告する。誤差許容値を合格するまで緩めない。
- 小shapeからproduction N/Kと代表Mに進む。BF16 bridge、scale復元、FP32 fallback比率（観測可能なら）、workspace、cast/compute/epilogue時間を分離計測する。
- 基準の回避案が成立しないshape/値域は未解決として報告し、無言のfallbackや合格扱いにしない。実モデル中間tensorの評価はPhase 3Aでも継続する。

## 5. 高優先: Phase 2CのDense Attention境界

Phase 2AでPyTorch CUTLASS memory-efficient FP16 Attentionが実行できた。日常L30801で連続layout約0.899秒、packed約1.017秒、L34457では1.132/1.332秒。L75626では5.796/8.643秒で、layout差が特に大きい。

今回の成果として次を具体化する。必要な最小限のadapter/interface定義と小規模probeは可。Dense kernel全体の移植はPhase 2Cに残す。

- 既存attn::Args/Plan、flash interface、QKV生成、head layout、RoPE/norm、stride、output/softmax契約、scratch/lifetimeを整理する。
- production QKV出力からBHLD連続またはVolta kernelに適したlayoutを作る方法を比較する。copyのみの時間とstrided kernel差を混同しない。
- Sm70 CUTLASS FMHA候補の依存header、license、ATen/c10/Philox等を分離する方法、独立leafとしての採用可否をまとめる。tela本体へPyTorch全体を導入することを既定案にしない。
- DiT full/segments、Qwen causal/GQA/prefix、VAEのhead/shape、weighted key、padding/all-masked、BF16 range-aware変換とFP32 softmaxの契約を明示する。
- N² score allocationは禁止。必要workspace、既存Ctx/measure、異なるshape・backendのcache key、ringとstreamの寿命をPhase 2Dに引き継ぐ。
- Phase 2Cの実装に必要なファイル・関数、変更範囲、再利用可否、最初に通すoracle、性能測定条件を提案する。Sparkは今回実装しない。

## 6. 中優先: 暫定INT8互換GEMM (P2-03後半)

Phase 2AのK≤1024部分和方式を暫定の安全側候補として採用する。既存INT8 ConvRot重み、Codedとrow scale、回転基底、FP32 epilogue、BF16出力を維持する。

- Kを分割したFP16 TC内積と部分和合算について、Phase 2Aの実装・oracleを再利用する。部分和および総和のFP32/FP64/整数の扱いを明記し、最終epilogueの丸め契約まで確認する。部分和が整数表現範囲に入ることだけで正確性を証明しない。
- 既存linear dispatchの非融合multiply入口への最小接続を目標とする。必要なら専用backend entryと明示的な選択を設ける。gate/SwiGLU/Qwen直呼出等の全面統合はPhase 2D以降へ残し、未対応入口は拒否する。
- INT32参照とのcode-dot比較、scale/bias/ConvRot/次層BF16への影響、小shapeと主要production形状、tail/invalid input、workspaceと速度を検証する。
- 既存checkpointを変換・複製しない。必要な一時half W/Xと部分和scratchの寿命を記録し、全モデルのFP16展開を避ける。
- 一括Kの71–78 TFLOP/sとK分割の43–44 TFLOP/sというPhase 2A結果を性能モデルに保持する。一括経路は実験参考に限定し、既定互換・品質合格としない。
- 整数厳密性の再議論、実activation分布、scale後相対誤差、誤差伝播、Kサイズ掃引、融合kernel等の最適化は別項目としてbacklogに記録する。今回は追加研究の完了をgateにしない。

暫定経路の最小接続が高優先作業を圧迫する場合は、独立production-compatible leaf/明示的な未接続境界までとし、残りを明記する。低優先の精度・速度研究に深入りしてビルド/BF16/Attention境界の完了を遅らせない。

## 7. テスト・性能評価

Phase 1/2Aで定義した検証方針を継承する。

- 既存CPU suite全件、追加CPU capability/contract tests、Volta実GPU leaf oracleを実行する。production入口を通る試験を優先し、probeだけで本体合格としない。
- GPU testsの対象外と未実行を区別し、exit77/skipを合格件数に混ぜない。実際に実装した必須sm70 testsは0 skipを目標とする。
- compute-sanitizer memcheck/racecheck/synccheckを新規実装の該当kernelに対して実行し、spills/register/workspaceも確認する。mutationによって数値/dispatch testが意図した誤りを検出できることを確認する。
- modern build/CPU policyの回帰を確認。modern実機がない場合は未検証として残し、全model/graph/modern GPU/Windowsの最終gateを免除しない。
- GPU測定は既存Phase 2Aと同じshape/反復/同期/clock/power/ECCの条件を可能な限り維持する。production shapeの全量が収まらなければ実chunkとtailを明記する。
- 毎回、暫定GEMM/BF16 bridge/変換/scratchの実測を性能モデルへ反映する。Phase 2Aの入力・結果を保存して新規入力を追加し、旧モデルの再現性も確認する。
- Eros141/158の初期・最適化推定、ComfyUI実測1569/1939秒に対する条件付き比率、500～600秒に必要なAttention効率、未知の追加コストを示す。Phase 2Aの標準推定752/914秒、最適化588/713秒との差分を説明する。未実装の最適化・品質を実測扱いしない。

## 8. 完了条件と次フェーズ

今回の主要gateは以下の通り。個別にPass/Fail/Blocked/Not runを記録する。Phase 2Bでfull render、全Attention、全fusionの合格を求めない。

| Gate | 完了証拠 |
|---|---|
| B1 build | sm70 foundationの再現可能なcompile/link、sm70 SASS、full engine/CLI buildの成否と未対応箇所 |
| B2 policy | CC/build capabilityに合致する選択、unsupportedの早期拒否、modern既定値回帰 |
| B3 BF16 | 値域契約と実GPU oracle、production shapeの代表測定、誤差/overflow/underflow/fallback・scratchの記録 |
| B4 Attention境界 | Phase 2Cで使うlayout/dtype/softmax/workspace契約、再利用候補と依存・変更箇所 |
| B5 暫定INT8 | 最小leaf/dispatchの検証状況、K分割の数値・速度、未接続部分と低優先backlog |
| B6 tests/model | 対象テスト、sanitizer、modern build、性能見積もり更新、既存成果物保持 |

B1～B4が主要な判定材料。未解決の場合は理由・残作業・次に実施する限定的な検証を明記し、見かけ上の成功を作らない。B5の追加最適化は完了を要求しないが、暫定経路の数値確認は省略しない。Phase 2→3の全gateは従来通り維持する。

次はPhase 2C（Volta Dense Attention本実装）、その後Phase 2D（fusion/dispatch/scratch統合）を基本とする。Phase 2Bの結果によって順序を提案し直してよい。INT8内積の最終方式は実モデル中間tensorと品質・速度のデータに基づき、依頼者と別途議論する。Phase 2C以降の実装には別途承認を得る。

## 9. 成果物・Git運用

- productionの最小変更と追加テスト。ビルド/policy、BF16 bridge、暫定GEMM、文書等はreview可能なコミット単位へ分ける。
- docs/volta/phase-2b-report.md: 結論、gate一覧、変更ファイル/設計、再現コマンド、実測/数値/未解決事項、次Phase案。
- docs/volta/bf16-bridge.md: 値域・dtype・scale・精度契約、選択理由、oracle、性能と制約。
- docs/volta/dense-attention-interface.md: Phase 2Cのlayout/backend境界、契約・依存・実装計画。
- docs/volta/benchmarks/ と scripts/volta/: 必要な小manifest、再現可能な試験/計算コード、新規phase-2b-input.json等。Phase 2A入力・結果を保存する。
- docs/volta/performance-model.md、implementation-plan.md、test-plan.md、README.md: 今回の優先順位・達成gate・保留課題・新しい見積もりへのリンクを追記する。古い調査・未合格gateを消さない。

完了報告の冒頭に、(1) sm70 full build/foundation buildの成否、(2) BF16 bridgeの成立範囲・性能・未解決、(3) Phase 2Cの設計準備状況、(4) 暫定INT8経路の検証範囲、(5) 更新性能推定、(6) 次Phaseへの推奨判断を示す。開始SHA、最終SHA、test数/skip/失敗、変更範囲、再現手順、残作業も記載する。

feature/volta-sm70へcommit・pushする。main/upstreamは変更しない。force-push、既存作業の破壊は禁止。Phase 2C以降の作業には着手しない。

以上。
