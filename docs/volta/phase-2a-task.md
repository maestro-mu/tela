# Phase 2A 作業依頼書 — Volta基礎検証と実測による性能・開発価値の判定

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 1](README.md)、[Phase 1.5依頼書](phase-1.5-task.md)、[性能モデル](performance-model.md)、[実装計画](implementation-plan.md)、[テスト計画](test-plan.md)

## 1. 目的と今回の完了範囲

Phase 1.5を承認し、Phase 2Aを開始する。目的はTesla V100 PCIe 32GB上で、正しい演算を実現できることと、ComfyUI比の高速化に投資する価値があることを、早期に実機測定で判断することである。最終目標は同等条件・品質で2倍以上、約0.7MP・6秒の動画を500～600秒程度で生成すること。

Phase 1.5の標準仮定は日常条件の初期互換案798.6秒、最適化案658.5秒、Attention399.3秒、GEMM196.7秒だった。高負荷条件ではAttentionが支配的になる。これらは実測値ではなく、ComfyUI baselineも欠測している。今回は特にAttentionの実効性能を早期に確定し、既存の性能モデルを更新する。

今回は独立したbenchmark/probe、比較fixture、数値oracle、必要な最小の試験用ビルド環境、性能モデルの更新までとする。production backendや推論パイプラインへの統合、全面的sm70ビルド対応、GEMM/Attentionの本格実装はPhase 2B以降とし、別途承認を得る。既存のP2-01の実機gateを検証するが、P2-02のproduction target分離は設計・必要箇所の再確認まででよい。

## 2. 準備・実行環境・作業規約

- originのfeature/volta-sm70を同期し、作業開始SHAを記録する。mandarinでの編集、sweetの `~/tela` での実GPU実行を基本とする。両者の未コミット変更を破壊しない。
- sweet: Tesla V100-PCIE-32GB / sm70、CUDA 12.9、GCC14、driver 580.196.07。実環境は再確認する。既存のCUDA互換修正と専用envを用い、driver、Toolkit、OS、既存venvを無断変更しない。
- `source ~/.config/tela/env.sh` 等の既存手順を確認し、独立したbuild-volta-probeディレクトリを利用する。既存buildやComfyUIの環境を上書きしない。
- GPUが空いていること、利用可能VRAM、既存serviceの負荷を確認してから実行する。共有serviceを勝手に停止・再起動したり、clock/power/ECCを変更したりしない。競合時はその測定を欠測とする。
- 長時間の一括実行に先立ち、小shapeで検証する。各優先項目を終えるごとに暫定計測結果と性能モデルの変化を記録する。重要項目が欠測なら他項目を継続し、原因と必要な次の実験を報告する。
- 合成入力、公開固定fixture、自分が今回生成した試験用出力のみを扱う。既存の私的なComfyUI output、workflow履歴、チャット、認証情報は閲覧しない。試験出力は専用ディレクトリに隔離する。公開forkに個人データや秘密情報、私的prompt、巨大なモデル/動画をコミットしない。
- 既存モデルは読み取り専用で再利用する。大容量重みの新規取得、システムへの追加パッケージ導入、RunPod起動・課金、upstreamへの投稿は禁止。外部実装の採用は固定revision、ライセンスと再配布条件を確認する。必要な依存がなければ独立代替probeを試し、制約を記録する。

## 3. 優先1：ComfyUI baselineを取得する

現時点で同一条件のComfyUI baselineはない。前回の仮予算1200/3600秒を実測値として使用してはならない。

### 3.1 比較fixture

次の条件を明確に区別して用意する。今回はbenchmark専用の非プライベートな新規固定fixture（短い一般的なprompt、固定seed、必要なら合成画像）を作成してよい。upstreamのcanonical sceneは改変しない。入力の公開可否・ライセンスも確認する。

| 条件 | 寸法 | frame / fps | 目的 |
|---|---|---|---|
| daily-141 | 640×1152 | 141 / 24 | Phase 1.5との連続性、5.875秒 |
| daily-158 | 640×1152 | 158 / 24 | telaの6秒指定に対応する6.583秒 |
| daily-practical | 既存ComfyUIでの0.7MP級・約6秒の実際の条件 | 実frameを記録 | 日常利用の目標判定 |
| high | 768×1376 | 243 / 24 | 約10秒の高負荷分析。GPU実測は余裕がある場合のみ |

daily-practicalは依頼者の日常利用モデルとしてEros-Max v1.0 orthfix INT8等の既存8-step workflowを優先する。ただし私的workflow/historyから取得せず、既知の公開モデル仕様と非プライベートな新規graphで再現する。ErosのLCM/simple等と標準H3の分析用8 forward Eulerを混同しない。標準H3 INT8 ConvRot、Dense exact、CFG1、8 forward、同じsigma配列、参照なしの比較条件も可能な範囲で測る。モデル、quant、sampler、actual forward数、sparse attention、LoRA、音声、二段生成、解像度・frame丸め等の差を明示する。

141/158 frameがComfyUI側で厳密に指定できない場合は、実際のlatent・output frameを記録し、実際のshapeで性能モデルを再計算する。互換性または実行可能性のない条件を無理にmatched baselineとしない。日常条件を優先し、高負荷の動画生成を完了の必須条件としない。

### 3.2 計測方法

- GPUがidleの独立benchmark instanceを既存venv/モデルを用いて動かせる場合に限って利用する。既存serviceと別port、output、temp、必要なcacheを用意する。既存serviceの設定・ユーザー情報は変更しない。
- API graph、モデル/LoRA revisionとhash、prompt/ref/negative hash、seed、sampler/sigma、CFG、実寸法・fps・frame、attention/quant backend、cache/offload、GPU環境、source SHAをmanifest化する。
- 計測するのは自分のrequestのみ。送信から完了までのwall timeと、load/configure、Text Encoder、参照encode、refiner（分離可能なら）、DiT各step/総時間、Video/Audio VAE、出力のstage別時間を記録する。同期境界、overlap、測定不能stageを明記する。
- warm OS pagecacheの新規requestとwarm resident/cache-hitの違いを明示する。node cacheで推論が省略された試行は通常の生成baselineにしない。OS全体drop_cachesは禁止。
- 小規模smoke test後、日常条件でまず1回有効な実測を取得し、その数値で暫定モデルを更新する。可能なら同条件3回以上で中央値・範囲を取得する。1回しか測れない場合は単発と明記する。
- 生成の完了だけでなく非有限値、黒画像、フリーズ、無音等の異常を確認する。telaとの品質比較は未実装なので、実測ComfyUI時間を取得しても「同等品質を確認したspeedup」と称さない。

## 4. 優先2：Volta Attentionの実効性能測定

本Phaseで最重要のkernel評価。GEMMの本格実装を待たず、既存のVolta対応memory-efficient Attentionを実GPUで評価する。

- 既存PyTorchのSDPA等で実際に選択されたbackendを確認する。単にAPIが動くことをFlash/CUTLASS利用の証拠にしない。必要に応じ明示backend選択とprofilerで確認する。
- vendored CUTLASS Sm70、旧PyTorch/xFormers CUTLASS FMHA等の合法な再利用候補を調査し、既存環境で実行可能な候補を優先する。独立した小prototypeは可。productionコードへの移植・外部コードの無条件cherry-pickは行わない。
- FP16 Q/K/V、FP32 accumulate/online softmax、非causal Dense exactを基本とする。実際のstorage/output dtypeを記録する。BF16の値域を保つbridgeは別の課題として扱う。

| 試験 | shape |
|---|---|
| 数値oracle | 小Q/K、H=2など、tail、異なるQ/K、mask、all-maskedの契約、FP64/FP32基準 |
| DiT短～中sequence | H=56、d=128、L=1024,4096,8192,16384 |
| 日常条件 | H=56、d=128、Q=K=31222 / 34878（141 /158 frame） |
| 参照1枚の例 | daily-141でL=31942、daily-158でL=35598 |
| 高負荷 | Q=K=75626、可能ならref付き76658 |
| 別コンポーネント | Qwen causal/GQA/visionおよびVAEの実shape。未対応契約は明示する |

全headを一括実行できない場合はhead grouping/chunkingを含む実効時間を測る。少数headでの測定結果を全headへ単純比例した場合は推定と明記する。OOM回避のためN² scoreを全保存しない。実測できない長さは最大成功shape、理由、外挿範囲を示す。長さごとの実効TFLOP/s = 4HQKd / time / 10^12、112 TFLOP/sに対する効率、peak VRAM、workspace、dtype、backend、数値誤差を報告する。

25%・50%効率の仮定に実測がどの程度近いかを確認する。forward全体（Q/K/V準備、layout変換を含む）とkernel単独の時間を区別し、性能モデルへ重複なしで反映する。

## 5. 優先3：FP16 Tensor Core GEMM

CUDA12.9/GCC14、sm70 SASSの独立probeをsweetでビルドする。cuBLASLtの初期化だけでなくFP16入力/FP32 accumulator、FP32出力、beta=0の実GEMMを確認する。必要ならcuBLAS等の代替経路も比較する。

| 行列 | N | K |
|---|---:|---:|
| QKV | 21504 | 5376 |
| out | 5376 | 7168 |
| fc1 | 28672 | 5376 |
| fc2 | 5376 | 14336 |

M=1,128,2048,31222,34878,75626および実際のchunk tailを対象とする。M全体の巨大出力が収まらないときは2048等のchunkで全行を順次処理し、実効時間を記録する。小Mと大Mを混ぜない。stride/layout/transpose、algorithm、workspace、library version、SASSまたはprofilerによるTensor Core使用の証拠を残す。

FP16/FP32 oracleとの比較、INT8コード（±127、zero、tail）をhalfにcastしてdotする方式のINT32基準との誤差を測る。K全体とK=1024以下の部分和を比較候補とし、部分和がFP32表現範囲に入ることだけでTensor Coreの厳密性を保証しない。数値許容差を性能測定の前に固定する。これはproduction互換GEMM実装ではなく、数学と性能の成立性確認である。

## 6. 優先4：変換・Epilogue・BF16値域

以下を独立benchmarkし、可能ならGEMMと一連の計測も行う。

- INT8 code→FP16、FP32→BF16、FP32 row/column scale・bias適用、BF16→FP32/FP16のrange-aware変換。
- production N/K、chunk Mに基づくW/X/outputのread/write traffic。Wを1回castして全chunkで保持する場合と再castする場合を区別。
- ConvRot、norm、SwiGLU等は既存実行可能な経路があれば計測し、なければ別予算とする。
- BF16/FP32の±65504付近、±200000、極小値、zero、相殺、非有限値等を検証する。FP16へ単純castしてInfを発生させる方式、clampで隠す方式を互換成功としない。
- FP16 TCとDP4Aの比較は既存実行可能なprobeがあれば追加する。INT32/FP32の差と速度を記録し、DP4Aの新規最適化実装は不要。

## 7. 優先5：基礎機能と帯域

- GPU Facts相当のCC/SM/VRAM/SMEM/PCIe等を実測・確認する。
- CUDA Driver VMM capability、reserve/map/access/read/write/unmap/releaseを独立probeで確認する。失敗時はallocator代替の必要性をリスクとして明示する。
- shared memoryのdefault/opt-in上限、実際に利用可能なkernel、FP16 TCのsm70 compile/run、cuobjdump等によるsm70 SASS確認。既存P2-01のgateを項目別に判定する。
- HBM read/write/copy（L2より大きい256 MiB/1 GiB等、traffic定義を明示）、PCIe H2D/D2H pinned/pageable（64/256 MiB/1 GiB）、可能ならDMA overlapを計測。GB/GiBを混同しない。
- NVMeは安全な専用test fileのみ、必要な場合に実施する。低優先度の測定で重要なAttention/baselineの取得を遅らせない。
- probeをCompute Sanitizer memcheck等で確認する。未実行/skipは合格としない。full productionのracecheck/graph/spills/modern GPU回帰は後続の必須gateとして維持する。

## 8. 優先6：Spark Sparse Attentionの移植可能性・性能評価

Phase 1で確認したSpark routing/exact kernelを再調査する。今回は設計・演算量・性能モデルまで。Sparkの本格移植は行わない。

1. 現行routing、候補key/tile選択、exact計算、layout、mask、reuseの責務と呼び出し経路を固定SHAのソースで示す。
2. INT8 TC、ldmatrix、cp.async等の非互換性をrouting/exactごとに整理し、VoltaのFP16 TCまたはDP4Aへの置換候補、既存Dense Attentionとの共通化可能性を評価する。
3. 理論的な疎化率と実際に処理するQK/PV tile数を区別する。routing・選択・gather・softmax等の追加コストを加えたモデルを作る。
4. 有効計算率100/75/50/25%等の感度分析と、routing等の追加時間を変えたbreak-evenを示す。例えばT_sparse = T_route + T_select + T_sparse_exact + T_other とする。疎化率をそのまま速度比としない。
5. daily-141/158およびhighについてDenseからSparseへ変更した場合の全体時間の改善余地を推定する。品質・時系列一貫性・音声への影響は未検証として扱い、将来の比較試験を提案する。
6. 実装工数、数値リスク、性能上の期待値からPhase 2Cの優先順位を提案する。実測でDenseが目標に届く場合も、Spark対応を自動的な必須条件にしない。

## 9. 共通測定・数値検証

Phase 1.5の測定仕様を維持する。短いprobeはwarmup10回・測定30回を原則、長いproduction shapeはwarmup3回・測定5回以上を目安とし、負荷や実行時間に応じた削減は理由を記録する。CUDA eventとwall time、同期、median/min/max、p10/p90、反復数、clock/power/温度/ECC、VRAM、workspace、CPU/pinned RAM、backend、compiler/toolkit、GPU競合の有無を記録する。

FP64/FP32の小shape oracle、production shapeの検証可能なsample/referenceを用いる。NaN/Inf、誤差、max/relative L2等を記録し、誤った計算やsilent fallbackの高速値を採用しない。CPU testやcompile成功をGPU演算成功と混同しない。全shapeの巨大FP64 oracleを無理に確保しない。数値基準未確定・不合格は性能評価の制約として明示する。

## 10. 性能モデル更新とGo/No-Go

既存 `scripts/volta/performance_model.py` と入力JSONを再利用する。Phase 1.5の初回入力と結果は比較可能な形で保存し、Phase 2Aの測定manifestに基づく別入力を追加する。measured/specification/source/estimate/missing/third_partyの区別を維持する。実測値を反映するために計算モデルの変更が必要なら、計算ツールとテストの範囲で行い、旧入力での再現性と変更理由を記録する。

- baseline実測、shape別Attention/GEMM、変換、HBM/PCIe、非DiT実測の順に反映し、更新前後の差を示す。
- 141/158 frame、実際の日常条件、高負荷条件、初期互換案/最適化案、楽観/標準/悲観を更新する。shape別測定値を単一効率に集約する場合は根拠と誤差を明示する。
- 推定全体秒数、stage内訳、peak VRAM、baselineに対する条件付き比率、2倍に必要なbaseline、500～600秒に必要なAttention効率または疎化の条件を提示する。
- Erosと標準H3、Dense/Sparse、品質未確認の条件は別系列とする。ComfyUI実測があっても、tela側が推定ならspeedupは推定であり、実測speedupとは呼ばない。
- 感度分析で支配的な未知値と次に投資すべき箇所を示す。従来のGEMM先行に拘泥せず、Attention先行や並行開発を提案してよい。

判断基準はPhase 1.5と同じ。3倍以上は非常に有望、2～3倍は継続推奨、1.5～2倍は最適化余地を審査、1.2～1.5倍は方針再検討、1.2倍未満は継続妥当性を再評価。絶対時間目標と品質・VRAM・実装難度は別軸で判断する。欠測が大きければ判定を条件付きまたは保留とし、根拠のないGo判定を行わない。

Phase 2B/2C以降は依頼者の承認を待つ。

## 11. 成果物と完了報告

以下を日本語で作成・更新する。ファイル名は既存規約に従う必要があれば調整してよいが、成果物へのリンクをREADMEに集約する。

| 成果物 | 内容 |
|---|---|
| docs/volta/phase-2a-report.md | 結論、測定一覧、基礎機能gate、制約、開発継続判断、次Phase案 |
| docs/volta/benchmarks/ | baseline・Attention・GEMM・変換・帯域の測定manifest、集計表、oracle結果、再現手順 |
| docs/volta/spark-feasibility.md | Sparkのソース解析、Volta移植案、感度・break-even、品質と実装リスク |
| scripts/volta/benchmarks/ | 独立probe/benchmarkのソース、ビルド・実行手順、非プライベートfixtureと必要な設定 |
| scripts/volta/phase-2a-input.json | 実測と推定を区別した更新入力（必要ならshape別入力を追加） |
| docs/volta/performance-model.md | 初回見積もりを保存した上で更新結果、141/158差、実測比較、感度と判断 |
| docs/volta/README.md / implementation-plan.md / test-plan.md | 測定結果へのリンク、次Phase優先順位、残りgateの明示 |

生ログは専用ディレクトリに保持し、公開可能な小さな集計・manifestのみをcommitする。再現コマンド、source SHA、実行環境と結果ファイルの対応を記録する。性能モデルの単体テストを実行し、追加変更のテストを行う。

完了報告では以下を最初に示す。

- ComfyUI baselineの有効な実測値と条件
- AttentionとGEMMの実効TFLOP/s、理論ピーク比、数値oracleの合否
- 141/158 frameの更新推定時間、最適化後見込み、2倍および500～600秒目標の達成可能性
- Sparkの改善余地と、最優先で取り組むべき次の実装
- VMM/SMEM等の基礎gate、未実行・失敗・欠測とその理由
- Go / 条件付きGo / No-Go / 保留の推奨と根拠
- 成果物一覧、実行コマンド、commit SHA

成果物をfeature/volta-sm70にcommit・pushすること。main/upstream、既存推論ソースは変更しない。force-pushは禁止。Phase 2B以降の作業には着手しない。

以上。
