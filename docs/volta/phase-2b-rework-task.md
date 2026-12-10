# Phase 2B改 作業依頼書 — W8A16 production化とメモリ・性能の同時最適化

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 2B.5比較報告](phase-2b.5-report.md)、[Phase 2C.1完了報告](phase-2c.1-report.md)、[Prior Art台帳](prior-art.md)、[BF16 bridge](bf16-bridge.md)、[Attention契約](dense-attention-interface.md)、[実装計画](implementation-plan.md)、[性能モデル](performance-model.md)。

## 1. 目的・依頼者の承認

Phase 2C.1のisolated Attention componentを承認し、W8A16＋FP32内部状態をproduction GEMMへ接続するためのPhase 2B再設計を開始する。Phase 2Bの整数厳密K分割＋INT64経路、BF16→pedantic FP32経路を比較・精度基準として保持する。Phase 2B.5の独立W8A16 prototypeとtlsneo先行実装の同一sweet実測を設計の出発点とする。現行長L Attentionを維持し、L≤128の専用最適化は行わない。

今回の追加合意は **Memory–Performance Co-optimization（メモリと性能の同時最適化）** である。メモリ不足で途中停止する実装は受け入れない。一方で、メモリ節約のためにいくら遅くなっても構わないという意味ではない。

- P0: 正常動作・数値品質、容量制約、安全なallocation/lifetime、異常系と再実行可能性。
- P1: 上記制約を満たす実行計画の中で、生成時間を最小化する。日常0.7MP/約6秒の500～600秒目標、ComfyUI比2倍以上、先行方式と原則同等以上の性能を維持する。
- P2: 追加融合・低bit・Spark等の最適化。今回の必須範囲外は別承認。

単純に使用VRAMを最小化しない。32GiBを有効に使う。容量制約と性能を両立する候補のPareto frontierを求め、同等品質・容量制約を満たす最速の実行計画を採用候補とする。性能を明確に犠牲にする決定は、削減GiBと追加秒数を提示し、理由と代替案を示す。500～600秒目標を満たせないからといってOOMの危険な計画を選ばず、また安全という理由だけで過剰な低速offloadを既定化しない。

今回の承認範囲はproduction GEMM component、限定的なnorm/epilogue・prepared-weight契約、メモリ計画の設計と独立実機検証、Attentionの容量削減候補の限定prototype、実activation admissionの早期検証方法と可能な範囲での実験である。全nn/model統合、full DiT、全TE/VAE、full scheduler/VRAM plannerの実装、Spark、upstream PRは後続承認。既存高速Attentionの大規模改造は行わない。

## 2. Prior Art First

開始時と方式決定時にupstream main/PR #235、tlsneo、1Cat、関連fork/engineの更新を確認し、prior-art.mdに固定SHA・source・license・採否を追記する。全候補を毎回再実装しない。特に以下の未評価の方式に集中する。

- tlsneo A16/H256/Prepared Weight/FP32 epilogue。Phase 2B.5と同じ別cloneを利用し、必要な同条件比較を再現する。
- NVIDIA FasterTransformerのSm70 fpA_intB GEMM。fused decode、scale/bias、FP32出力、ConvRotの境界を確認。元APIのhalf出力をFP32出力と同一視しない。許諾のある範囲で独立leafを実機比較する。
- upstream PR #235のBF16 warp/MMA単位dynamic scaling。sm75固有INT8 MMA/ldmatrix/m16n8k8をVoltaへ直接流用しない。row単位power-of-twoとtile/warp単位scaleを比較し、有望なVolta方式を限定probeで検証する。
- llama.cpp、CUTLASS/CuTe Sm70、Volta fused dequantの他実装を、今回のlarge-M GEMM、prepared weight、メモリtraffic、small-M必要shapeに関連する範囲で調査する。
- メモリlifetime、chunking、buffer reuse、compressed residency、非同期offloadの先行例。旧forkのAPIを現在のrow_mod、LoRA、CFG/window、cache/version契約に無条件で戻さない。

先行実装のアルゴリズムとコードの利用権は区別する。旧source-available forkの無許諾copy/cherry-pickは不可。固定BSD/Apache等の依存・notice・CLAを確認し、既存native runtimeへTorch/ATen/Pythonを追加しない。FasterTransformer/warp scalingの比較が阻塞する場合は最小再現エラー・技術的理由・残る不確実性を報告する。未測定を遅いと断定しない。十分に有望なmaterialized W8A16のproduction化は比較不能候補だけを理由に不必要に止めない。

## 3. GEMMのproduction実装

### 3.1 主経路と数値契約

native/src/kernels/linear/compat.* 等の既存境界とDenseGemm/cuBLASLt algorithm cacheを基礎とする。Phase 2B.5のprototypeをreview可能なproduction C++/CUDA componentへ移す。

- W8A16: INT8 ConvRot重み保存、FP32/BF16入力、FP32 peak/exponent、既存canonical H256回転、half化した回転済みactivationと重みcodeのTC GEMM、FP32 scale復元・bias・output。元activationのINT8量子化とK分割/INT64合算は主経路から外す。
- W16A16: BF16保存重みおよびFP32/BF16 activationをrange-aware FP16 TCへ変換しFP32出力。既存pedantic FP32 referenceを残す。全BF16値域を一つのhalf scaleで保持できるとは仮定しない。
- FP32をhidden/residual/norm/epilogueの主型とし、BF16入出力を必要な互換・容量境界として明示する。全checkpointをFP32/FP16常駐へ展開しない。
- canonical ConvRot符号・正規化規約、row scale、weight metadata、H256のK制約、LoRAの元基底とbranch順序を保持する。現在のupstreamに追加されたhelperがあれば採用候補を確認するが、無断merge/rebaseはしない。
- FP32/FP64 referenceに対するweight-only誤差、元W8A8との差、BF16出力丸めを分ける。有限値、±200000、極小値、同一rowのwide dynamic range、相殺、NaN/Inf、tail、invalid scale/dim等を検証する。
- admission/高精度fallback/明示失敗の条件を定義する。高速候補を整数厳密性だけで棄却しない。一方、異常をclamp・zero・無言のlossy変換で隠さない。fallbackは容量計画に含めるか、利用できない条件を明示して拒否する。実activationの頻度は未測定なら感度として扱う。
- peak-scaled RMSNorm、FP32 bias/scale、Residual/Gate/SwiGLU/LoRA等の既存telaと一致する意味論を確認し、GEMM componentで必要な最小のtyped epilogueを実装・試験する。全面nn/DiT接続は2Dへ残す。

### 3.2 Prepared Weightと実行契約

圧縮sourceと計算用snapshotを分離する。immutable prepared Wは1行列/必要branch単位に制限し、全モデル同時展開はしない。元重みのversion、device/stream、arena、snapshotの利用期間と再準備条件を明示する。

- Ctx/Bump/Arenaと共通carve、caller-owned workspace、measure/execute一致、非同期実行中のlease、graphのbinding/versionを維持する。
- chunk sizeをplanで選べるようにする。M方向のchunkとtail、必要ならN/K tile方式を比較する。固定chunkで全shapeが最適とは仮定しない。
- weight準備の再利用とoffloadを両立する。cache keyをpointerだけにしない。weight変更、異なるstream/device、未完了consumer、graph replayで誤再利用しない。
- hot device allocation、無条件host sync/downloadを導入しない。library workspace/algorithmの初回計画・fallback費用を記録する。
- 既存sm86/89/120のhot path/既定値、C ABI、checkpoint形式、既存reference leafを保持。Volta foundationのfull model inferenceは依然としてload前に拒否する。

### 3.3 比較試験

実際の公開Ref2VA INT8 ConvRot重みのreadonly使用と合成activationを基本とする。以前の重みhashを確認し、実activationと混同しない。

| projection | N | K |
|---|---:|---:|
| QKV | 21504 | 5376 |
| out | 5376 | 7168 |
| FC1 | 28672 | 5376 |
| FC2 | 5376 | 14336 |

M=1/128/1024/4096、実日常30801/34457/31222/34878、高負荷75626の代表shapeを評価する。M chunk=1024/2048/4096/8192等から容量・時間の有望な点を測定する。全Mの処理とtailを含め、部分行の時間を全Mと称さない。必要に応じてchunkとGEMMアルゴリズム/workspace候補を組み合わせ、無意味な全探索をしない。

比較対象はPhase 2B.5 materialized W8A16、tlsneo、production W8A16、FasterTransformer型fused decode（実行可能な範囲）、W16A16 row scaleとwarp/tile scale候補、既存FP32/INT64 reference。数値oracle合格の値を性能比較に採用する。W8A8追加精度研究は低優先のまま。

| Phase 2B.5 baseline（主要4投影合計） | M30801 | M34457 | M75626 |
|---|---:|---:|---:|
| 独立W8A16 cold | 357.865ms | 400.666ms | 878.465ms |
| tlsneo cold | 362.844ms | 407.120ms | 888.634ms |
| 2B W8A8 leaf | 674.292ms | 753.536ms | 1652.699ms |

coldはW snapshot準備を含むがdisk/H2D/初回heuristic/allocatorは別である。warm、GEMM-only、activation prepare、weight decode、epilogue、全projection、H2D/D2H、workspaceとpeakを分ける。baselineと新候補の出力dtype、feature、準備境界を揃える。主要候補は交互測定しmedian/rangeとclockを記録。先行同等以上を原則とし、測定揺らぎの僅差を優位と断定しない。

## 4. Memory–Performance Co-optimization（必須）

### 4.1 現状と評価対象

Phase 2C.1ではV100のCUDA認識容量32494MiB（約31.732GiB）、既存常駐658MiB。標準FP32/W8A16予算は以下。これはfull allocator実測ではない。

| workload | 初期推定 s | 最適化仮説 s | peak GiB | resident /50 |
|---|---:|---:|---:|---:|
| practical-141 | 517.777 | 497.521 | 30.976 | 47 |
| practical-158 | 605.973 | 583.257 | 31.707 | 46 |
| daily-141 | 576.617 | 556.097 | 31.101 | 47 |
| daily-158 | 672.730 | 649.761 | 31.473 | 45 |
| high | 2173.489 | 2123.650 | 31.421 | 11 |

raw Attention component scratchはL30801で4.588GiB、L34457で5.133GiB、高負荷で11.265GiB。caller FP32 QKV、staged FP32 Q/K/V、prepared half、packed FP32 output、scale/error/status等の同時生存が要因。158のモデル上の余裕が数十MiBという状態は、安全なfull-engine実行の証明にはならない。

ただし、30GiB以下や28GiB等を絶対目標として固定しない。日常の1～2GiB余裕は初期の感度候補とし、実測したlibrary/context/graph/pinned/allocator予約、外部常駐、断片化、運用条件から安全マージンを提案する。cudaMemGetInfoのfreeを基準とする方式とtotalから外部使用量を引く方式を混同・二重控除しない。

### 4.2 容量削減の優先順

1. 不要バッファの早期解放・同一arenaの安全な再利用、outputへの直接書込み、変換の融合。性能を犠牲にせず削減できる方法を最優先。
2. QKV projectionのM chunkからFP32 Q/K Norm/RoPE→halfを直接生成、full FP32 Vだけを保持して全有効keyのpeak確定後にhalf化する案。全有効keyのV peak確定前に共通scaleを決めない。既存admission/error bound/数値契約を失わない。
3. GEMM chunk/workspace、prepared Wの寿命、QKV/MLP/Attentionのlive set、同一stream内のscratch再利用。性能に効くweight常駐・prefetchを守る。
4. 必要な場合のweight offload/streaming、二重buffer、PCIe overlap。実効転送量と非隠蔽時間を測定する。
5. 再計算や過剰chunkingなど、性能を大きく犠牲にする方法は最後の選択肢。

今回、Attention/GEMM間の容量削減は独立prototypeまたは限定componentの比較でよい。採用候補が得られたら2Dでの接続点、必要API、memory lifetime、数値・速度の証拠を残す。現行Attentionの全面書換えやnn/DiT integrationを自動的に進めない。

### 4.3 実行計画とOOM対策の設計・検証

既存vram::Option、Ctx/Arena/Ring、dit_sampler::layout_dit_slots、weight streaming、GraphKey/WarmShapeKeyを調査し、既存allocatorを再利用する最小設計を提案する。新しい汎用memory frameworkを目的にしない。

- stage別live set（TE、DiT、VAE等）、tensor/temporary/workspace/allocator reserve、CUDA Graph、KV cache、H2D staging、pinned host RAM、既存processの使用量を列挙する。別stageで同時生存しないものを単純加算しない。非同期stream間の重複生存は加える。
- 事前planで利用可能容量、chunk、resident block数、streaming window、workspace、fallback reserveを決める。安全な候補を実際に確保/試験する手順を設計する。事前見積もりだけでOOMが絶対起こらないとは主張しない。外部processが後から確保する場合等のリスクと実行中エラー処理を明記する。
- 容量不足なら生成開始前に合法な別planへ切り替える。解像度、フレーム数、step、量子化形式、品質を勝手に変更しない。許容できるplanがなければ必要容量・利用可能容量・理由を明示して失敗する。
- component/allocator harnessで縮小された予算、insufficient scratch、allocation失敗注入、fragmentation、連続shape変更、繰り返しplan/replay、途中失敗後cleanupと再実行を検証する。共有サービスやGPU全体を危険なOOM状態に追い込まない。budget cap/故障注入による安全な試験を優先。
- 非同期lease、event完了前のbuffer再利用禁止、graph破棄とversion変更、host pinned/free、VRAM/host RSS/leakを検証する。OOMから正常復帰できないCUDA contextエラーの扱いも区別する。
- full schedulerや実際の連続動画生成を未実装の今回の試験で合格扱いしない。統合後の測定・事前計画精度・OOM/retry gateを2D/3へ必須として引き継ぐ。

### 4.4 Pareto比較（成果物必須）

日常4条件・高負荷で、現在の保守的live setと各有望な削減策を比較する。全行がfull実測できない段階ではcomponent実測と統合推定を区別する。

| 項目 | 記録内容 |
|---|---|
| 容量 | GPU free/total、外部常駐、実scratch/peak、host/pinned、reserve、残余 |
| 計画 | chunk、prepared W、常駐blocks、offload window、QKV lifetime、fallback余裕 |
| 時間 | GEMM、prepare、Attention、転送（隠蔽/非隠蔽）、再計算、推定全体 |
| 比較 | 削減GiB、追加/削減秒、性能倍率、品質・異常系、実測/推定の出典 |
| 判断 | 容量制約を満たすか、Pareto支配、推奨plan、他planを選ぶ条件 |

同じ品質・機能・容量条件で劣るplanを除外し、安全な候補の中で速いものを選ぶ。メモリ節約効果が小さいのに極端に遅い方式を既定にしない。少数の意味あるbudget/chunk/residency候補（例えば余裕0.5/1/2GiB等、実測によって調整）を用意し、性能感度を示す。ギリギリのfitや過剰reserveを根拠なしに採用しない。日常500～600秒との両立が難しい場合はその理由と最も効果の高い改善策を示す。

## 5. 実Activationによるadmission早期検証

今回のAttention componentにはV変換の最大絶対誤差0.001、QK error budget、softmax誤差等の拒否条件がある。Phase 2C.1の長L benchmarkはhalf-representable合成FP32入力であり、実モデルの通過率もscaled semantic leafの頻度も不明である。早期に確認し、問題が大きければ全model統合前に判明するようにする。

- 既存Phase 2Aの公開CC0 toy boat固定fixture、専用ComfyUI test process、公開モデル、固定seed/shapeを利用できる範囲で、正規のforwardから代表block/stepの中間tensorまたは統計を取得する独立harnessを検討・実行する。
- 取得対象は今回生成した公開試験のGEMM入力、QKV（Norm/RoPE前後の境界を明記）、scale/amax/誤差、admission status等に限定する。既存の私的output/workflow/history/チャットを探索しない。既存ComfyUIソース/サービスを改変せず、専用copy/hookで行う。巨大tensorは一時的・限定的に保持し、公開commitにはhash/統計のみ。
- 早期・中間・後期blockおよびdenoise stepを代表させる。可能なら代表的な実QKVを既存Component APIに通し、正常/拒否bit分類、half変換誤差、scaled/unscaled選択率、FP32 referenceとの差、時間/VRAMを記録する。
- ComfyUI経路のactivationは将来tela W8A16の全step activationと同一ではない。model/checkpoint/step/conditioning/dtype差を明示し、外部activationの試験を完全な生成品質の証明にしない。
- 実tensorを取得できない場合、具体的な理由、必要hook/fixtureと再現方法を成果物にする。合成half-representable値だけでadmission合格率100%と結論しない。
- 過度な拒否が判明した場合はFP64/FP32 oracleと実activation分布をもとに、数値基準の妥当性、range scaling、精度fallbackの設計・追加容量/性能を提案する。単に閾値を緩める、guardを無効化する、異常を握り潰す変更は禁止。Attention本体の大規模再設計は次の承認事項。

## 6. 検証・性能モデル更新

既存54 CPU tests、Volta CTest4、Python/既存数値試験を基準とし、新規production GEMM・memory harnessの試験を追加する。sm70 SASS、strict spills、memcheck/racecheck/synccheck、mutation、ASan/UBSan、memory profile、graph poison/replayを対象scopeで実行。modern86/89/120 buildを維持し、実GPU canonical/Windows/full model未実施は残gate。

数値試験は小shape全出力FP64、実重み主要投影と可能なら200行列sample、production長のfinite scan・層別query/row×全K、relative L2/max abs/p99/near-zero、丸め・scale・alias・tail・LoRA/Gateの契約を区別。既存prototypeをproduction API合格の代用にしない。

本家ROOFLINE_WARLORD/PERF_ENGINEERINGに沿って、112 TFLOP/s理論と既測TC ceiling96.334 TFLOP/s、HBM read855.3GB/s、PCIe H2D13.08/D2H13.55GB/sを参考にする。同一process ceilingと過去値、HBM下限trafficとcounter実測を分ける。ncu/nsys等は無断導入しない。

Phase 2C.1の入力・旧計算結果を保持し、今回production GEMM、chunk/scratch/prepare、容量削減、offloadの実測を新モデルに反映する。W8A16の追加1.2倍仮定は実現した改善分と二重計上しない。未測定のfixed BF16 projection3%、TE/VAE、実activation fallback、融合/overlapを明示する。fallback未実装時はadmitted条件付き予算と失敗率不明を別記し、fallbackで必ず成功するとは仮定しない。

楽観/標準/悲観、日常141/158（practical/text512）およびhigh、Comfy server実測1569.344/1939.469秒に対する条件付き倍率、500～600秒の余裕/不足、使用可能VRAM、resident blocksを更新。メモリ制約を満たす複数planでの時間予測と推奨planを提示する。Ref2VA重み/合成activationとEros baselineのcheckpoint/生成品質の違いを維持する。Sparkを前提にしない。

## 7. 成果物・完了判定

- docs/volta/phase-2b-rework-report.md: 結論、GEMM方式比較・production実装、実測・精度、memory/performance tradeoff、admission評価、更新予算、次Phase案。
- docs/volta/memory-performance.md: 容量制約、live set/lifetime、Pareto表、実行計画、安全reserve/失敗対策、2D/3で閉じる必須gate。実測と推定を区別し、以後継続更新する。
- docs/volta/prior-art.md、bf16-bridge.md、dense-attention-interface.md: 採用方式、既存契約、未対応事項、新規調査・設計案を追記。
- native/ の最小production GEMM componentと実API tests、scripts/volta/ の独立比較・memory harness・必要な限定prototype、docs/volta/benchmarks/ のmanifest。
- scripts/volta/phase-2b-rework-input.json等と再計算可能なモデル、旧結果を保持する回帰test。
- README.md、implementation-plan.md、test-plan.md、performance-model.mdに今回の承認・Memory–Performance Co-optimization原則・達成範囲・後続必須gateを追記。

| Gate | 完了判定 |
|---|---|
| R1 prior art | fused decode/warp scaling等の実コード比較・実験または具体的阻塞根拠、採否 |
| R2 GEMM | production typed W8A16、W16A16/FP32基準・range契約、prepared weight、chunk、oracle |
| R3 performance | 同一条件の実効時間、先行比較、追加メモリと時間のPareto評価 |
| R4 capacity/safety | 実carve/peak/lifetime、予算制限・失敗・再実行・リーク試験、2D planner案 |
| R5 real activation | 公開固定fixtureでの早期検証または具体的取得阻塞・再現方法、拒否/fallback課題 |
| R6 regression/model | 既存テスト・sanitizer・modern build、候補別新予算と残gate |

個別にPass/Fail/Blocked/Not runを明記。速度・容量・数値品質を同時に満たす方式を推奨し、重大なtradeoffが残る場合は勝手に最終仕様としない。全model memory安全性や動画生成成功はまだ主張しない。

## 8. 作業環境・Git運用

mandarin編集、sweet実GPU。開始時branch/upstream SHAとtree状態を記録し、並行commit（通知workflow等）を保持する。既存CUDA12.9/GCC14、driver、ComfyUI/llama.cpp/venv/OS/モデルを無断変更しない。GPU lockと専用build/process、公開fixtureのみ使用。サービス停止、clock固定、RunPod起動/課金、大容量モデル取得、私的output/history/chat/認証情報閲覧、外部連絡、upstream投稿は禁止。外部source/重み/binary/巨大ログを公開forkへ転載しない。

feature/volta-sm70にreview可能な単位でcommit/push。main/upstream変更、force-push禁止。source hash、開始/終了SHA、実行command、試験件数・失敗・skip、再現手順を報告する。

完了報告冒頭に、(1) production W8A16の成立と先行比較、(2) fused decode/warp scaleの採否、(3) 容量削減と時間のトレードオフ、推奨実行計画、(4) OOM対策と未検証範囲、(5) 実activation admissionの結果、(6) 更新予算、(7) Phase 2Dへの推奨判断を記載する。

**Phase 2D、3A以降の全面統合には別途承認を得る。** メモリ安全性を軽視して性能を追わず、性能を軽視してメモリを節約し過ぎない。

以上。
