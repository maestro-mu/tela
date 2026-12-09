# Volta Phase 2A 実測報告

2026-12-10 JST。開始SHA `c8dc9680558a89e22b56c7f571126ab09a4942d1`。**推奨は条件付きGo。継続投資する性能上の価値はあるが、BF16値域・code-dot・全体品質gateの通過を条件とする。** Phase 1/1.5は承認済みのまま保存し、productionの推論ソース・CMake・main/upstreamを変更していない。

## 判断に使う測定

| 項目 | 結果 | 判定範囲 |
|---|---|---|
| ComfyUI daily-practical / daily-141 | 640×1152、141 frame /24fps、Eros orthfix INT8、LCM/simple、CFG1、8 forward。server **1569.344秒**、API wall **1571.077秒** | 単発。warm OS pagecache、新規request、node cacheなし。telaの実測speedupではない |
| ComfyUI daily-158 | 同じモデル/graph、158 frame。server **1939.469秒**、API wall **1941.397秒** | 単発。実latent `[1,24,47,72,40]`、audio `[1,32,2,263]`、text91 |
| FP16 Attention | L31222: **30.30 TFLOP/s**、L34878: **30.14 TFLOP/s**、L75626: **28.29 TFLOP/s** | 全H56/d128、仕様112 TFLOP/s比27.1/26.9/25.3%。FP64抽出query oracle合格 |
| raw FP16/FP32 GEMM | 大Mの主要4行列で**71.42–77.59 TFLOP/s**（仕様112比63.8–69.3%） | FP16 random oracle合格。一括INT8 code-dotは極端値で誤差最大**11216**、互換候補として未合格 |
| K≤1024部分和GEMM | 大Mで**43.13–44.02 TFLOP/s**（仕様112比38.5–39.3%） | FP32合算込み。20 production shapeのFP16抽出oracle合格。code oracle36条件も検査点の差0 |
| HBM / PCIe | HBM copy **808–816 GB/s**、pinned H2D **13.1 GB/s**、D2H **13.5–13.6 GB/s** | copyはread+write合算、転送は一方向。256 MiB/1 GiB等、L2より十分大きいbuffer |

数値の詳細、中央値・min/max・p10/p90、warmup/反復、workspace/メモリ、source hashは[manifest一覧と再現手順](benchmarks/README.md)。最終の推定秒数、条件付き比率、必要なAttention効率は[性能モデル](performance-model.md)、[判定用計算](benchmarks/decision.json)へ集約する。

## 継続判断と全体時間

部分和GEMM、packed Attention、変換/別pass epilogue、実測を基にした非DiT予算を使う。全体は**未実装telaの推定**。最適化案のGEMM1.2倍・Attention1.3倍・変換fusionは未達成の仮定で、quality=unverifiedを維持する。

| 系列 | 初期案 楽観/標準/悲観 s | 最適化案 楽観/標準/悲観 s | baseline/標準推定 初期→最適化 |
|---|---|---|---|
| Eros日常141・text91 | 719 / **752** / 841 | 555 / **588** / 677 | **2.09→2.67**（条件付きコスト比） |
| Eros日常158・text91 | 880 / **914** / 1008 | 679 / **713** / 807 | **2.12→2.72**（同上） |
| 標準H3分析141・text512 | 752 / **793** / 909 | 584 / **626** / 741 | matched baseline欠測 |
| 標準H3分析158・text512 | 926 / **970** / 1090 | 718 / **762** / 882 | matched baseline欠測 |
| high・text512 | 4216 / **4280** / 4462 | 3247 / **3311** / 3494 | 動画baseline欠測 |

2倍に必要なbaselineはEros141初期1504秒/最適化1175秒、Eros158初期1828秒/最適化1426秒。実測1569/1939秒に対し、初期案の2倍達成余裕は約4.2%/5.7%しかない。楽観/標準/悲観は実行間の信頼区間ではなく、残る予算の仮定範囲。大きな数値修正・未知のbridge/ConvRotコストで2倍を割り得る。

500–600秒は141の最適化標準588秒で届く可能性があるが、158の最適化標準713秒は届かない。158の600秒には、他stageを最適化案のまま固定してもAttention実効効率約**40.9%（45.8 TFLOP/s）**が必要。実測packed約22.8%、連続layout約26.8%より大幅に高い。141の600秒は約29.9%、500秒は約43.1%が必要。これは必要なcompute条件で、追加の帯域・品質制約を無視した十分条件ではない。

したがって「2倍以上を狙う継続開発」は推奨する。最初はDense/layoutと値域・整数精度の限定gateへ投資し、全体品質と追加コストを確認してから全面移植を判断する。500秒を保証する判断や、158 frameでSparseなしに600秒を約束する判断はしない。Phase 2B以降の開始を今回承認したという意味ではない。

## ComfyUIの比較条件と品質確認

専用port8289、専用base/user/output/temp、既存venv・モデルを使用。共有8188 serviceとllama-serverは停止・再設定していない。モデル/LoRA/入力の探索に私的workflow/history/outputは使っていない。task §3.1で認められた新規公開fixture（blue toy boat、six-section、発話なし、seed702026、参照/LoRAなし、CC0）を固定した。canonicalは変更していない。

Erosのファイル全体SHA256は公開LFSの`267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`と一致。[固定revision](https://huggingface.co/TenStrip/10Eros-Max/blob/252b9650c8477c61747ddf10f11c43eb82fc19a8/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors)、[全モデルhash](benchmarks/model-hashes.json)。公開[model card](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/README.md)のLCM/simple候補を使った単段Dense条件で、SLA/VSAや二段生成を再現した条件ではない。checkpoint内のattention設定・gate keyは0件で、独自sparse設定の混入を確認しなかった。

ComfyUI SHAは`9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`。既存の`comfy/text_encoders/qwen35.py`変更は保存し、今回触れていない。PyTorch2.10.0+cu126、comfy-kitchen0.2.42、dynamic VRAM、`--use-pytorch-cross-attention`、manual cast FP32のstartup logを確認。baselineの各SDPA呼出dtype/内部kernelは個別にはprofileしておらず、FP16 microbenchと同じ計算precisionとは称さない。

141 frameは8 forwardが191.17–192.39秒、KSampler全体1532.69秒。CLIP load+encode3.82秒、Video VAE27.82秒、Audio VAE0.29秒、出力2.52秒。refinerとfirst-forward内のdynamic weight loadは分離できない。node/forward間で同期し、検査のreadbackとAPI pollはwallに含む。server timestamp基準とAPI wallの差は1.73秒。これは計装したinstanceの測定で、通常serviceの無計装時間との比較ではない。

158 frameはKSampler1898.33秒、CLIP load+encode3.50秒、Video VAE31.48秒、Audio VAE0.31秒、出力3.80秒。映像158 frame/6.583333秒、音声6.575秒（audio latentの40Hz丸めによる8.33ms差）。RGBは有限、RMS0.493、平均frame差0.0164、音声RMS0.00443。こちらもcontact sheetで移動を確認した。141→158のserver時間増加は23.6%で、実L²比約25.1%と整合する傾向だが、単発2条件から一般則とはしない。

textは91 rowsで、解析用512と異なる。日常141の実Lは**30801**、158は**34457**。両方を別Attention/GEMM shapeで測る。standard-H3 Euler/text512系列とEros LCM/text91系列を分け、Erosの時間を標準H3のmatched baselineに流用しない。標準H3のfull baselineとhighの動画生成は未実施。日常条件2種類とkernel評価を優先し、長時間生成を各条件1回に削減したため、baselineの中央値・実行間分散は欠測。

141 frameはffprobeでH264・640×1152・24fps・141 frame・5.875秒、AAC stereo32kHz・5.875秒を確認した。RGBは有限、RMS0.547、平均frame差0.0148、音声は有限、RMS0.00573。最初/中央/最後のcontact sheetでboatの移動を確認した。黒一色、完全停止、無音の兆候なし。これらはComfy出力の健全性確認で、telaとの品質同等性は未検証。

## AttentionとGEMMの意味

既存PyTorchのmemory-efficient CUTLASS経路を明示選択。全shapeで`aten::_scaled_dot_product_efficient_attention`をprofileし、多数shapeで`fmha_cutlassF_f16_aligned_32x128_rf_sm70`を確認した。一部profileにはCUDA kernel event名が含まれず、全shape全pathの個別CUPTI event取得を達成したとは扱わない。Flash指定はsm80以上を要求して失敗。APIが成功しただけをFlash使用の証拠にしていない。xFormersの新規導入はしていない。

FP16 Q/K/V/output、FP32 accumulator/online softmax、非causal Dense、全56 headを一括処理。小Q/K、tail、異長、causal、padding、all-masked（zero出力）のoracleに合格。productionは3 query×全KのFP64基準で、relative L2約2.8–2.9e-4。packed pathも独立に比較した。全tensorのFP64比較ではない。

連続BHLDのkernelと、BLHD由来のstrided入力・contiguous出力のforwardを分けた。L31222は0.923秒対1.048秒、L34878は1.157秒対1.394秒、L75626は5.796秒対8.643秒。差にはlayoutによるkernel実効性能差もあり、copy単独コストではない。高負荷で日常shapeの効率をそのまま流用できない。packed計測のtorch peakは約2.9/3.3/7.1 GiBで、比較用の両layout入力を同時保持するharnessの値。全推論のVRAMではない。

GEMMはCUDA12.9/GCC14 C++20の独立`.so`、実runtime12.9/実cuBLASLt12.9.2、sm70 SASSで実行。X/W FP16、compute/output FP32、beta0、workspace32MiB。M1/128/2048/31222/34878/75626と実L30801/34457を区別し、2048行chunkと実tailで全Mを処理した。algorithm/layout/stride、Tensor Core名、サンプル誤差は[データ](benchmarks/gemm.json)に記録。

CPU INT32 reference（最大K×127²<2³¹）と比較した一括code-dotは、small shapeで最大224、production N/K・M128の極端値で最大11216の差。FP32 accumulatorという指定だけで整数厳密性を保証できない。K≤1024の部分和＋FP32/FP64合算では今回の検査点は差0だったが、ConvRot/scale/bias/次層quantを含むproduction互換性の一般合格ではない。raw高TFLOP/sだけでGoにしない。

別のFP32 Attention試験はL30801で2.946秒・9.23 TFLOP/s（仕様14比66.0%）、packedで3.084秒。FP16の連続kernel0.899秒との差は約3.28倍。FP32経路へ広く退避する設計では速度目標が厳しくなる。ただしbaseline内部の個々のSDPA dtypeを測っていないため、Comfyの遅さの全原因とは断定しない。

## 基礎gateと欠測

| gate | 状態 |
|---|---|
| CC/SM/VRAM/PCIe | sm70、80 SM、32768 MiB、Gen3×16。driver580.196.07、ECC有効、250 W設定を維持 |
| VMM | capability=1、2 MiB単位でreserve/create/map/access/write/read/unmap/release成功 |
| SMEM | default49152 bytes、opt-in98304 bytes。96 KiB kernelを実行/readback成功 |
| sm70 compile/SASS | CUDA12.9.86/GCC14.3、C++20、警告0、SASS確認。自作kernelは8 registers、stack/local/spill0 |
| sanitizer | standalone probeのmemcheck/synccheckは0 errors、racecheckは0 errors/0 warnings/0 hazards。full modelの代替ではない |
| メモリprobe | `profile_mem.py --repeat 2`合格。peak RSS1076/1202 MB、swap/major faults/VRAM leak/orphans各0、warm write0.03 MB。process初回もOS cacheはwarm |
| CPU / 計算ツール | CPU53/53、0 skip。モデル19 tests、旧入力JSON完全一致、測定秒数を壊すmutationで失敗 |
| BF16値域 | 単純FP16 castで有限値6件overflow。scale復元でも極小値4件消失、最大absolute差16.01。production bridge未合格 |
| Qwen/VAE contracts | causal GQA（H64/KV8、L91/512）、vision H16/d72/L4096、VAE window/globalの6条件oracle合格。efficient SDPAのdirect GQAは非対応で、K/V明示展開込み0.090/0.290ms。prefix/segments/weighted keys/全model shapeは未合格 |
| 本体sm70 / P2-02 | 未実施。modern-only TUの分離と中央policyが必要なことを再確認。standalone合格で置き換えない |
| full graph/race/spill/quality/modern GPU | 未実施。sm86+89 canonical A/B、full production racecheck/synccheck、graph/eager、全allocator、Windowsを後続必須gateとして維持 |
| NVMe / DP4A / norm等 | NVMe専用file・新DP4A最適化は未実施。ConvRot/norm/SwiGLUのVolta実測とGEMM一連融合計測は欠測で、別予算を残す |

Comfy141の全GPU peakは32090 MiB（共有service込み）。clock中央値1245MHz、温度中央値76℃、power中央値245.87W。pmonでは既存2 serviceに計算負荷を観測せず、占有346/308 MiBを維持した。外部serviceをlockで排他してはいない。1Hz telemetryは全体の負荷を示し、外部負荷を完全に排除した保証ではない。clock/power/ECC/driver/Toolkit/OS/既存venvは変更していない。

158の全GPU peakは32108 MiB。telaメモリ計画の24.5–30 GiB（high標準28.3 GiB）は別の解析値で、実装後に実測する必要がある。部分和用に追加224 MiBのFP32 accumulator予算も加えた。

## Sparkと次の承認単位

[Spark分析](spark-feasibility.md)ではrouting/selection/exact/summary/reblock/reuseの責務を固定SHAで追い、INT8 TC、ldmatrix、cp.async等の障害を分けた。保持率25%でも実仕事率上限はdaily約31%、high約29%。2/8 Dense warmup、疎kernel効率、routing等の追加時間を含むbreak-evenを計算する。品質・時系列・音声への影響は未検証。SparseをDenseと同等品質と仮定しない。

実仕事率25%、相対効率0.8、全render追加30秒なら、初期案からEros141は約572秒、158は約669秒、highは約2527秒の推定。実仕事率75%ではbreak-even追加予算がEros141で約19秒しかなく、追加30秒ならDenseより遅い。保持率25%を実仕事率25%と混同しない。Denseの最適化とSparseを併用する158/600秒条件などは[判定JSON](benchmarks/decision.json)に示す。Sparkは追加2–4人週の仮見積もりで、まずDenseの数値・layoutを優先する。

次の最優先案は、Denseのlayout/backend境界とBF16値域・INT8 code-dotの精度対策の小さな検証単位。Spark本格移植や推論pipeline統合は、数値・全体時間・品質gateを見て別途判断する。**Phase 2B/2C以降は未着手で、今回の依頼範囲に含めない。**

## 成果物

[README](README.md)に案内を集約。[benchmark source](../../scripts/volta/benchmarks/)、[manifestと再現コマンド](benchmarks/README.md)、[更新入力](../../scripts/volta/phase-2a-input.json)、[raw上限参考入力](../../scripts/volta/phase-2a-input-raw.json)、[性能モデル](performance-model.md)、[Spark分析](spark-feasibility.md)、[実装計画](implementation-plan.md)、[テスト計画](test-plan.md)。生ログ・動画はsweetの専用build/outputに保持し、小さな公開可能データだけcommitする。
