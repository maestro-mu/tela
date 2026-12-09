# Spark Sparse Attention — Phase 2A移植可能性

対象ソースSHA: `c8dc9680558a89e22b56c7f571126ab09a4942d1`。**設計と見積もりのみ。VoltaでSparkを実行・移植していない。** 最終更新値は[感度JSON](benchmarks/spark-sensitivity.json)と[Phase 2A報告](phase-2a-report.md)を参照する。

## 呼出経路と責務

| 責務 | 固定SHAのソース | 内容 |
|---|---|---|
| policy/step切替 | [plan/make.cpp](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/plan/make.cpp#L165)、[plan/plan.h](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/plan/plan.h#L39) | `ceil(steps*warmup)`。既定0.2なので8 forwardなら最初の2回はDense |
| layout/reblock/reuse | [plan/spark.cpp](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/plan/spark.cpp#L100)、[DiT呼出](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/models/h3/dit.cpp#L230) | sparse segmentを前方へ並べ、head別permutationを作る。必要なら直前stepのreblock結果を再利用。Qのtail reuseとroutingの再利用は別 |
| 準備とworkspace | [spark/spark.cu](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/kernels/attn/spark/spark.cu#L63) | Q/K/V quantize、pool/centroid、summary、keys/key_count/unroutedを準備。scoreはtoken N²でなくtile数T²、keysは16 bit |
| routing | [route.cu](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/kernels/attn/spark/route.cu#L17) | centroid Qとpooled Kでscore、radix histogram/ballotによる選択、同点処理、全dense-tail keyを追加、未選択tileのbitsetを作る |
| exact/summary | [exact.cu](https://github.com/maestro-mu/tela/blob/c8dc9680558a89e22b56c7f571126ab09a4942d1/native/src/kernels/attn/spark/exact.cu#L822) | 選択key tileのQK/PVとonline softmax。未選択領域にもsummary K/Vを読む。dense query tailは全keyを処理。ここでのexactは選択後の演算であり、Dense全体と数学的に等価ではない |

## Voltaの障害と候補

| 部分 | 現行依存 | 独立したVolta案とリスク |
|---|---|---|
| routing score | `layout.cuh::tile_qk` → INT8 TC `mma_s8_sat`、`cp.async` | 小さなFP16 TC GEMMまたは既存DP4A。ただしscore丸めがtop-k境界・同点順序を変える。FP32/INT32 reference、選択集合と時間を別途検証 |
| selection | histogram、ballot、shared memory、16 bit IDs | 基本アルゴリズムを再利用する候補。PDL等のISA境界を分離し、partial tile、同点、全maskの契約を維持 |
| exact QK/PV | INT8/FP8/FP4 TC、`ldmatrix`、`cp.async`、packing | Sm70 FP16 TC＋FP32 online softmaxを基礎に、選択tileのgatherとsummary maskを実装。PVをDP4Aへ直接替える案は確率の量子化誤差・速度とも未測定 |
| quantize/summary/reblock | BF16 storage、pool/anchor、permutation、PDL | BF16値域bridgeが必要。scale/clampで意味を変えて成功扱いにしない。FP16またはFP32 stagingの追加trafficを含める |
| Denseとの共有 | online softmax、dtype境界、output/mask、norm/RoPE | 最初にSm70 Dense leafを確立し、そのtile算術を共有する候補。現行32/64/128 tileのfragmentを機械的に移植しない |

[PyTorch Sm70 FMHA](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L90)は既存環境で実行できたDense候補。accumulator/softmaxはfloat、storage/outputはFP16。vendored CUTLASSのSm70 MMAも候補だが、vendored MMAがあること自体はFMHA完成を意味しない。xFormersは既存venvにないため導入していない。外部kernelのコードは今回コピーしていない。

再利用時はPyTorchの[BSD形式ライセンス](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/LICENSE)、個別FMHAヘッダーのnotice、CUTLASS BSD-3-Clauseを固定revisionで保持し、ソースとバイナリ双方のnotice条件を確認する。production採用判断は次Phase。

FMHAヘッダーはATen Philox、c10例外、複数の独自MMA/epilogueヘッダーにも依存する。PyTorchを含まない本体へ1ファイルをコピーするだけでは使えず、dropout不要の境界、依存するCUTLASS版、workspace/mask/stride ABIを切り出す調査が必要。[固定revisionのinclude一覧](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L1)

## 保持率と実仕事量

tile=64、`T=ceil(L/64)`、`V=floor(video_rows/64)`、`D=T-V`とする。保持video tile数は`k=min(V-1,max(1,round(p*V)))`。headあたりの選択exact tile pairは次式。

```text
selected_pairs = V*(k+D) + D*T
summary_pairs <= V*ceil(V/64)
effective_work_upper = (selected_pairs + summary_pairs)/T²
```

summaryは64個ずつまとめてMMAされ、未選択bitのないgroupは省略可能。上式のsummary項は全groupが必要な上限。tailの無効laneも実行tileに含める。routing score自体は約`2*H*T²*d`、Dense主計算は`4*H*L²*d`だが、小さい演算量だけでroutingのlatencyを無視しない。

| 保持率p | daily-141仕事率上限 | daily-158 | high |
|---:|---:|---:|---:|
| 75% | 78.2% | 78.1% | 77.5% |
| 50% | 54.8% | 54.7% | 53.3% |
| 25% | 31.4% | 31.2% | 29.2% |

これはtext512・参照なしの解析shape。実際のprompt91や参照ありではT/V/Dを再計算する。100%保持にもsummaryを必要とする上限が出るのは、現行policyが`k<=V-1`であるため。

## 時間とbreak-even

全体時間は`T_non_attention + T_dense*(w+(1-w)*f/eta) + T_route + T_select + T_gather + T_other`。`w=2/8`、疎kernelの相対実効効率`eta=0.8`は**仮定**。`f`は実仕事率で、top-k保持率とは別。routing等は全400 block-forwardの合計10/30/100秒を掃引する。準備・softmax・summaryの重複加算を避けるため、summary仕事はfに、追加の準備等はoverheadに置く。

break-evenの追加時間上限は`T_dense*(1-w)*(1-f/eta)`。f=100%ではeta低下だけでDenseより遅く、75%では小さな追加時間でも利点が消える。f=25%でも4倍高速にはならない。最終の全体秒数と各条件の上限は[生成JSON](benchmarks/spark-sensitivity.json)。

## 優先順位

まずDenseのFP16 TC/layout経路とBF16値域bridge、長K code-dot誤差を解決する。Sparkはrouting＋exact両方の再設計が必要で、独立6–12日程度の試作に加え、reblock/summary/数値・品質試験を含め**追加2–4人週**を見込む（未実施の工数見積もり）。Denseが目標へ届く場合、Sparkを必須にしない。

品質、時系列一貫性、音声、lip-syncへの影響は未検証。将来は同一latent・seed・schedule・モデルでDense対Sparkを比較し、選択率だけでなく実tile数、route/exact時間、latent誤差、RGB/PCM、temporal flickerを記録する。今回、Phase 2C実装には着手していない。
