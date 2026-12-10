# Phase 2C — 追加比較とfull D128 leaf（全C1契約は未完了）

2026-12-10 JST。依頼書は [phase-2c-task.md](phase-2c-task.md)。Phase 2B.5は承認済みで、W8A16＋FP32内部状態を主設計候補とする。

1. **peisuke FA2はsweetで隔離build/run成功。** L30801のQKV-stridedではFA2＋cast1.307秒、WMMA0.879秒、CUTLASS＋cast0.978秒、新native0.578秒。同じhalf値・seed・H56/D128・layoutで、全候補LSE付き。half出力の丸めとnative FP32出力を区別した。
2. **長Lの第一候補は1Cat H3由来のQ64/K128アルゴリズム。** native FP32出力＋LSEへ限定適応し、先行WMMAより速いfull D128 leafを成立させた。元forkのコードを転載せず、固定BSD headerを外部build依存として使う。FA2は長Lで遅く、strict spillも不合格。
3. **production最小leafは成立、Phase 2C全体は未完了。** prepared half、full noncausal、D=Dv128、MHA、batch/rectangular/stride、FP32 output/LSEまで。FP32/BF16 raw prepare/range guard、causal/GQA/D64/72、prefix/segments/weighted/all-masked等は未実装。defaultはoff、sm70 model inferenceはload前拒否を維持する。
4. **数値・安全性はこの狭い契約内で合格。** 実C++ APIの12ケース、全出力FP64参照、poison後のbit-exact leaf graph、3 mutation、3 sanitizer、strict spill、2回memory profileを確認した。大shapeは全出力finite＋3query×全K×全56headのFP64参照であり、全出力FP64参照とはしない。
5. **標準practical-141/158の初期予算は511.692/603.313秒、最適化仮説は491.436/580.597秒。** daily text512は575.181/667.670秒、最適化554.661/644.701秒。前回のAttention1.3倍仮定を廃止した。生成時間の実測・品質同等のspeedupではない。
6. **GEMM再設計は開始しない。** 次の優先はC1の残契約と短L採用gate。W8A16のfused decode・warp scaling比較は別承認単位へ残す。Phase 2D/3A、Spark、full engine/DiT/Qwen/VAE統合にも着手していない。

## Git・環境・範囲

mandarin開始時はcleanな`1079cb6abea1e6988c441da30fb4a846f68e821f`。originをfetchし、依頼書を含む **`d2034738e273ea60c0da05b0fd5cd0618714286e`**へfast-forwardした。sweetも同じ開始SHAへ同期した。確認したupstream mainは開始時・方式選択前とも **`6e629214acb5a4af14f38e0318350225467aea68`**。mainへのmerge/rebase、force-push、upstream投稿は0。

実装commitは **`c57346d1fd1988019ad0b119b015ebb4c9d28151`**。実測は未commit sourceをsweetへ転送して実行し、最終比較が保存したnative/benchmark source SHA256をcommit内容と照合する。実行HEADを最新commitへ書き換えない。最終HEADは完了チャットと`git rev-parse HEAD`で取得する。

V100-PCIE-32GB、driver580.196.07、CUDA12.9.86/GCC14.3、ECC Enabled、limit250W、memory877MHz。既存`~/venvs/comfy-v100`のPyTorch2.10.0+cu126を比較にだけ使用した。CUDA12.9 cuBLASLtをceiling processへ明示preloadする。clock固定・サービス停止・package/OS/driver更新・モデル取得・RunPod課金は0。初回idleはGPU0%、既存常駐658MiB。専用lockは`/tmp/tela-volta-phase2a.lock`。

1Hz telemetryは合計4881点、SM1072–1380MHz、温度49–79℃、power draw最大304.65W、uncorrected ECC増加0。250Wは設定limitであり、全sampleの上限とはしない。探索・ceiling・初期harness OOMも含む期間の最大used31118MiBで、production leaf単独のpeakではない。終了後はGPU0%・既存常駐658MiBへ戻った。

公開成果物は [最終比較](benchmarks/phase-2c-native32.json)、[build/gate manifest](benchmarks/phase-2c-build.json)、[性能モデル](benchmarks/phase-2c-model.json)。raw JSON/log/CSV、実行source snapshot、binaryはsweetの`build-volta-phase2c/results/`と専用build、mandarinの同名copyに保持する。外部source・binary・重み・巨大SASS/logは公開commitへ入れない。

## C0の選択根拠

| 候補 | 実コード・出力・機能境界 | 判定 |
|---|---|---|
| peisuke FA2 `b12f7a8` / CUTLASS `7127592` | Sm70 8x8x4、非ldmatrix load、P shared buffer、Q128/K64/4warp（causal D96/128はQ64）。FP32 stateだが通常出力はhalf。空行LSEが+Inf、rectangular causalはbottom-right | build/通常数値Pass、long-L性能と8 hot spillで採用しない。原版のempty/mask契約をtelaと同じと称さない |
| tlsneo WMMA `b61a7fb` | Q128/K64/8warp、strided half、FP32 state/output/LSE | native FP32比較基準。旧source-available codeの転載・cherry-pickは0 |
| PyTorch `449b176` / CUTLASS `f88806b` | 既存wheelのSm70 FMHA。最良合法BLHD/BHLD、half outputとFP32 cast、LSEを実APIで取得 | 実行可能な独立比較。native FP32 accumulator outputとは区別 |
| 1Cat H3 `d02a050` / CUTLASS `da5e086` | Q64/K64またはK128、Sm70 FP32 QK/PV/max/sum/output state、half P、元APIはhalf output/LSEなし | 新たな有望候補。K128にFP32 iterator/LSE epilogueを加え、実C++ leafで比較・採用候補化 |
| llama.cpp `0bc838c` | Volta Q64/K64、128threads、同期KV、Q register。最終FP32出力でもPV/再scale stateはhalf。D72はMMA対象外 | scheduling参考。FP32 stateと同一契約ではない。LLM decode結果をH3へ換算しない |
| xormal `7df63f6` | D128はSm70 CUTLASS、長KでQ64/K128。主なreverse/split-K改善はcausal専用 | source比較。独自のnoncausal H3優位は未測定。1Catの有望tileを実機比較し、package全体を導入しない |

最新100 tela forkの公開metadataと追加Web検索も確認した。新しいsm70高性能Denseをfork metadataだけから断定しない。PR235はhead`99b9761`、open、正式review/inline commentなし。本家maintainerのHBM/SOL要求と投稿者のRTX2060測定は確認したが、sweet実測と混ぜない。[台帳](prior-art.md)に固定sourceと権利を記載する。

### 最終同一条件比較

seed702026、Phase2B.5の4つの先行oracle drawを再現してから元5Lを生成した。候補は同じhalf値を共有する。追加daily L31222/34878、短L128/512/1024も固定順に生成する。3layout、各候補を順序反転した2round、長L warmup1/repeat3、その他3/7。表の値はround中央値の中央値。event/wall/min/max、各round前後clock/power/temperature、process allocation peakをJSONへ保持した。allocation peakをkernel workspaceと呼ばない。

<!-- phase2c-comparison-table -->

| L | WMMA FP32 ms | FA2 half→FP32 ms | CUTLASS half→FP32 ms | native FP32/LSE ms |
|---:|---:|---:|---:|---:|
| 128 | 0.087 | 0.155 | 0.084 | 0.114 |
| 512 | 0.426 | 0.663 | 0.371 | 0.438 |
| 1024 | 1.252 | 1.770 | 1.057 | 1.029 |
| 4096 | 16.413 | 23.574 | 14.998 | 10.724 |
| 16384 | 250.396 | 362.341 | 258.964 | 162.684 |
| 30801 | 878.781 | 1307.108 | 978.448 | 577.912 |
| 34457 | 1098.361 | 1637.603 | 1244.357 | 729.382 |
| 31222 | 900.927 | 1339.430 | 1008.849 | 596.117 |
| 34878 | 1128.363 | 1672.527 | 1268.123 | 742.870 |
| 75626 | 5260.151 | 7855.837 | 7623.511 | 3604.872 |

QKV-strided→physical BLHD、full/LSE付き。L128はnative0.114ms対WMMA0.087msで約31%遅い。各roundのmin/maxもWMMA0.0778–0.0942ms、native0.1116–0.1208msと分離した。短L512の小差を勝敗とはしない。**全shapeへの統一採用は保留し、この短L退行を許容する採用には依頼者の承認が必要。** 別short backendかdirect prepareによる解消を第一案とする。nativeのwarm/cold graphは測ったがWMMA graphは今回未測定で、Graph同士の優劣は不明。

<!-- /phase2c-comparison-table -->

kernel-only、copy-only、output cast、prepare-inclusiveを別recordにした。productionのQKV-strided値はnative pack込み、norm/RoPE/range prepareは含まない。half出力をFP32化してもhalf丸めは戻らない。BHLD入力時のWMMAはphysical BHLD出力、他候補はphysical BLHDなので、その行を同じ出力layoutの勝敗に使わない。modelはQKV-strided→BLHDを使用する。

GQAのCUTLASS probeはKV headを計測外に複製し、その費用をnative GQA対応と混同しない。causalはsquareのみを同条件比較した。D64/72、rectangular、GQAの小caseはC0の別系列。native Qwen vision H16/D72、LM H64/Hkv8/D128、Video VAE H32/D64・interleaved、Image VAE H16/D64の実callerを確認したが、それらのfull modelを実行していない。Audio VAE D256は別gate。

## C1 leafと残契約

[確定した狭い境界](dense-attention-interface.md)と`native/src/kernels/attn/compat.*`を参照。`Shape`はHkv/D/Dvを必須metadataとして検査し、GQAや他dimを黙ってD128へ置換しない。型でfull-onlyとし、他maskをこのAPIへ接続しない。contiguous aligned BLHDはscratch0、strided入力はhalf pack、strided出力はFP32 unpackを使う。measure/execute共通carve、caller scratch/stream、DeviceGuard、cold plan attribute、hot alloc/sync/download0。

外部依存は固定2checkoutのHEAD/cleanをCMakeで検査する。必要closureは263 external header（全依存883）で、ATen/torch/c10/curandなし。BSD noticeをbuildの`notices/`へ付属する。CUDA half/CUTLASS halfのABIはsize/alignmentを静的検査する。modern targetから新TUを除外し、既存defaultを保持する。新APIの不正入力はlaunch前に検査するが、device payloadのfinite/range admissionはまだcaller前提である。

full engine probeでは既存`native/src/kernels/attn/dense.cu`のsm70 compileがexit255。ptxasはldmatrix(sm75+)、m16n8k32/cp.async(sm80+)を拒否した。今回のfoundationではfull CLI targetを作らない。未linkなので次の未解決symbolを推測しない。

## 検証gate

<!-- phase2c-gate-table -->

| Gate | 判定 | 証拠・制限 |
|---|---|---|
| C0 | Pass / 全shape採用は保留 | FA2実測、3layout、追加daily/short、7小semantic case。短L128の退行を検出 |
| C1 build | Pass（限定leaf） | Release sm70、modern sm86 build/CPU。native external closure263header、ATen/Torch runtimeなし |
| C1 numeric | Pass（限定）/ 全契約未完了 | C++12case全出力FP64、Graph exact、invalid/3 mutation。largeはsampled queryのみ |
| C1 perf | Pass（長L）/ short採用保留 | 日常4Lと高負荷、pack/LSE込み。短Lの退行を許容していない |
| C1 safety | Pass（small scope） | memcheck0、racecheck0、synccheck0。strict9entry / spill0。profile_mem2回 |
| C1 model | 条件付き更新 | 実leaf実測・fallback感度・31.732GiB cap。full allocator/E2E/品質は未合格 |
| 既存回帰 | Pass | modern CPU54/54、先行fork11/11（実重み200行列/12800点）、Python38＋Torch policy/scan6、skip0。旧2B.5モデルのbyte一致 |
| full model/modern実GPU/Windows | Not run | CFG1/2 model Graph、sm86/89 canonical A/B、Windows buildは未実施 |

通常native比較の最大abs=0.00021065644、relative L2=0.00020348742、LSE abs=1.716969e-06。FP64 oracleに対する既定bar0.002/0.003/0.0001以内。native memory profileのpeak RSS最大140.39MiB、warm write0.00MiB、major fault0、VRAM leak0・orphan0。単独small C++ scopeであり、resident model併存のpeakではない。

<!-- /phase2c-gate-table -->

small native testは全出力の独立FP64参照、非default scale、batch/rectangular/tail、BLHD/BHLD/fused QKV、direct0-scratchとpack/unpack、alias/stride/overflow/dim/GQA/scale/LSE/scratch不正を検査する。graph replayはoutput/LSEをpoisonしてから3回実行し、bit-exact。scale/LSEを壊した実kernelと、replayを消した実testの3 mutantを検出した。

NaN/Inf/±200000/1e30/微小値/相殺を含むFP32 raw prepareの新C++ API、weighted keys、prefix/segments、all-masked、full model CFG1/2、modern実GPUのcanonical A/B、Windows、real activation品質は未完了/Not run。旧Phase2B/2B.5の検証履歴を今回の新API合格へ読み替えない。

## Roofline

本家`docs/HOUSE/ROOFLINE_WARLORD.md`とPERF_ENGINEERINGを確認した。full `test_kernels_roofline`はmodern/model TU依存でsm70 foundationへlinkできないため、同fileの実関数をbuild時に抽出してceilingを計測した。新しいGEMMは実装していない。同じprocessで512MiB float4 read、256MiB float4 copy/D2D、pinned PCIe DMA、production4形のcuBLASLt top16（実際に返った6–7候補）から最良FP16→FP32を測る。

<!-- phase2c-roofline-table -->

| in-process ceiling | 実測 |
|---|---:|
| HBM_READ | 855.326 GB/s |
| HBM_COPY | 754.354 GB/s |
| HBM_D2D | 800.421 GB/s |
| PCIe_H2D_pinned | 13.082 GB/s |
| PCIe_D2H_pinned | 13.553 GB/s |
| TC FP16→FP32（4production形） | 92.649–96.334 TFLOP/s |
| TC INT8/FP8/BF16/TF32 | sm70非対応、N/A |

| L / native pack込み | TFLOP/s | /112理論 % | /実測TC最大 % | 最低traffic GB |
|---:|---:|---:|---:|---:|
| 30801 | 47.068 | 42.03 | 48.86 | 4.864 |
| 34457 | 46.672 | 41.67 | 48.45 | 5.441 |
| 31222 | 46.887 | 41.86 | 48.67 | 4.931 |
| 34878 | 46.951 | 41.92 | 48.74 | 5.508 |
| 75626 | 45.489 | 40.62 | 47.22 | 11.943 |

最低trafficは全QKV一回read＋output/LSE write＋native half pack read/write。実HBM byte数ではない。packed inputのnative scratchはL30801で1263.322MiB、L75626で3101.848MiB。contiguous BLHDは0。

<!-- /phase2c-roofline-table -->

112 TFLOP/s比はdatasheet効率、empirical TC比はSOLとして別記する。full QK+PVは`4*H*Lq*Lk*D`。最低trafficはhalf QKV read＋FP32 output/LSE write、packはhalf read/writeを追加する。実tileはKV再読出し・shared/register/P trafficも持つため、最低trafficから実HBM utilizationを逆算しない。ncu/nsysはsweetに未導入でcounterなし。短Lは同一kernelのwarm/cold graphも保持し、cold poolは64MiB超（V100 L2の2倍超）。大shapeのeager値をCold-L2 Graphと呼ばない。modern向け95%/90% barの達成をVoltaで捏造しない。

## 実測反映した予算

<!-- phase2c-budget-table -->

| workload | 楽観 初期/最適化 s | 標準 初期/最適化 s | 悲観 初期/最適化 s | 標準peak GiB / resident |
|---|---:|---:|---:|---:|
| practical-141 | 456.637 / 436.176 | 511.692 / 491.436 | 760.942 / 742.527 | 27.615 / 47/50 |
| practical-158 | 542.392 / 519.447 | 603.313 / 580.597 | 889.174 / 868.523 | 28.306 / 47/50 |
| daily-141 | 492.453 / 471.725 | 575.181 / 554.661 | 1032.966 / 1014.312 | 27.694 / 47/50 |
| daily-158 | 576.887 / 553.686 | 667.670 / 644.701 | 1183.296 / 1162.415 | 28.385 / 47/50 |
| high | 2010.198 / 1959.854 | 2210.265 / 2160.426 | 3537.903 / 3492.595 | 31.423 / 34/50 |

| ComfyとM一致の系列 | 初期条件付き比 | 最適化条件付き比 | 600秒差 初期 / 最適化 | 3倍予算差 初期 / 最適化 |
|---|---:|---:|---:|---:|
| practical-141 | 3.067 | 3.193 | -88.308 / -108.564 | -11.423 / -31.679 |
| practical-158 | 3.215 | 3.340 | +3.313 / -19.403 | -43.176 / -65.893 |

差の正は不足、負は余裕。2倍予算は両系列の初期/最適化とも内側。標準practical-141は初期511.692秒、158は初期603.313秒で600秒へ3.313秒不足する。GEMM最適化仮説込みは491.436/580.597秒。daily text512は575.181/667.670秒、最適化554.661/644.701秒で、158は600秒へなお44.701秒不足。生成・品質の実証値ではない。

<!-- /phase2c-budget-table -->

W8A16/FP32/full FP32 QKVを初期lifetimeとし、前回GEMM/norm/prepare校正と固定投影3%仮定を保持する。Attentionは実production QKV-strided pack＋native FP32/LSEを使用。追加の将来Attention高速化は0、GEMM1.2倍だけが依然未測定の最適化仮説である。FP32 Attention fallback率0/1/10%を楽観/標準/悲観に置き、Phase2A L30801のFP32 CUTLASS3.083798828秒をproxyとする。他LはN²外挿、LSE/range/allocator付きproduction fallbackの速度保証ではない。

CUDAが報告する使用可能容量32494MiBを保守的にfloorし、外部常駐658MiBを別reserveへ加算した。32GiB nominalだけでfitとせず、whole-block常駐数とtransfer/loadを再計算する。主経路のfitは推定、full FP32 fallbackのlive set/allocator fitは未証明。Ref2VA重み/合成activation校正とEros Comfy実測1569.344/1939.469秒のcheckpoint・品質差を残す。Sparkの未実装効果を予算達成の必須条件に含めない。

## 次の採用判断

長Lでは合理的に方式を選べた一方、L128 QKV-stridedで現backendは約31%遅い。単一backendを全shapeへ採用する判断はしていない。[依頼書§2.3](phase-2c-task.md#23-c1へ進む判断)の「先行より明確に遅い方式を採用する必要がある場合」「依頼者の判断を待つ」に従い、この採用判断を保留する。

推奨は長L leafを保持し、短Lは別backendまたはdirect prepareで解消し、残C1 semantic/prepareを独立oracleで閉じる方針。次の具体的な比較対象は同じ固定CUTLASSの`examples/41_fused_multi_head_attention/kernel_forward.h`にあるstandalone Sm70 FMHA。ATenを不要にできる条件付きinclude、causal offset、stride、bias/LSEをソース確認したが、native FP32/bias適応版は今回未build/未測定である。旧forkの無許諾copyや未測定の優位を前提にしない。短L退行を許容して統一採用する場合だけ、明示の承認が必要。

## 再現コマンドと検証資料

[benchmarks/README.md](benchmarks/README.md)にclone/build/run/collect/modelコマンドを記載した。旧入力・結果は上書きしない。ソースだけでなく実Ctest/sanitizer/mutation/memory log、candidateのnumeric/LSE、coverageとtimingをcollectorで照合する。偽のpass、欠測、負/NaN時間、壊れたLSE、後続sanitizer失敗、使用可能容量超過を回帰試験で拒否する。
