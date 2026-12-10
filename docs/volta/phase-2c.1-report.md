# Phase 2C.1 — Volta Dense Attentionの機能・Prepare完成

2026-12-10 JST。[依頼書](phase-2c.1-task.md)に従い、承認済み1Cat Q64/K128の長L方式を維持し、typed componentのsemantic/Prepare/admissionを実装・検証した。L≤128の専用最適化・追加fast backendは行っていない。GEMM再設計、Phase2D/3A、Spark、full model port、upstream PRは未着手。

## 成果とgate

| Gate | 結果 | 範囲 |
|---|---|---|
| C1.1 prior art | Pass | main/PR235/tlsneo/1Cat/FA2/xormalの固定source確認、既存2 root/noticeを維持 |
| C1.2 semantic | Pass | full/causal/rectangular/GQA/D64/72/128/Dv、batch/layout、複数segments/prefix、weight、length/padding、empty/LSE |
| C1.3 Prepare | Pass（確定した近似・明示失敗契約内） | raw FP32/BF16、weighted/unweighted RMS、split/matrix RoPE、QK/PV scale、FP32/BF16 output |
| C1.4 safety | Pass（component） | CTest4、CPU54、Python44+6、mutation14+3、ASan/UBSan/LSan、3 CUDA sanitizer、spill0、graph、memory profile |
| C1.5 perf | Pass | old/new同一値の長L leafを維持、raw prepare込みを全実日常4L+highで測定 |
| C1.6 model | Pass（条件付き予算） | 実carve/lifetime・各stageを反映。未実装fallbackの成功を仮定しない |
| full model graph/CFG1・2 | Not run | sm70 model capability=falseを維持。component graphとは別gate |
| sm86/89実GPU canonical A/B、Windows | Not run | 対象機/OSなし。modern86/89/120 Release buildとCPU suiteは通過 |
| real activation admission、Audio D256、caller cache writer | Not run / explicitly unsupported | 後続承認のmodel adapter gate。D256をD128へ変換しない |

これはisolated production componentの完了であり、全model inference/品質/生成時間の実証ではない。確定APIと数値制限は[interface](dense-attention-interface.md)を参照。

## Git、source、環境

mandarin/sweetは`bd44054f393b1ad185d7b06becf7442ba355ee68`からoriginをfetchし、`45298033e33eafd45016c06c0510048b33edced2`へfast-forwardした。upstream mainは開始・終了確認とも`6e629214acb5a4af14f38e0318350225467aea68`、PR235はopen/head`99b976103656b84790ab405c3598e399ec191043`。upstream merge/rebase、main変更、force-push、PR投稿は0。実装commitは`7c664aea4e3df380c29a8690080d745747cae446`。push時に並行追加されていた`50b905711d1fa859b12e74f12df17f3d3882e532`（CI通知workflow）を保持して同feature branchへmergeした。最終HEADは完了報告/`git rev-parse HEAD`で取得する。

V100-PCIE-32GB/sweet、driver580.196.07、CUDA12.9.86/GCC14.3、ECC Enabled、250W limit、memory877MHz。既存常駐658MiBを保存し、`/tmp/tela-volta-phase2a.lock`で専用実行した。clock固定、service停止、package/driver/OS/venv変更、RunPod、新規モデル取得、私的output/history/認証情報閲覧、手動の外部連絡は0。

固定1Catは`d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASSは`da5e086dab31d63815acafdac9a9c5893b1c69e2`。外部header 263件のclosure/hash、BSD notices、binary SHA、ldd/SASS、実行source hashを[build manifest](benchmarks/phase-2c.1-build.json)に保存する。Torch/ATen/c10はnative依存に含めない。旧比較binaryのSHA256はPhase2C記録の`aab429a5e60c0604232cbdf9b89998fc54033ab92052b4c9970f31e877d56442`と一致した。

測定HEADはsourceを転送した時点の`45298033e33eafd45016c06c0510048b33edced2`である。未commit sourceを実行したことを隠さず、source SHA256を実装commit内容と照合済みである（manifestの`implementation_commit`/`committed_source_count`）。旧report/manifest/inputは改変しない。

## production実装

`compat.h`のtyped `Component/Request`はRaw FP32/BF16、prepared half、FP32/BF16 outputを区別し、全binding/streamをcold planで検証する。B/Lq/Lk/Hq/Hkv/D/Dvとint64 strides、host immutable segments、BF16 prepared prefix、device lengths/weightsを扱う。D/Dv64/72を128へzero-padし、元Dのscaleと元Dvのtruncationを保持する。

causalはsegment-local top-leftに明示offsetを加える。prefixは全体可視、currentは自segmentだけ。weight0はmask、正値のln(weight)はscale復元後に加える。prefix/currentを1つのonline FP32 stateへ取り込み、空prefix→有効currentも処理する。padding/weight0/unused prefix/不可視KはV peakから除外する。可視keyのないqueryはPrepare/range判定からも外し、別segmentの値域でall-masked rowを誤拒否しない。

full/MHA/no metadata/no scaleは既存1Cat Q64/K128。追加semanticsとscale復元はQ64/K64の専用leafで同じSm70 TC primitivesを使う。Lによるbackend追加ではない。fast wrapperへ渡す引数も既存DirectParams/LSEとadmission guardに限定した。QK/PV accumulator、max/sum/output/LSEはFP32、Pはhalf。N² score allocationは0。

Prepareはpeak-scaled RMSのepsilonを保持し、Q/K別Norm/RoPE、H3 BF16 2×2、Qwen/VAE float2/partial pairsを扱う。hidden-state modulationや軸/position生成は既存model側の責務であり二重適用しない。Q/K row別exponentはsoftmax前に復元、Vは全有効KV head peakを確定してからhalf化・output復元する。

caller-owned scratch/statusを使い、hot device allocation/host sync/downloadは0。異常GPU contentsはbitsetで通知し、全output/LSEをNaNにする。clamp、0成功偽装、無言fallbackはない。callerは結果待ち境界でstatusを確認する。**admissionは指定riskの検出であり、任意FP32入力のFP64 error bar/near-zero relative accuracyの証明ではない。** この境界を実activationで満たす頻度は未測定。

## 数値、異常系、graph

既存prepared D128 leafの12 oracleに加え、実C++ Componentで32 numeric casesを実行した。小shapeは全出力FP64。raw/prepare済みoperandの参照を分け、staged全Q/K channel、zero padding、partial RoPEの未回転suffix、epsilonを独立FP64で確認する。BF16 outputは内部FP32 resultのRNEとbit-exactに照合する。build manifestにはraw/prepared別のhead軸・query軸のmax absolute error配列も保存した（他軸について最大を取る）。

normal C++ max absolute barは（prepared0.002/raw0.004）×max(1,visible V peak)、row別relative L2≤0.004またはnear-zero abs≤1e-6。LSEはprepared0.0001+2^-20|ref|、raw0.005+0.002|ref|。従来Dense12ケースのC0絶対barは変更しない。long実測は全出力finite、small≤1024は全出力FP64、longは5 query×全K×全56 headのraw FP64で、全出力FP64とは称さない。

| case | max abs | relative L2 | p99 abs | near-zero abs | LSE abs | 判定 |
|---|---:|---:|---:|---:|---:|---|
| qk-range-scale | 0.000139709932 | 6.98680039e-05 | 6.84808267e-05 | 3.91017338e-05 | 3.90009276e-07 | Pass |
| pv-range-scale | 0 | 0 | 0 | 0 | 9.5232715e-09 | Pass |
| wide-norm | 0.000247960673 | 0.000132787827 | 0.000157194213 | 7.23549076e-05 | 0.000616981783 | Pass |
| constant-wide-rms | 1.21918592e-08 | 3.7355436e-08 | 1.21918592e-08 | 0 | 5.07913763e-07 | Pass |
| tiny-rms | 2.70930206e-09 | 1.57537512e-08 | 2.70930206e-09 | 0 | 6.33527524e-08 | Pass |
| cancellation | 0 | 0 | 0 | 0 | 1.33325804e-08 | Pass |
| empty-prefix-before-current | 9.12832818e-05 | 9.24178771e-05 | 5.66582037e-05 | 1.90303457e-05 | 2.29075173e-07 | Pass |
| masked-query-range-isolation | 8.09612325e-05 | 0.000117982138 | 6.58961585e-05 | 1.68865043e-05 | 1.20653852e-07 | Pass |

| class | 期待結果 |
|---|---|
| Q/K raw NaN/Inf | nonfinite_inputを含む非zero status、全output/LSE NaN |
| 有効Vに1e30と1e-30を混在 | conversion_loss、成功0に偽装しない |
| finite weighted RMSの出力overflow | transform_overflow |
| Q/K1e30のFP32 logit overflow/risk | arithmetic_overflow |
| finite FP32 outputがBF16へ丸めるとInf | arithmetic_overflow、BF16 NaN poison |
| Q=[2048,2049], K=[1,-1] | precision_loss（half QK相殺） |
| Q=[4096,1,4096], K=[4096,1,-4096] | precision_loss（FP32 accumulation相殺） |
| V=[2^24,−(2^24+2)] | precision_loss（V変換相殺） |
| logits[−30,0], V=[2^100,0] | precision_loss（half P underflow×V） |
| logits[2^-24,0], V=[2^24,−2^24] | precision_loss（expf/half P丸め） |
| Q±0.625、K1±2^-12、V±31 | precision_loss（小さいlogit lossの出力増幅） |


これらのexpected rejectionを成功ケースの平均へ埋めない。host shape/GQA/stride/overflow/null/alias/metadata count/Norm/RoPE/stream/scratch不正、device current/prefix/query lengths・weightsを検査した。mask方向、prefix欠落、segment漏れ、weight、QK/PV scale、LSE、empty/tail、epsilon、P guard、出力増幅guard、alias、graphの14 mutationを実API testが全て検出した。legacy3 mutationも検出した。

component graphはscratch/output/LSE/statusをpoisonして3 replayでbit-exact。weight/lengthの失敗→成功→失敗も同じgraphで検証した。full model graph/CFG proofを代用したとはしない。

## 安全性と再現

- Release sm70 CTest4/4、modern CPU54/54、Python44+6、全てfail0/skip0。
- ASan/UBSan/LSanはhost .cpp/testsをinstrumentし4/4。CUDAとのshadow mappingには`ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1`を使用した。[NVIDIAの説明](https://developer.nvidia.com/docs/drive/drive-os/6.0.9/public/drive-os-tensorrt/pdf/NVIDIA-TensorRT-8.6.12-Developer-Guide-for-DRIVE-OS.pdf)に従い、leak検出は無効化しない。
- CUDA memcheck0 errors、racecheck/synccheckはDense+Componentの4実行でhazard/error/warning0。小shape/tail/multi-CTA/adversarialを対象にし、長Lのsanitizer完了とは称さない。
- sm70 strict spillはSTACK0/LOCAL0/STL-LDL0、hot/cold spill0。SASSにはHMMAがあり、LDSM/LDGSTSは0。
- memory profile2回、VRAM leak0、OOM/orphan0、warm writes<1MiB。big shapeの実allocated peakは下表の別scope。
- style/perf lintは0 violations。modern86/89/120 buildの既存・未変更コードにcompiler warning/既存kernel local-memory warningがあるため、全modern treeの0-warning/0-spillを新たに主張しない。今回のsm70 production buildはwarning0。

正確なcommandsとraw hashesは[再現手順](benchmarks/README.md)とbuild manifestへ保存する。新しいhost shared cache/thread stateは追加していない。modern CPU concurrency regressionは通過したが、新しいTSan5× proofを実施したとはしない。

## 性能

prepared比較は同じhalf値・H56/D128・full・QKV-strided→BLHD・FP32 output/LSE、2 roundの順序反転、warmup/反復/event/wallを保存した。全10 shapeでold/new output/LSEはbit-exact。

| L | 旧2C binary ms | 今回legacy leaf ms | new/old |
|---:|---:|---:|---:|
| 128 | 0.106 | 0.105 | 0.9905 |
| 512 | 0.409 | 0.414 | 1.0138 |
| 1024 | 1.021 | 1.030 | 1.0085 |
| 4096 | 10.592 | 10.554 | 0.9965 |
| 16384 | 160.155 | 159.481 | 0.9958 |
| 30801 | 571.524 | 580.781 | 1.0162 |
| 34457 | 719.089 | 724.372 | 1.0073 |
| 31222 | 596.796 | 592.552 | 0.9929 |
| 34878 | 739.438 | 742.394 | 1.0040 |
| 75626 | 3565.499 | 3761.625 | 1.0550; shared-binding追試 0.9847 |

高負荷の最初の独立allocation A/Bはnew/old=1.0550だった。入力だけでなくscratch/output/LSE addressも共通にした4 roundの追試は旧3700.378ms、新3643.737ms、比0.9847、bit-exact。初回差と追試を両方保存する。clock/実行順/addressを分離していない初回値だけからコード退行の原因を断定しない。[追試manifest](benchmarks/phase-2c.1-paired-leaf.json)。

L128の前回tlsneo0.087ms/native0.114msの差は承認済み。今回の短L値は回帰記録で、最速化gateにしない。

raw componentはFP32 packed QKV、weighted RMS eps1e-5、H3 BF16 matrix RoPE48 pairs、range/half/admission、FP32 output/LSEまで。合成入力は既存seed702026のhalf-representable FP32値であり、実activationの失敗率を代表しない。

| workload / L | fused transform+pack ms | range/half/admission ms | Attention ms | check/finish ms | total ms | scratch GiB | Torch peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| practical-141 / 30801 | 16.420 | 43.703 | 558.992 | 6.323 | 625.514 | 4.588 | 8.039 |
| practical-158 / 34457 | 18.430 | 49.015 | 700.635 | 7.003 | 775.027 | 5.133 | 8.993 |
| daily-141 / 31222 | 16.655 | 44.287 | 566.775 | 6.416 | 634.123 | 4.651 | 8.150 |
| daily-158 / 34878 | 18.641 | 49.507 | 721.466 | 7.102 | 796.807 | 5.196 | 9.103 |
| high / 75626 | 39.337 | 103.771 | 3526.748 | 15.673 | 3682.169 | 11.265 | 19.727 |

各stageの独立medianの和とtotal medianは同一sampleでないため僅差を持つ。性能モデルは完全invocation sampleのmedian vectorから時間を配分し、同じ処理を二重加算しない。transformはNorm/RoPE/入力packのfusion cost、rangeはpeak/scale/error/admission込み、finishはチェックとview/cast。fusion内部のNorm単独/RoPE単独へ架空に分割しない。prepared比較はpack込み、BF16 output cast単独は別計測であり標準FP32予算へ加算しない。

Qwen LM64/8/D128 causal、vision16/D72、Video VAE32/D64、Image VAE16/D64をL1024で別計測した。各々のfloat2 pairs64/36/24/16、weighted LM/unweighted VAE Normを使い、全出力FP64で合格。current model forward/既存Image VAE FP16入力のportではなく、同shapeのtyped component測定である。

full useful FLOPsは4H Lq Lk D。causal semanticはuseful triangular workと、mask込みで実際に走るpadded full tile workを区別する。D64/72も128へpadするのでissued workは有効Dより多い。112TFLOP/sはdatasheet、96.334TFLOP/sは前回の実測TC ceiling。今回の過去ceiling比を同processの新SOL実測と呼ばない。HBM counters/実利用率は未測定。最低trafficとactual reread/shared/register trafficは別であり、ncu/nsysは導入していない。

## 更新性能モデルと容量

[入力](../../scripts/volta/phase-2c.1-input.json)、[計算コード](../../scripts/volta/phase2c1_model.py)、[結果](benchmarks/phase-2c.1-model.json)。標準FP32/W8A16/full QKVを維持し、旧QKV prepare proxyとoutput conversionを実測に置換する。hidden-state norm2回は保持する。旧Attention gain1.3は復活させず、追加将来gainは1。未実装Attention fallback0/1/10%の時間をprimary budgetから除き、admitted値に条件付ける。GEMM側FP32 proxy、固定投影3%、optimized GEMM1.2倍、overlap、TE/VAE等の未測定仮定は保持する。

| workload | 楽観 初期/最適化 s | 標準 初期/最適化 s | 悲観 初期/最適化 s | 標準peak GiB / resident |
|---|---:|---:|---:|---:|
| practical-141 | 472.745 / 452.285 | 517.777 / 497.521 | 676.815 / 658.400 | 30.976 / 47/50 |
| practical-158 | 557.490 / 534.544 | 605.973 / 583.257 | 779.091 / 758.440 | 31.707 / 46/50 |
| daily-141 | 504.179 / 483.452 | 576.617 / 556.097 | 941.790 / 923.135 | 31.101 / 47/50 |
| daily-158 | 594.645 / 571.444 | 672.730 / 649.761 | 1072.618 / 1051.737 | 31.473 / 45/50 |
| high | 2031.741 / 1981.398 | 2173.489 / 2123.650 | 2963.799 / 2918.490 | 31.421 / 11/50 |

| workload | Comfy条件付き比 初期/最適化 | 600秒差 初期/最適化 | 500秒差 初期/最適化 |
|---|---:|---:|---:|
| practical-141 | 3.031 / 3.154 | -82.223 / -102.479 | +17.777 / -2.479 |
| practical-158 | 3.201 / 3.325 | +5.973 / -16.743 | +105.973 / +83.257 |

Comfy baselineは既存1569.344/1939.469秒。上表は条件付き費用比であり、Ref2VA/合成activationとEros checkpoint/品質の差を残す。動画生成の実測speedup、500〜600秒達成、同品質を主張しない。Sparkは未実装で、目標の必須条件にしていない。

scratchにはfull staged FP32 Q/K/V、half Q/K/V、packed FP32 output、exponent/error/visibilityがlive。callerのfull FP32 QKVもfinishまで保持する。モデルの既存FP32 attention resultと外部outputを二重計上せず、actual carveのlive setでphase peakを置換した。32GiBでisolated high componentは実行でき、model resident blocksは上表の推定まで減る。full allocator/residency統合のhardware proofではない。QK chunk化等の容量改善は行っていない。

## 将来PR制約と次の判断

> The Volta dense-attention backend targets long-sequence video workloads. Sequences of 128 tokens or fewer have not been specifically optimized. Short-sequence correctness is tested; performance may be lower than other implementations.

この文とL128の条件/前回値を将来upstream PR/READMEへ残す。今回は投稿しない。Audio D256、FP16 raw/output adapter、KV writer、full model/cache/graphは明示した残gateであり、一律対応とは称さない。

GEMM再設計に自動着手する判断はしない。現行W8A16を維持し、fused decode/warp scaling比較は別承認のまま。次の承認では、実activation admission率とallocator/caller接続の確認を優先して判断する。Phase2D/3A、全DiT/TE/VAE統合、Sparkも今回は実装しない。
