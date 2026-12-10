# Phase 2C.3 — 実 Activation の高速 Attention

2026-12-10 JST。[依頼](phase-2c.3-task.md)、[scaling設計](attention-scaling.md)、[manifest](benchmarks/phase-2c.3-manifest.json)。

1. **阻害原因:** V head scaleまでQ/K row scaleと同じinvocation flagにORし、一つのscaleで全headを低速化していた。9件中6件はVだけ、残3件もQ/K unionは14/16/16headだった。
2. **採用:** Vのpower-of-two scaleは維持し、fast outputを既存検査で復元する。GPUのQ/K head flagsでfull/semanticを分け、strict/diagnosticの旧P-half診断も保持した。tlsneoのV線形復元、1CatのFP32出力/softmax温度を参照し、同実9件でWMMA・SDPA half/FP32・FA2を比較した。外部sourceの転載は0。
3. **実9件:** 全invocation中央値は旧1,938.494ms→採用608.116ms。全出力finite。V-only6件は56/56head、Block49は42/40/40headがfast。下表は同一input/output address・交互実行の旧/A1/最終版を分ける。元FP32の20,169 query/head rows×全keyを検査し、旧raw/prepared LSEの合格は引き続き各6/9。変更前の不合格を保存する。
4. **Block49/LSE:** raw誤差はKのhalf化が支配的。head最大約1.714/3.304/1.994%、row最大約7.935/8.085/12.880%。LSE最大約0.011804、最大約50ULP。上流per-head式に沿う数学比較と公式kernel合格を区別する。独自barの保留案を示すが、正式な変更/保留は依頼者の承認待ち。
5. **容量・性能予算:** 追加full output/residual/fallbackなし。全policyの実scratch増分256bytes（L30801/H56）。Q再利用とFP32直接出力を保持する。全trajectory候補頻度を使う標準practical141は515.015〜539.045秒、未知bucketを実測mixed最大費用とする場合522.429秒、peak30.391497GiB/50resident。600秒・2倍は条件付き予算であり生成成功の実測ではない。
6. **Phase2D判断:** 現時点では保留を推奨し、未着手。独自barの扱い、公式fixture、統合graph/allocator、実W8A16 trajectoryと最終動画/音声品質のgateを残す。高速化のため全Attentionを常時FP32/3-productへ退避する案は推奨しない。

## 実装と採否

production変更はcompatのbuffer/prepare/leafに限定する。Vは全有効keyのhead共通scaleを維持し、既存FP32 output検査で復元後にoverflowを検査する。BF16丸め・poisonはfinishに残す。Q/Kのrow exponentを変えず、Q-head/KV-head flagsで分類する。any-QK summaryが0なら従来4引数fullを使う。mixedだけ別full leafがflat head flagsを参照し、全unscaled full・mixed full・semanticの三つを固定launchする。any-V summaryが0ならoutput検査のmapping/書戻しも省く。二つのsummaryのORを旧診断triggerとし、診断専用scalarを削除した。汎用semantic/output predicateはGQA mappingを共有する。

初期A1単独では旧P-half診断が抜けたため、診断専用の旧共通scale triggerと、storeしないsemantic診断走査を追加した。normalへこの費用は加えない。全実9件でdiagnostic output/LSEはnormalとbit-exact、strict80と全poisonは旧全head結果と一致する。旧head0/17queryの9件も別に再試験し、各fixtureの旧strict statusを比較する。

A2直接halfは隔離variantで比較し、全9件をfullへ送れることと、Block49のraw精度がほぼ変わらないことを確認する。productionの32閾値を根拠なく65504へ変えていない。新たな一般scale/strict契約を追加する費用に対し、採用Bで既に主要な無駄を除けるためproductionへは入れない。

A3 head共通Q/K scaleは温度へ吸収できるが、現row別K exponentとは別表現で、微小項消失を増やし得る。native実装/性能はNot run。高低分割/限定FP32は数学・ISA・容量まで検討し、実際の品質要求が確定してからK側または例外head/queryへ限定する候補とする。全headへの常時追加MMAは採らない。

## 同一実 QKV の A/B

旧9captureは全hashをPhase2C.2と照合した。post Norm/RoPE FP32を入力し、再Norm/RoPEを適用しない。seed702026、640×1152、141frames、8steps、LCM/simple/CFG1の公開toy boat/Eros fixture。checkpoint SHA256は`267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`。異なるcheckpoint/量子化/入力境界を同条件とは呼ばない。

全invocationはtransform-copy、range/pack、全unscaled full・mixed full・semanticの三つの固定leaf、V復元/overflow検査、cast/finish、LSEを含むGPU event時間。各2round、各warmup1/repeat3、順序反転。attend stageはprepare/finishを除くdevice時間で、inactive leafのlaunchも含む。clock固定なし、ECC Enabled。中央値・分散・sample・clock・scratch・execute allocator増分をJSONに保存する。cold-L2、host wall、full-model時間とは称さない。

| step/block | 旧 total ms | A1 total ms | 採用 total ms | 採用 attend ms | A2 total ms | fast heads |
|---|---:|---:|---:|---:|---:|---:|
| 0/0 | 1938.656 | 605.813 | 597.546 | 549.193 | 597.373 | 56/56 |
| 0/24 | 1939.233 | 604.030 | 608.116 | 557.813 | 609.895 | 56/56 |
| 0/49 | 1937.792 | 1940.725 | 962.164 | 915.708 | 601.754 | 42/56 |
| 3/0 | 1938.187 | 603.253 | 603.151 | 554.636 | 602.406 | 56/56 |
| 3/24 | 1939.145 | 605.505 | 605.310 | 554.864 | 608.239 | 56/56 |
| 3/49 | 1938.065 | 1940.870 | 1015.178 | 968.308 | 601.688 | 40/56 |
| 7/0 | 1938.494 | 601.997 | 600.135 | 551.909 | 604.333 | 56/56 |
| 7/24 | 1938.769 | 607.823 | 611.018 | 560.783 | 605.572 | 56/56 |
| 7/49 | 1938.204 | 1941.240 | 1015.571 | 968.549 | 605.225 | 40/56 |

全出力finite scanは9/9合格。旧独自基準の数値結果:

| step/block | raw head最大% | raw row最大% | raw max abs | prepared head最大% | prepared LSE最大差 | LSE失敗head |
|---|---:|---:|---:|---:|---:|---:|
| 0/0 | 0.07991 | 0.16674 | 0.048333 | 0.05217 | 0.000032120 | 0/56 |
| 0/24 | 0.04714 | 0.12141 | 0.042422 | 0.03746 | 0.000036681 | 0/56 |
| 0/49 | 1.71372 | 7.93458 | 8.972774 | 0.06569 | 0.008573882 | 14/56 |
| 3/0 | 0.08112 | 0.13075 | 0.048211 | 0.06630 | 0.000036759 | 0/56 |
| 3/24 | 0.03715 | 0.20221 | 0.036632 | 0.03174 | 0.000055197 | 0/56 |
| 3/49 | 3.30355 | 8.08528 | 22.323932 | 0.06570 | 0.011803762 | 14/56 |
| 7/0 | 0.09317 | 0.17748 | 0.055879 | 0.08177 | 0.000042367 | 0/56 |
| 7/24 | 0.04805 | 0.13998 | 0.056033 | 0.03360 | 0.000063197 | 0/56 |
| 7/49 | 1.99384 | 12.87974 | 15.831438 | 0.05928 | 0.010851256 | 15/56 |

[A1](benchmarks/phase-2c.3-a1.json)を最初に単独測定した。実装43bb0f0のB-v1結果もraw log/JSONに保存する。途中の5f93b26はhead maskをfullへ直接加えたが、共通scratch/input/output/LSEの4round交互比較でL30801が1.026倍、L75626が1.098倍の退行を検出した。その実測は[退行履歴](benchmarks/phase-2c.3-dispatch-v2.json)に保存する。採用ee35682は全unscaledに旧4引数カーネルを復元し、新旧比1.004/0.999、全出力/LSE bit一致を確認した。実9件でもB-v1との全出力/LSE bit一致を検証する。これらの利得を重複加算しない。

| step/block | tlsneo WMMA ms | SDPA half ms | FA2 ms | SDPA FP32 ms |
|---|---:|---:|---:|---:|
| 0/0 | 873.052 | 1013.291 | 1299.894 | 3026.835 |
| 0/24 | 873.372 | 1014.856 | 1302.445 | 3054.586 |
| 0/49 | 872.484 | 1012.779 | 1302.065 | 3043.412 |
| 3/0 | 872.680 | 1015.498 | 1303.247 | 3052.448 |
| 3/24 | 873.612 | 1014.983 | 1303.224 | 3057.427 |
| 3/49 | 872.404 | 1012.097 | 1303.037 | 3052.405 |
| 7/0 | 872.812 | 1015.920 | 1304.987 | 3052.770 |
| 7/24 | 872.723 | 1015.952 | 1304.777 | 3053.788 |
| 7/49 | 872.781 | 1014.740 | 1304.490 | 3046.782 |

peerは同じ元QKVから作ったhalf Q/Kと、公開tlsneoのV peak/32768規則でpackしたVを使用する。WMMA/FA2/SDPA halfは同じhalf値。SDPA FP32は元QKV。peer時間はleaf＋必要なFP32 cast/V restoreであり、nativeのrange/transform込み全invocationとは区別する。peerの事前allocation・incremental peak・output bytesを分け、順番に保持したpeer outputをworkspace差と誤認しない。functional SDPAのLSEは測定不能。

全peer出力は9/9 finite。WMMAはpreallocated FP32 outputでexecute増分0、FA2は別にpreallocated half outputを持ちFP32 castで883,126,272bytes増、SDPA FP32も883,126,272bytes増、SDPA halfはhalf結果→FP32変換を含め1,325,625,344bytes増。allocator全体のreserve/contextやpackを含むproduction予算とは区別する。peerは固定順warmup1/repeat3、nativeは順序反転2roundであり、peerの小差を厳密な交互A/Bの優位とはしない。

既存fast leafのREGはA1/B-v1/最終版とも255、stack/local/spill0、tileも同じ。共通アドレス測定は既存unscaled性能の維持を示す。実QKVのA1/最終版の小差は別測定時刻の分散を含み、mapping削除だけの利得としない。長L throughputはclock/電力状態・測定分散を含むため、fresh syntheticの数%規模の費用変化もモデルへそのまま反映した。highの標準synthetic費用は旧2164.644秒に対し今回2155.170秒で、小差を実装だけの改善とはしない。

## 数値精度と提案する保留の範囲

precisionは43bb0f0、raw-tier/QKは5f93b26で採った固定実測を保持する。元raw FP32の全9件・全出力/LSE bit同値鎖をartifactへ保存する。別入力の明示BF16/centered-K tierも[専用bit比較](benchmarks/phase-2c.3-tier-bits.json)で43bb0f0と採用版の全出力/LSEを別途比較する。過去の測定binaryを採用版binaryへ書き換えない。全9件のnative全出力finite scanと、従来の層別20,169 rows×全key/全56headを使う。raw参照と実scratch half/exponentのprepared参照を別に作る。通常出力のprepared head relative L2は良好でも、LSE条件を含むprepared合格が6/9である点を維持する。[旧結果](phase-2c.2-report.md)と新raw/preparedを上書きしない。

Block49のKだけをhalf化したFP64結果はhead最大1.708/3.299/2.048%、Qだけは0.0574/0.0378/0.0586%、Vだけは約0.021%。Pだけのnormalized-half probeは最大約0.0184%。K表現の誤差がsoftmaxの集中・score順位近傍で増幅される。power-of-two exponentを変えるだけでは仮数精度は増えない。[精度分解](benchmarks/phase-2c.3-precision.json)

実packed halfを同じSm70 MMAへ渡す限定probeは、dyadic値のpartial/full tile **40/40**でFP64とbit-exact。実Block49の全56head・同じselected rows×全keyでは、最大LSE差をQK accumulatorだけでほぼ再現した。

| step | native LSE最大差 | 実MMA QKからのFP64 LSE最大差 | QK後の残差最大 | 残差最大ULP |
|---|---:|---:|---:|---:|
| 0 | 0.008573882 | 0.008573882 | 0.000241690 | 1.916 |
| 3 | 0.011803762 | 0.011803756 | 0.000442202 | 1.961 |
| 7 | 0.010851256 | 0.010851256 | 0.000481941 | 1.427 |

最大誤差rowの残差はそれぞれ約1.8e-12/6.6e-9/0。約50ULPの問題を単なる最終LSE丸めやlog base誤りとして扱う必要はなく、実QKのFP32 accumulationに由来する差が支配的と実証できた。ただし内部rounding modeを推測で断定しない。QK後残差にはsoftmax/merge/最終丸めに加え、fast leafのlog2温度/base変換も含む。独立FP64参照の範囲はselected rowsであり、全N²ではない。[QK証拠](benchmarks/phase-2c.3-qk.json)

上流Denseはper-headのSage error＋BF16 output floorであり、独自row/LSE barとは別。[数値契約](numeric-contract.md)の二つの数学tierを測定前に固定した。明示BF16/centered K tierは504/504headが合格したが、元FP32 nativeの公式合格とはしない。raw-FP32 tierはINT8 algorithmの数学的外挿であり、Sage APIがFP32を受け付けないこと、P-half/tilewise half PV/online FP32丸めを省くことを明記する。実Sageと公式fixtureはNot run/Volta制約である。

raw-FP32 tierも504/504headがその事前固定式を満たした。Block49のnative BF16出力のhead最大relL2は1.721/3.306/1.997%、独立INT8 algorithm側のhead最大は20.221/29.144/24.045%（各方式の最大headであり同じworst headとは限らない）。各headに対応するbar/誤差を[raw tier](benchmarks/phase-2c.3-raw-tier.json)へ保存する。この比較を旧row/LSEの合格や実Sage kernel結果へ読み替えない。

**判断案:** 独自raw row/絶対LSE barを今回の高速化のため勝手に緩めず、不合格の内容と数学比較を保存したまま、実モデル統合後の下流影響・Phase3動画/音声品質で追加精度の必要箇所を判定する保留案を提案する。承認までは独自bar未達の状態を維持する。誤ったlog base、scale、merge、nonfinite、既知の破綻や本家必須基準の不合格を保留扱いにする提案ではない。

## 全 trajectory と性能モデル

公開fixtureを最後まで実行し、full-row統計は400/400、全finite。計測hook込みComfy wallは1593.157秒で、telaの生成速度や新しいbaselineとしてモデルへ加算しない。旧9captureと同位置のQ/K/V head peakは全て完全一致した（新trajectoryの生tensorを保存してbit同値を主張したものではない）。

| Q/K union head数 | invocation数 |
|---:|---:|
| 0 | 376 |
| 2 | 9 |
| 3 | 7 |
| 14 | 1 |
| 15 | 2 |
| 16 | 5 |

旧Q/K/V共通flagなら391/400回がsemantic候補で、そのうち367回はVだけ。A1ならQ/Kが非zeroの24/400回（6%）が全head semantic候補。採用Bでは163/22,400head（0.7277%）だけがsemantic候補で、残99.2723%headはfast対象になる。全head fastのinvocationは376/400（94%）。ここでの「候補」はEros/Comfy上の同じ判定であり、未統合telaの実dispatch成功率とは区別する。未測定2/3/15headの18invocation（4.5%）をモデルの感度へ残す。

新規の巨大capture保存を避け、全400回について1024-row chunkのfull peak/scale/head集計を採った。実QKVの追加native精度/性能は旧9captureに限定した。未測定のhead数/別block配置は明示的な感度に残し、9件の3/9を400回の頻度へ外挿しない。追加shapeのreal full captureは取得していないため、別Lの予算はsynthetic条件付きのままとする。

fresh synthetic component条件の標準予算（normal、margin1GiB、実入力の成功時間ではない）:

| workload | 秒 | peak GiB | resident/50 |
|---|---:|---:|---:|
| practical-141 | 512.652 | 30.391497 | 50/50 |
| practical-158 | 601.242 | 30.588490 | 47/50 |
| daily-141 | 572.995 | 30.504334 | 50/50 |
| daily-158 | 667.539 | 30.701328 | 47/50 |
| high | 2155.170 | 30.569615 | 16/50 |

practical141標準の実候補頻度overlay。未知18回の費用を区別する:

| 未測定bucketの仮定 | 秒 | 600秒までの余裕 | 条件付きComfy比 |
|---|---:|---:|---:|
| fast cost | 515.015 | 84.985s | 3.047× |
| 実測mixed最大cost | 522.429 | 77.571s | 3.004× |
| 旧scalar semantic proxy | 539.045 | 60.955s | 2.911× |

9件を等重みにする別感度は565.150秒。これは400回の観測頻度ではない。

| margin GiB | synthetic秒 | peak GiB | resident/50 |
|---:|---:|---:|---:|
| 0.5 | 512.652 | 30.391497 | 50/50 |
| 1 | 512.652 | 30.391497 | 50/50 |
| 2 | 512.846 | 29.602159 | 47/50 |

modelは同Lのreal attend/range/finish費用を使い、captureがpostNormであることから既存Norm/RoPE transform費用を保持する。head割合に比例させず、測定した全head混合invocationの費用を参照する。未知bucketのfast/worst measured mixed/旧scalar semanticは推定感度で、測定した上下界とは呼ばない。全9件の数値qualificationを付け、失敗caseのcostを除外しない。未測定Spark、退役1.2/1.3、成功fallbackは加算しない。

## メモリ・安全性

normal scratchは3.714336GiB、旧版比+256bytes。strict/diagnosticは3.765741GiB、旧版比+256bytes。追加full outputなし、Q再利用約0.82248GiBを保持、execute allocator増分0。raw FP32 QKVのlifetime延長や常時residual/fallback reserveなし。margin0.5/1/2GiBとresident blocksはモデルに併記する。[容量](memory-performance.md)

| gate | 結果・scope |
|---|---|
| modern build / CPU | build成功、CPU54/54、failed0/skip0 |
| Volta CTest | 5/5、failed0/skip0 |
| ASan/UBSan/LSan | host/test instrumentation、5/5、leak/error0 |
| mutation | Attention旧19＋追加14、A16旧13、46/46検出 |
| CUDA sanitizer | component/A16 memcheck、dense/component/A16 racecheck/synccheck、error/hazard/warning0 |
| QK診断probe | exact40/40、別memcheck/racecheck/synccheck各40、error/hazard/warning0 |
| sm70 SASS/spill | hot0/cold0、HMMA2304、LDSM/LDGSTS/LDL/STL0 |
| memory profile | component/A16各repeat2、2GiB host cap、VRAM leak0、warm writes上限1MiB内 |
| Python | stdlib63/63、benchmark22/22、failed0/skip0 |
| style/perf/diff | strict違反0、diff check成功 |
| modern strict spills | **Fail（既存4件）**。未変更sm86 kernel、compat新規退行0 |
| full model graph / dual GPU canonical / Windows | **Not run**。component graphで代用しない |

最初の精度harnessはcapture間のtensor参照残りでOOMとなり、寿命を修正して9件を再実行した。trajectory hookの最初の試行はtext refinerまでhookしたためモデル初期化前に失敗し、対象外にする回帰を追加して再実行した。所有者snapshot試験ではQ再利用領域に変換済みQが入ることを踏まえ、観測専用の非再利用scratchで検証した。失敗logとhashを保存し、production成功として数えない。

## 再現性・Git・移行判定

mandarinの開始localは`64d8c687835f17bec2d58fc71f29e19865f9a9eb`、fetch/fast-forward後`16d2c03`。最初のproduction単位は`43bb0f0`。採用productionは`ee35682`、再現script/modelは`31ab829`。artifact収集HEADと終了SHAはmanifestと完了報告を参照する。sweetはCUDA12.9/GCC14、V100-PCIE-32GB、既存lock `/tmp/tela-volta-phase2a.lock`、専用build/process/port8293。計測中のsweet HEADは`16d2c03`で、mandarinから同期したsourceのhashをsafety/manifestへ保存し、採用commitの各fileと照合する。nativeへTorch/ATenは追加していない。

main/upstream merge/rebase、force-push、外部投稿、clock固定、共有service停止、OS/driver/venv/既存モデル変更、新規大容量モデル取得、課金、私的output/workflow/history/chat/認証情報閲覧は0。生tensor、外部source/binary、巨大raw logを公開しない。専用public request以外の履歴は参照しない。

```bash
source ~/.config/tela/env.sh
cmake -S native -B build-volta-scaling -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_WARNINGS_AS_ERRORS=ON \
  -DH3_VOLTA_FMHA_ROOT=$HOME/tela-phase2c-1cat \
  -DH3_VOLTA_CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
cmake --build build-volta-scaling -j6
bash scripts/volta/benchmarks/build_component.sh build-volta-scaling
cp build-volta-scaling/libcomponent.so build-volta-scaling/libcomponent-heads.so
python3 scripts/volta/benchmarks/build_scaling_variants.py
bash scripts/volta/benchmarks/build_scaling_qk.sh
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/capture_scaling.sh
export LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/scaling_attention.py --variant heads=build-volta-scaling/libcomponent.so \
  --oracle heads --policies heads --output build-volta-scaling/results/replay.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/scaling_precision.py --output build-volta-scaling/results/precision-replay.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/scaling_rawtier.py --output build-volta-scaling/results/raw-tier-replay.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/scaling_qk.py --output build-volta-scaling/results/qk-replay.json
```

上記は旧evidenceを上書きしない単体replay例。完全な収集ではA1/base/B-v1/最終版を別libraryへbuildし、`scaling_attention.py --variant headsv1=... --variant heads=... --variant direct=... --bit-reference headsv1 --bit-exact heads --oracle heads direct --policies heads --output .../final.json`を使う。`a1.json`（old/A1比較＋distribution）、`precision.json`、`raw-tier.json`、`qk.json`、`tier-bits.json`（`scaling_precision.py --bits-only`）、`peers.json`（`--peers-only`）、`performance.json`（`numeric_performance.py`）、`legacy.json`（`numeric_attention.py --scope legacy`）、`safety.json`、`provenance.json`、完全trajectory JSONLを揃えた後、`python3 scripts/volta/collect_scaling.py`、`python3 scripts/volta/phase2c3_model.py`、もう一度collectorの順でbounded成果物とhashを再生成する。collectorは欠損、旧strict/diagnostic不一致、bit同値性/finite gate失敗を拒否する。

A1は`16d2c03`の別worktreeへ[saved patch](../../scripts/volta/benchmarks/phase2c3_a1.patch)を適用して再構成する。prepare source SHA256は`732670a13567309f02a0f2c80489111de1e1b3b79c756d753b4d34d057f434a5`、patch適用後の完全一致を検証した。これは旧P診断保持前の隔離実験でありproductionへ戻さない。旧baselineは同baseから別buildし、最終版を旧baselineとして代用しない。QK probeのbuild、ASan、mutation、sanitizer、profileの完全command/source/binary/log hashはmanifestとsafety JSONへ保存する。既存captureの再取得は別領域を使い上書きしない。

| 判定 | 状態 |
|---|---|
| P1 prior art | 実source/同QKV比較完了。公式SageはHW制約、standalone別製品移植は見送る |
| P2 scale | V-only fast、head分離を採用。閾値/温度はproduction変更なし |
| P3 precision | 原因分解・数学比較・明示的保留案を提示。旧raw/LSEは**Fail**のまま |
| P4 performance | isolated全invocationと候補頻度/感度を更新。実tela生成目標は**Not run** |
| P5 safety/memory | component対象を検証。full model/dual GPU/Windowsは**Not run** |
| P6 decision | 独自barの扱いと残gateの判断を依頼。現時点で移行保留を推奨。**Phase2D未着手** |
