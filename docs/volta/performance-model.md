# Phase 1.5 — V100 PCIe 初期性能モデル

## Phase 3B.2 — proxyから実全生成へ（2026-12-11 JST）

[報告](phase-3b.2-report.md) / [実測](benchmarks/phase-3b.2-performance.json)。最終通常CLIの全native process wall450.6637秒、TE2.699182/DiT413.815436/Video+Audio decode31.974964秒、clip（render＋mux）450.103821秒（初回CLI451.50秒も履歴保存）。3B.1参考473.227962秒のstage和/proxyと区別する。単体TE weight upload込み4.415732秒、同一latent stock-overlap Video31.965302秒/Audio.757324秒。上記はwarm OS cacheで冷disk測定ではない。

C APIの最初の連続2本は検査/mux込み451.072/447.952秒、cache TE .00051469秒、全体CUDA total-used peak約27.455GiB、終了NVML leak0。最終harnessはrenderとmuxを分けprofile外側repeat2を保存する。旧Comfy1569.344秒との算術比約3.48は同条件/同品質の認定ではなく、新native視聴・canonical・新Comfy比較を残す。500～600秒の時間目標は満たした。

DiT3A409.707816秒比+約.85%だがcondition/noise/run差を含む。stage peakを加算しない。24GiB全生成、margin/partial/full候補の測定、158f/text512/high、冷load/転送/非隠蔽wait/pin高水位は未完。W4/Sparkの仮想高速化を足さず、初回PRを追加高速化の完了待ちにしない。


## Phase 3B.1 — 外部VAE/output実測への置換（2026-12-11 JST）

[報告](phase-3b.1-report.md)、[再計算](benchmarks/phase-3b.1-performance.json)。tela入力の既存ComfyUI Video28.064156秒＋Audio0.282865秒＋CreateVideo0.000065秒＋mux2.762670秒で旧VAE/output proxy45.951942秒を置換し、旧全生成488.070148秒→参考473.227962秒。load26.639926/TE5.728865秒はproxyのまま。DiT409.707816秒＋外部VAE/output31.109756秒＝440.817572秒は独立stage実測の和で、一続きのfull-native wallではない。

reference先行とtela後続のcache/first-call差を速度比較にしない。両側の観測device-used peak6.845581GiBは100ms samplingで既存他processを含む。host RSS peak4.219154/4.237694GiB、原frame比較35.2301秒・review作成8.8859秒は別計測。完全native TE/VAE時間、24/32GiB fit、同品質speedup、W4/Spark効果は未認定。

## Phase 3A — 実DiTへの置換（2026-12-11 JST）

[3A報告](phase-3a-report.md)、[再計算](benchmarks/phase-3a-model.json)、[collector](../../scripts/volta/benchmarks/trajectory/collect.py)。通常50resident実50×8 DiT wall409.707816秒で旧推定430.515645秒を置換し、旧fixed projection21.122187秒を別加算しない。refinerは実0.041599秒で置換する。

今回未実測の旧load/TE/VAE/output proxy78.320733秒を別項に残すと条件付き全生成488.070148秒（旧508.844496秒）。native実生成・同品質速度・全engine容量の合格ではない。同一checkpoint/input/scheduleのComfy DiT1537.297396秒はsparse hook費用と異なるactivation precisionを含む。算術比3.752×を同品質speedupとはしない。旧1569.344秒の生成baselineとは範囲が違う。

実fast22237/22400、all-fast376/400。未知Comfy bucketのモデルから実trajectory時間へ進めた。graph410.593秒、47resident staged409.318秒との差はclock等の変動を含む。CUPTI overlapをlatency gainへ換算しない。未実装fallback/W4/Sparkや退役1.2/1.3係数は追加しない。以下は履歴。

## Phase 2D — 実caller・転送・容量の更新（2026-12-10 JST）

[報告](phase-2d-report.md)、[入力](../../scripts/volta/phase-2d-input.json)、[計算](../../scripts/volta/phase2d_model.py)、[出力](benchmarks/phase-2d-model.json)。旧522.429秒のpractical141標準を出発点とし、non-Attention caller実測389.633ms×400を採用した。同じ実装の費用感度は**500.759 / 508.844 / 526.428秒**。標準600秒との差−91.156秒、500秒との差+8.844秒、同品質を仮定したComfy1569.344秒との算術比3.084×。全engine・全trajectory・品質の実測値ではない。

旧main4projection/norm/aux-launch/integration reserveをcaller費用へ置換し、二重計上しない。旧GEMM式 `(1-f)*main + f*FP32 + .03*FP32` を分解し、未実装fallback premium5.589508秒を除去、未測定fixed projection21.122187秒だけを保持する。TE/VAE/load/output/refinerと旧Comfy Attention bucket・未測定18回は依然仮定。旧容量/常駐数は`previous_capacity_estimate`に隔離し、新実carve容量を別表で算出した。

[実streaming](memory-performance.md)で47residentのpinned2slot/staging2slotのDMA重複95.66/97.79%を確認。一slot pinnedは31.20%。旧85%隠蔽（15%非隠蔽）を一律適用しない。CUPTI intersectionをlatency係数にせず、同L・同reset block scheduleのresident基準から実event差を使う別感度を追加した。8scheduleならpinned2slot+2.112秒、bounded2slot+2.246秒、pageable1slot+3.736秒。2反復のclock/host/帯域競合も含み、旧約0.2秒の余裕差を保証しない。resident50時DMA0。**他Lの転送費用は旧仮定のまま**で、L30801の実測を外挿しない。

実L30801 caller入力も同checkpoint境界goldenではないため、旧trajectory頻度を新しい真のtela dispatchと扱わない。新再解釈入力が全て最速/最遅Attention costだった場合の別感度は約496–669秒。Block49 downstream品質が最優先の未確定gateであり、数字を合わせる追加fallback/Spark/gainを導入しない。

他shapeのcaller実測（cyclic repeat入力、block0）を加えた旧仮定付き予算はpractical158587.036、daily141553.228、daily158646.328、high2111.222秒。daily158/highは600秒に未達。実tela frequency/TEVAE/fixed projectionを閉じてから改善箇所を再順位付けする。実carve＋weight spanのmargin1GiB/未接続追加0の容量推定では日常4Lはresident50、highは24/2slots。full engine fit保証は無い。

モデルは小shape/長L局所gate・短列status/finite・graph bit-exact・streamed output identity・50block順序・3種類DMA profileを検証し、失敗を独自Attention保留に混ぜない。未知18回の3感度、未接続sampler追加0/1/2GiB×margin0.5/1/2GiBを出力する。Phase3A以降は未実施。以下は旧モデルの履歴。

## Phase 2C.3 — 実 scale/head 選択の費用

[報告](phase-2c.3-report.md)、[再計算入力](../../scripts/volta/phase-2c.3-input.json)、[出力](benchmarks/phase-2c.3-model.json)。旧Phase2C.2の511.890秒はsynthetic full leaf条件付きの履歴である。今回は同一実9captureでA1、head選択、直接half候補を分けて測定し、全出力finiteと数値qualificationを別記する。

modelは既存capacity/residency/Pareto solverとGEMM実測を再使用し、fresh synthetic Attentionの実scratch・timingを渡す。normal/strict/diagnosticのhead flagsと二つのsummaryも実carveへ反映する。実入力で置換するのは同Lのattend/range/finish費用だけで、postNorm captureのcopy時間をNorm/RoPE時間と取り違えずsynthetic transform費用を保持する。

400回の候補統計からhead数の分布を得るが、head率に比例した時間を仮定しない。測定した**全headの混合invocation**をbucketで参照する。同じhead数でも配置/CTA occupancyが異なるため、その転用も推定である。未測定bucketにはfast/worst measured mixed/旧scalar semantic proxyの感度を示し、測定済み上限/下限とは称さない。9件の等重みと400回の観測頻度を別に出す。

costには旧raw/LSE不合格の有限caseも含め、qualification6/9を落とさない。600秒・Comfy比2倍の費用予算と生成品質の合格は別である。実tela trajectory、統合allocator、transfer/overlap、公式fixture、動画/音声品質、Phase2Dは残gate。新しい将来gainや未実装fallback成功を加算しない。

## Phase 2B改 — Memory–Performance Co-optimization

[新入力](../../scripts/volta/phase-2b-rework-input.json)、[計算コード](../../scripts/volta/phase2b_rework_model.py)、[新結果](benchmarks/phase-2b-rework-model.json)、[容量・Pareto](memory-performance.md)。旧2A/2B/2B.5/2C/2C.1入力・結果は保持する。production cold W8A16にはactivation prepare、weight decode、GEMM、FP32 epilogueを含み、旧conversion費用や既達成1.2倍を二重計上しない。

Attentionは完全invocation timing vectorからstageを採用し、staged-Q再利用の実carveを反映する。memoryはstage別最大を取り、one-snapshot FC1→SwiGLU→FC2 lifetime、out projection、norm/state再利用を明示する。削減後にresidentを増やせる式で再選択し、50/50時はRingを退役する。旧512MiB safetyを0.5/1/2GiB marginに置換し、total/freeとexternal/reservedを二重控除しない。

品質・容量条件が同じ候補のParetoと最短合法planを出す。悲観TE/VAE peak＋2GiB margin等で合法planがない組合せは不成立として保存する。fixed projection3%、高精度fallback0/1/10%、TE/VAE・overlapは仮定のままである。fallbackは未実装、実activationはAttention guardに拒否されるため、全予算はadmitted条件付き。Comfy ErosとRef2VA/合成activationの違いを維持し、500～600秒や2倍を達成済みとはしない。

## Phase 2C.1の実測置換（2026-12-10 JST）

[報告](phase-2c.1-report.md)、[新入力](../../scripts/volta/phase-2c.1-input.json)、[結果](benchmarks/phase-2c.1-model.json)。FP32/W8A16/full QKVを保持し、raw Norm/RoPE/range/pack/finishの実測で旧prepare/cast proxyを置換した。hidden norm2回は残す。追加Attention gainは1、optimized GEMM1.2倍と固定投影3%は依然未測定仮定である。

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

旧Attention fallback0/1/10%の時間は未実装のためprimary budgetから除き、admitted synthetic activationに条件付ける。実activationの失敗率/外部高精度fallback必要率とfull model品質は未測定。GEMM側の既存FP32 proxy/overlap/TE/VAE仮定は保持する。Comfy1569.344/1939.469秒との条件付き費用比であり、生成実測や同品質speedupではない。

容量はcaller full FP32 QKV＋staged FP32 QKV＋half＋packed FP32 result＋metadataの実carve/lifetimeを反映した。shared external FP32 outputを重複計上せず、余分なhalf copyの旧仮定を廃止する。isolated highは実行できるがresident blocksは表の推定まで減る。full allocator proof、QK chunk化、Sparkを計測済み改善に含めない。以下の旧モデル・公開予算は履歴として保持する。

L≤128は専用最適化していない。正常動作/精度は検証済みであり、短Lの性能優位を採用gateにしない。L128の旧tlsneo0.087ms/native0.114msと今回のpaired値は[2C.1性能表](phase-2c.1-report.md)に条件を分けて記録する。

## Phase 2Cの実測更新（2026-12-10 JST）

[2C報告](phase-2c-report.md)、[入力](../../scripts/volta/phase-2c-input.json)、[再計算結果](benchmarks/phase-2c-model.json)。native full D128 QKV-strided pack＋FP32/LSEの実測を反映。全semantic/prepare、full model、品質は未合格。旧Attention1.3倍を廃止し、将来の追加Attention gainは1。最適化列のGEMM1.2倍は依然仮説。FP32 Attention fallback0/1/10%は旧FP32 leafからの条件付きproxyで、fallback allocator fitは未証明。CUDA使用可能31.732GiBと外部常駐658MiBを反映。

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

短L128の現native経路は先行WMMAより遅く、全shape採用は承認gateで保留。Sparkの未実装効果を目標の必須条件に含めない。以下のモデルは履歴として保持する。


作成日: **2026-12-09 JST**。解析対象: **`58278c2`**（完全SHAは[入力JSON](../../scripts/volta/example-input.json)）。推論ソースはPhase 1の基準 `32bdd249` と同じ。依頼範囲は[作業依頼書](phase-1.5-task.md)を参照。

**現在の判断**は末尾のPhase 2B更新と[Phase 2B報告](phase-2b-report.md)を参照。[Phase 2A更新](#phase-2a実測による更新2026-12-10-jst)と以下のPhase 1.5入力・結果は履歴として保持する。

## 判断

**Phase 2Aの測定まで進めることを推奨する。Phase 2B以降の全面実装へ進む判断は保留する。** 日常条件の初期互換案は約442〜1888秒、標準仮定で約799秒。最適化案の標準仮定も約658秒で、500〜600秒の達成はまだ保証できない。楽観仮定なら目標に入る余地がある。

**同一条件・品質のComfyUI baselineは欠測で、実測に基づく高速化率はない。** 以下の比率は日常条件の1200秒、高負荷条件の3600秒という仮の比較予算を割ったもの。1200秒は「600秒で2倍」の判定例、3600秒は1時間の判定例であり、ComfyUIの測定値や予測値ではない。たとえば日常条件の初期案・標準仮定で2倍になるには、同等品質のComfyUI全体時間が約1597秒以上必要となる。

主要ボトルネックはDense Attention。高負荷条件では主要GEMMとAttentionだけの理論下限が約794秒であり、同じDense演算量のまま600秒には届かない。これは日常条件の600秒目標と区別する。まず同等条件のbaseline、Volta Attention、production GEMM、非DiT処理を測り、継続判断を更新する。

ここでの数値は**未実装backendの工学的推定**である。telaのsm70ビルド、GPU数値oracle、動画生成、モデル品質、速度向上を実測したものではない。3シナリオは信頼区間ではない。

## 根拠と欠測

| 区分 | 確認内容・利用方法 |
|---|---|
| 実測・環境確認 | sweet: V100-PCIE-32GB、32768 MiB、PCIe Gen3 x16、250 W limit、ECC Enabled、driver 580.196.07。CUDA12.9/nvcc12.9.86、GCC14.3.0。ComfyUI SHA `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`。帯域・演算速度は未測定 |
| ソースから計算 | H3 50 blocks、hidden5376、56 heads×128、FFN14336、refiner2 blocks、geometry・layout・forward回数。容量の計算を実測VRAMとは呼ばない |
| 仕様上の上限 | PCIe版はFP16 Tensor Core **112 TFLOP/s**、FP32 **14 TFLOP/s**、HBM2 **900 GB/s**。SXM2の125/15.7 TFLOP/sを使わない。[NVIDIA data sheet](https://images.nvidia.com/content/technologies/deep-learning/pdf/NVIDIA-Tesla-V100-JPN.pdf) |
| 仕様上の上限 | PCIe3 x16片方向は `8 GT/s ×128/130 ×16 lanes ÷8 =15.753846 GB/s`、TLP等のoverhead前。双方向合計約32 GB/sや既存plannerの24 GB/sをH2D実効値にしない。[PCI-SIG資料](https://pcisig.com/sites/default/files/files/PCI-SIG-Seamless_Transition_to_PCIe_5.0_in_System_Implementations_FINAL.pdf)、[V100 PCIe仕様](https://images.nvidia.com/content/tesla/pdf/Tesla-V100-PCIe-Product-Brief.pdf) |
| 既存ログ | サービスjournalの直近5000行から処理時間行だけを抽出した。全体時間の記録70件はあるが、解像度・frame・モデル・step・cache等との対応とstage別時間がなく、採用可能なbaselineは0件。prompt・生成物・認証情報は収集していない |
| 推定 | 実効効率、cast、workspace、Text Encoder/VAE時間、host peak、fused改善幅。全入力に`kind/source`を保持。NVIDIA仕様から実効値を測定済みとみなさない |
| 第三者報告 | 他GPUでの2.8倍や旧Volta Attention実装の存在は設計候補。sweetの速度として外挿しない |

### モデル互換性

既存ローカルモデルは読み取り専用でヘッダーと量子化metadataだけを確認した。大容量モデルは取得していない。

| checkpoint | ファイル長 / ヘッダーSHA256 | 構造の確認 |
|---|---|---|
| `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20,970,379,616 bytes / `c1a65ff59085cbed8a6ea7c935ae7e58b1d2f870239df54c58a68fb7989e1cd8` | 50 blocks、主要4行列は下表の寸法、refiner主要重みBF16 |
| `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | 20,197,375,632 bytes / `19e6cc1ab8f0bf0cc397d271aa58d75dd611c5ed320da3295824d4a4025f7bf3` | 同じ50 blocks・主要寸法、refiner主要重みINT8、出力headはvideo `[96,5376]` / audio `[32,5376]` |

両者のQKV量子化metadataは `int8_tensorwise / convrot=true / convrot_groupsize=256`。`pruned`という名前からblock数や主要GEMM FLOPsを減らさない。上記digestは**ヘッダーだけのhash**で、ファイル全体のhashやHub payload同一性を保証しない。

Erosの公開repo revisionは **`e2411fbe43e7a4629e271aba9aad68fe3a5c0137`**。作者はv1.0でLCM/simple・8〜12 step、またEuler等の候補を挙げ、版によってVSA/SLA設定や二段構成も案内している。[固定revisionのmodel card](https://huggingface.co/TenStrip/10Eros-Max/blob/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/README.md)。**単に「Eros v1.0、8-step」だけでは同じworkflowにならない。** telaにはEuler/LCM/res_multistep等のsamplerはあるが、exact sigma配列、reference、hybrid投影、LoRA、疎化、二段生成、品質までの一致は未確認。既存Eros variantは構造上の候補であり、実行互換・品質互換の確認済みとはしない。

したがって今回の計算は**標準H3 INT8 ConvRot・Dense exact・8 forwardの別の分析条件**を使う。これは8-stepでの標準H3の品質を保証する条件でもない。Eros同等品質の速度比に読み替えない。元のINT8 code-dotを保つ案と、原基底のweight-only復元案も区別する。公開標準モデルの確認revisionは `Comfy-Org/MiniMax-H3@4b53a35191437de05370da548e59aeabe2a5a09a`。

## ワークロード

### 分析用shapeと実行fixture

以下は**計算用shapeであり、実行済み・承認済みcanonical fixtureではない**。prompt、seed、refファイルを新たに作っていない。最小動作確認は固定tensor/latentの別gateで行い、この速度目標に流用しない。

| 項目 | 日常条件 `daily` | 高負荷条件 `high` |
|---|---:|---:|
| sizeの根拠 | `fit_mp(9,16,0.7,32)` | `fit_mp(9,16,1.0,32)` |
| W×H | 640×1152 | 768×1376 |
| decimal MP / MiP | 0.737280 / 0.703125 | 1.056768 / 1.0078125 |
| W/H、9:16との差 | 0.555556、約−1.23% | 0.558140、約−0.78% |
| 実frame / fps / 秒数 | 141 /24 /5.875 | 243 /24 /10.125 |
| video latent `[T,H,W,C]` | `[42,72,40,24]` | `[72,86,48,24]` |
| patch / video rows | 2×2 /30,240 | 2×2 /74,304 |
| audio ticks×streams / rows | 235×2 /470 | 405×2 /810 |
| DiT text rows（仮定） / ref rows | 512 /0 | 512 /0 |
| query/key L | 31,222 /31,222 | 75,626 /75,626 |
| CFG / sampler / actual forwards | 1 /Euler /8 | 1 /Euler /8 |
| refiner conditioning passes | text512、1回 | text512、1回 |
| 主要4行列GEMM / QK+PV | 9.625160 /11.179939 PFLOP | 23.314085 /65.593415 PFLOP |
| 112 TFLOP/sでの主要演算下限 | 185.760秒 | 793.817秒 |

H3の`mp`は`1024²`画素単位、出力は32の倍数へ丸める。[geometry.cpp:23](../../native/src/models/h3/geometry.cpp#L23)。厳密な9:16と32の倍数を同時に満たす近い候補576×1024は0.589824 decimal MPであり、上表とは別条件。frameは動画で`17n+5`、latent Tは`5n+2`。[geometry.cpp:79](../../native/src/models/h3/geometry.cpp#L79)。`--seconds 6`の要求144 frameは158 frame（6.583秒）へ切り上がる。141 frameは丸め後の要求144と同じではない。

音声を出力しなくても現行動画layoutにはaudio rowsが残る。[geometry.cpp:277](../../native/src/models/h3/geometry.cpp#L277)、[pack.cpp:482](../../native/src/models/h3/pack.cpp#L482)。1枚の同解像度image refなら720 /1032 rowsが追加される。text512はタグ選別後のDiT rowsの仮定であり、tokenizerの未選別token数や実際のQwen prefill長の測定値ではない。guide/refがある比較はstep別layout・encodeコストを追加して再計算する。

解析用Euler scheduleは、`t_i=1−i/8`、video `σ=12t/(1+11t)`、最後に0、audioはshift3への変換と定義する。[pipeline.cpp:165](../../native/src/models/h3/pipeline.cpp#L165)、[sampler.h:80](../../native/src/models/common/sampler.h#L80)。video knotsは次の9点（表示丸め）:

```text
1, 0.988235294, 0.972972973, 0.952380952, 0.923076923,
0.878048780, 0.8, 0.631578947, 0
```

LoRAなし、DiT/textはINT8、生成stereo audio、Dense exact、Spark/ref/step/prompt cache off、Text Encoder→DiT→VAEを順次offloadする想定。QwenやVAEの互換実装コストは未確定。warmは**OS pagecache warmの新規load/configureを含む1要求**で、モデル常駐・prompt cachedなserver速度とは異なる。

将来の実行fixtureは[canonical registry](../calibration/canonical_scenes.md)から完全に一致する既存sceneを使う。現在のregistryには上表の純T2V・約6秒/10秒・8-stepの完全一致条件がない。Scene3等を勝手にサイズ変更・ref削除せず、同条件測定の前に公開固定入力の追加承認とモデル/LoRA revision、prompt byte hash、seed、sigma配列、sampler、精度、audio/ref、cache/offloadを固定する。Phase 1.5はこの欠測を残して完了する。

## 計算式と計上範囲

### GEMMと変換

Wは`[N,K]`、Xは`[M,K]`。FMAを2演算とする。50 blocksのQKV/out/fc1/fc2はそれぞれ `[21504,5376]`、`[5376,7168]`、`[28672,5376]`、`[5376,14336]`。[dit.cpp:41](../../native/src/models/h3/dit.cpp#L41)。合計385,351,680要素/block、19,267,584,000要素、I8で17.94433594 GiB。各forward・行列のFLOPsは`2MNK`。別projectionは主要GEMM時間の3%という明示的な仮置きで加算する。

初期案はI8 codeをhalfへ正確にcast、FP16 TCでdot・FP32 accumulate、FP32 scale/bias等の後BF16を出力する。**quantized-domain演算を保ち、inverse ConvRotを行わない。** ただしINT32 dotとの丸め差、BF16固定投影のrange-aware bridge、融合経路全体の品質は今後のoracleが必要。

`c=ceil(M/chunk_rows)` とすると、初期案の最低trafficは次の通り（bytes）:

| 段階 | traffic / 時間 |
|---|---|
| code→half | `3NK+3MK` / cast帯域 |
| FP16 GEMM→F32 | `2NK*c+2MK+4MN`、`max(2MNK/P_eff,traffic/BW_eff)` |
| F32 epilogue→BF16 | `6MN` / cast帯域 |
| tile cast + fused epilogue案 | GEMM traffic下限 `NK*c+MK+2MN`、global half/F32 bufferを除去 |

初期案では**1行列のhalf Wを全M chunkで保持し、Wのcastは1 forwardに1回**。MLPのFC1+FC2のhalf Wもchunk間に保持する。この寿命をscratchへ計上する。毎chunkでcastし直す実装なら`3NK`もc倍に変更する必要がある。表はcompulsory trafficであり、cuBLASのtile reread等は実効効率の仮定に含める。

norm、RoPE、SwiGLU、quant/ConvRot、residual、BF16 bridge等はまとめて400,000 bytes/active row/block、2,750,000 FP32 ops/active row/blockという**未校正の別予算**で`max(traffic/BW,ops/P_fp32)`。unhidden kernel launch/sampler/syncの予算も加える。実測前に個別kernelの精密な時間と称さない。

`weight_only`はinverse ConvRot等の追加8 bytes/weight・32 FP32 ops/weightと、BF16 activation→halfを仮定した**異なる数値意味のコストproxy**。norm等の共通予算は保守的に共有する。完全な原基底再構成アルゴリズムのモデルではなく、同品質速度比は出さない。DP4AはI8 dot→INT32 output→別epilogue、FP32は展開後GEMMの比較案。**この2案でもAttentionとrefinerはFP16 TCの想定のまま**で、全モデルFP32推論の値ではない。DP4Aの3/6/12 TOP/sは理論ピークではなく未測定の実効仮定である。

### Attentionとforward

H3 Denseは56 heads×d128、非causal MHA、全keysを読む。[dense.cpp:27](../../native/src/plan/dense.cpp#L27)。`F_attn=4*heads*d*Q*K`（QK+PV）、score全保存は行わない。query tile Bに対しK/Vをtileごとに読む粗いtraffic `4*heads*d*(Q+K*ceil(Q/B))` を使用する。線形1回readだけとはしない。時間は`max(F_attn/P_attn_eff,traffic/BW_eff)`。Attention効率にはsoftmax・online normalization・layout等の損失を含め、同じoverheadを別途二重加算しない。

各forwardを明示リストで合算する。CFGならpositive/negativeを別entry・別text長で表す。sampler historyの係数計算を追加forwardと混同しない。[dit_sampler.cpp:1041](../../native/src/models/h3/dit_sampler.cpp#L1041)。refiner2 blocksとtext条件投影は**conditioning passごとに1回**であり、denoising stepごとではない。[dit_sampler.cpp:1166](../../native/src/models/h3/dit_sampler.cpp#L1166)。入力`refiner_text_rows`はconditioningごとの長さを列挙する。

`active_rows`を指定するとGEMMとquery行だけを減らし、Kは全layoutのまま。[make.cpp:228](../../native/src/plan/make.cpp#L228)。これはtail K/Vがcachedな場合に限るため、同branch・shapeのfull-row prefill entryが先に必要で、入力検証で拒否/確認する。defaultはQ=K、cache off。Qwen LMのcausal/GQAやVAEの独立shapeはこのH3 L²式で代用せず、非DiT予算から段階的に別の実測へ置き換える。

### 転送、cold/warm、非DiT

主重み常駐率R、実forward回数Nについて `B_pcie=(1−R)*17.9443 GiB*N`。**この転送値は主要4行列codeだけの近似**で、block header/row scale約0.1025 GiBのtail転送等は含まない。R=1ならdenoising H2Dとringは0。load時はnonblockとresident部分を別にuploadする。refiner/LoRA等をstreamする追加コストは今後測定して分離する。[Ring生成](../../native/src/models/h3/dit.cpp#L451)、[paired lease](../../native/src/models/h3/dit.cpp#L1011)。

GPU/launchの計算時間C、H2D時間D、overlap仮定oに対して `uncovered=D−o*min(C,D)`、DiT=`C+uncovered`。完全overlap下限は`max(C,D)`、非overlap上限は`C+D`。2-slot ringのprefill/drain、FC1/FC2 paired leaseの制約があるため、下限の達成を保証しない。defaultではwarm nonresident部分をRAMに置き、denoising中NVMe streamingを算入しない。

load固定費とresident DiT upload、TE、入力encode、Video/Audio VAE、出力は別stage。warm pagecacheとcold SSDを区別し、coldは60 GiBのcheckpoint読込みを1〜3 GB/sで**非overlap加算**する保守的境界（約21.5〜64.4秒追加）。cold再量子化・cache破損等は別の未測定項目。TE時間はconditioning text行数、Video VAE/出力はpixel×frame、Audio VAEはframe数でreference条件から粗くscaleする。これらを実機から得たスケーリング則としない。

## 仮定の3シナリオ

全て`estimate`。ピークに対する効率の範囲を置いた初期仮説であり、外部GPUの測定値をV100へ移した値ではない。

| 入力 | 楽観 | 標準 | 悲観 | 根拠・意味 |
|---|---:|---:|---:|---|
| GEMM効率 /112 TF | .65 | .45 | .25 | production非正方GEMM、chunk、layoutと新backendの成熟度の幅 |
| Attention効率 /112 TF | .45 | .25 | .10 | softmax・online tiling・occupancyを含む実効仮定 |
| HBM効率 /900 GB/s | .85 | .70 | .45 | 実効帯域未測定。アクセス効率・ECC・reread等の損失を想定 |
| cast効率 /実効HBM | .85 | .65 | .40 | cast/scale/epilogueの追加損失を仮定 |
| FP32効率 /14 TF | .70 | .50 | .30 | bridge/elementwiseの実効仮定 |
| query tile / M chunk rows | 128 /2048 | 128 /2048 | 64 /2048 | 互換kernelの候補予算、実装済みtileではない |
| 主重み常駐率R | 1 | .95 | .75 | 32 GiBのworkspace/他resourceとの配分例 |
| H2D GB/s / overlap | 13.5 /.90 | 11.5 /.60 | 8 /.20 | PCIe3片方向仕様未満の仮定。実測待ち |
| NVMe GB/s | 3 | 2 | 1 | cold load用の未測定仮定 |
| load固定費 秒 | 10 | 25 | 60 | CPU mapping/configure等の粗い予算。resident uploadを別加算 |
| TE 秒 /text512 | 15 | 45 | 120 | Qwen INT8互換・offload未測定、最も不確かな予算の一つ |
| 入力encode 秒 /scale1 | 2 | 5 | 15 | defaultはref0なので0秒。参照の種類・寸法別に要更新 |
| Video VAE /Audio VAE /出力 秒 | 35 /3 /2 | 90 /8 /5 | 240 /25 /15 | daily条件の未測定予算。tiled decodeの実装・品質に依存 |
| unhidden launch µs /calls/block | 4 /25 | 8 /40 | 15 /60 | 完全に隠れるCPU launch時間を追加しないための残余予算 |

初期互換と最適化案は別軸。最適化案はtile cast/fused epilogueに加え、同じscenario内のGEMM効率×1.2、Attention効率×1.3（上限1）という**追加の未検証仮説**を置く。時間差を融合単独の効果と呼ばない。この改善幅もPhase 2B〜2D実測で置き換える。

## 初回計算結果

秒数は小数第1位表示。`その他`はnorm等とunhidden launchの予算、DiTはGEMM〜非overlap転送の合計であり、全体合計にもう一度加えない。各stageの丸め前の値を[計算スクリプト](../../scripts/volta/performance_model.py)が出力する。

<!-- stage-results:start -->
### 日常条件・初期互換案

| stage / 指標 | 楽観 | 標準 | 悲観 |
|---|---:|---:|---:|
| load/configure | 11.6 | 26.8 | 62.1 |
| Text Encoder | 15.0 | 45.0 | 120.0 |
| 参照入力encode | 0.0 | 0.0 | 0.0 |
| refiner | 0.0 | 0.0 | 0.0 |
| GEMM（別projection予算込み） | 136.2 | 196.7 | 354.1 |
| Attention | 221.8 | 399.3 | 998.2 |
| cast/epilogue | 9.6 | 15.2 | 38.5 |
| その他 | 7.7 | 12.3 | 31.2 |
| 非overlap転送 | 0.0 | 0.3 | 3.9 |
| Video VAE | 35.0 | 90.0 | 240.0 |
| Audio VAE | 3.0 | 8.0 | 25.0 |
| 出力 | 2.0 | 5.0 | 15.0 |
| DiT小計（再加算しない） | 375.3 | 623.8 | 1425.8 |
| warm全体 | 441.9 | 798.6 | 1888.0 |
| cold全体 | 463.4 | 830.8 | 1952.4 |
| 仮予算に対する条件付き比率 | 2.72× | 1.50× | 0.64× |
| 全phase peak VRAM（GiB） | 24.50 | 26.00 | 30.00 |

### 高負荷条件・初期互換案

| stage / 指標 | 楽観 | 標準 | 悲観 |
|---|---:|---:|---:|
| load/configure | 11.6 | 26.8 | 62.1 |
| Text Encoder | 15.0 | 45.0 | 120.0 |
| 参照入力encode | 0.0 | 0.0 | 0.0 |
| refiner | 0.0 | 0.0 | 0.0 |
| GEMM（別projection予算込み） | 329.9 | 476.5 | 857.6 |
| Attention | 1301.5 | 2342.6 | 5856.6 |
| cast/epilogue | 22.2 | 35.3 | 89.2 |
| その他 | 18.6 | 29.7 | 75.1 |
| 非overlap転送 | 0.0 | 0.3 | 3.9 |
| Video VAE | 86.5 | 222.3 | 592.9 |
| Audio VAE | 5.2 | 13.8 | 43.1 |
| 出力 | 4.9 | 12.4 | 37.1 |
| DiT小計（再加算しない） | 1672.2 | 2884.3 | 6882.3 |
| warm全体 | 1795.4 | 3204.6 | 7737.4 |
| cold全体 | 1816.8 | 3236.8 | 7801.8 |
| 仮予算に対する条件付き比率 | 2.01× | 1.12× | 0.47× |
| 全phase peak VRAM（GiB） | 27.86 | 28.04 | 30.00 |

<!-- stage-results:end -->

### 経路別の比較

全てwarm全体秒数。weight-onlyは品質・数値意味の異なるproxy。DP4A/FP32はGEMMだけの代替。これらに同等品質の実測速度比はない。

<!-- backend-results:start -->
| 条件 / 経路 | 楽観 秒 | 標準 秒 | 悲観 秒 |
|---|---:|---:|---:|
| daily / initial | 441.9 | 798.6 | 1888.0 |
| daily / optimized | 358.4 | 658.5 | 1560.1 |
| daily / weight_only | 444.9 | 803.3 | 1899.2 |
| daily / dp4a | 1129.3 | 2250.2 | 4828.2 |
| daily / fp32 | 1319.1 | 2020.9 | 3901.2 |
| high / initial | 1795.4 | 3204.6 | 7737.4 |
| high / optimized | 1417.8 | 2549.3 | 6153.8 |
| high / weight_only | 1799.3 | 3210.7 | 7752.2 |
| high / dp4a | 3461.4 | 6722.1 | 14863.3 |
| high / fp32 | 3919.3 | 6164.1 | 12611.2 |
<!-- backend-results:end -->

理論下限は全体時間予測ではない。上表のhighはdailyの約2.47倍のpixel×frame量だが、Attention FLOPsは約5.87倍となるため、全体も単純比例しない。

## VRAM・host RAM

主要codes17.9443 GiBにrow scales0.01135、block headers0.09115、BF16 refiner/条件投影1.48682を加えたソース上の小計は19.53365 GiB。[容量計算](quantization-and-gemm.md#vram使用量とストリーミングへの影響)。その他を含めDiT weight予算を20 GiBと仮置きする。初期案は全half展開35.89 GiBを常駐させない。

activation予算はfull-row持続bufferとQKV/Attention、RoPE、5本のlatent/historyを含む `L*(4H+8A+384)+video_rows*1920` bytes（H5376、A7168）。GEMM scratchはMchunk2048、half FC1+FC2の441 MiB、入力56 MiB、F32出力224 MiBを保持する保守的最大。Attention scratchとGEMM scratchはphase maximumでaliasする。新Volta実装のallocator計測値ではない。

<!-- memory-results:start -->
| initialの内訳（GiB） | daily楽観 | daily標準 | daily悲観 | high楽観 | high標準 | high悲観 |
|---|---:|---:|---:|---:|---:|---:|
| 常駐主重み | 17.94 | 17.05 | 13.46 | 17.94 | 17.05 | 13.46 |
| その他重み | 2.06 | 2.06 | 2.06 | 2.06 | 2.06 | 2.06 |
| activation/history | 2.36 | 2.36 | 2.36 | 5.71 | 5.71 | 5.71 |
| scratch最大 | 0.70 | 1.00 | 2.00 | 0.70 | 1.00 | 2.00 |
| compact ring | 0.00 | 0.29 | 0.29 | 0.00 | 0.29 | 0.29 |
| reserve | 1.44 | 1.94 | 2.94 | 1.44 | 1.94 | 2.94 |
| DiT peak | 24.50 | 24.69 | 23.10 | 27.86 | 28.04 | 26.45 |
| 全phase peak | 24.50 | 26.00 | 30.00 | 27.86 | 28.04 | 30.00 |
<!-- memory-results:end -->

reserveは450 MiB contextと512 MiB safetyという[既存sourceのheuristic](../../native/src/models/common/vram.h#L10)に、他resource .5/1/2 GiBを追加したもの。standardでは全重み20 GiBのうち主重み17.047 GiBとその他2.056 GiBを常駐させ、別途0.287 GiBのcompact ringを確保する。Rが低い場合はVRAMが減る一方、転送が増える。

Text Encoder/DiT/VAEは順次実行・解放する想定なので、phase peakを**足さず最大**にする。TE peakは20/26/30 GiB、VAE peakは8/12/20 GiB（いずれもcontext等込みのphase全体予算）、host working peakは75/90/115 GiBの仮定。123 GiB host RAM内に収めるが、pinned上限、page fault、NVMe速度、他サービスとの競合は未測定。TE/VAEを同時に常駐させる場合はこの前提を変更する。32 GiBを超えるinput planは静かに常駐率を変更せず拒否する。

full score matrixはdailyだけでも `56*31222²*4` bytes、約203 GiBで収まらない。必ずonline/block Attentionが必要である。省メモリAttentionでもK/V再読込みtrafficとlayout scratchは残る。

## 感度と判断が変わる条件

standard・初期案を基準に1変数ずつ変更したwarm全体時間。forward数変更は品質条件も変え得るため、step削減を許可・推奨する意味ではない。`non_dit_multiplier`はDiT外の全stageをまとめて変更する。

<!-- sensitivity-results:start -->
| 変更入力（3点） | daily 秒 | high 秒 |
|---|---:|---:|
| gemm_eff 0.25/0.5/0.75 | 956.0 / 778.9 / 719.9 | 3585.8 / 3156.9 / 3014.0 |
| attention_eff 0.1/0.25/0.5 | 1397.5 / 798.6 / 599.0 | 6718.5 / 3204.6 / 2033.3 |
| cast_eff 0.3/0.6/1.0 | 830.6 / 800.9 / 789.0 | 3280.2 / 3210.0 / 3181.9 |
| resident_fraction 0.5/0.75/1.0 | 800.3 / 799.4 / 798.4 | 3206.2 / 3205.3 / 3204.4 |
| pcie_gbs 8/11/14 | 799.5 / 798.7 / 798.3 | 3205.5 / 3204.7 / 3204.2 |
| forward_multiplier 0.5/1/2 | 486.7 / 798.6 / 1422.4 | 1762.4 / 3204.6 / 6088.9 |
| non_dit_multiplier 0.5/1/2 | 711.2 / 798.6 / 973.4 | 3044.4 / 3204.6 / 3524.8 |
<!-- sensitivity-results:end -->

daily standardではAttention約399秒、GEMM約197秒、非DiT約175秒。DiTを2倍にしてもAmdahlの法則では全体は約1.64倍にしかならず、DiTを無限に速くしても非DiT予算による上限は約4.57倍。これは**モデル内の初期案に対する改善**で、ComfyUIとの実測比較ではない。

同じ他のstandard仮定ならAttention効率を約50%まで上げるとdailyは約599秒になる。対してPCIe/常駐率だけの変更は約数秒以内で、初期の優先順位は低い。ただし実効GPU性能が高くなった場合・LoRA/他resourceが増えた場合は転送律速へ変わり得る。片方向24 GB/sで計画しない。

優先順位は **(1)同条件ComfyUI baselineと非DiT内訳、(2)Volta memory-efficient Attention、(3)4種production GEMM、(4)cast/epilogue・workspace、(5)PCIe/常駐率の統合検証**。Attention feasibility/効率の独立probeをPhase 2Aに前倒しし、Phase 2Bの大規模GEMM接続とPhase 2CのAttention実装の順序はその結果で決める。P2-03を完成させてから初めてAttention性能を調べる進め方は避ける。

仮に同条件baselineが1200秒で確定するなら、daily初期案は楽観2.72倍、標準1.50倍、悲観0.64倍。最適化案は3.35/1.82/0.77倍。現時点で「2倍以上を達成できる」とは判断しない。baselineが短ければこの判断はさらに厳しくなる。Phase 2A後、全体1.2倍未満なら方針・継続妥当性を再評価、1.5〜2倍ならボトルネックと改善余地を審査、2倍以上かつ品質・絶対時間目標が成立する見込みなら実装継続を推奨する。最終判断は依頼者が行う。

## Phase 2A測定仕様

**この節は計画で、今回はベンチマークを実行していない。** service停止・clock固定・driver変更・新規model取得を前提にしない。idle枠を確保できなければ欠測とする。既存ComfyUI/llama.cpp/venv/Toolkitを変更せず、独立build/output directoryを使う。

| 優先 | 測定 | 必須shape・条件・合格証拠 |
|---|---|---|
| 1 | ComfyUI end-to-end baseline | 承認fixtureとexact Eros/標準model/LoRAのrevision・全体hash、sampler・sigma配列、CFG、dimensions/frames、quant/attention、audio/ref、cache/offload、clock/power/ECCをmanifest化。load、TE、ref入力encode、refiner、DiT、Video/Audio VAE、出力をnode/関数境界で計測。cold OS cacheとwarm、server常駐を別集計。全体totalとstage和を照合 |
| 2 | Volta Attention | PyTorch旧CUTLASS FMHA等の固定revision、FP16入力/FP32 accumulate、heads56/d128、full noncausal Q=K31222/75626、ref付き31942/76658。長さtail、Q<Kとprefill、必要なmask/segmentを含め、N² allocationなしを確認。GPU FP32/小FP64 oracleとの誤差とpeak workspaceを保存。Qwen causal/GQA/visionは別shapeで測る |
| 3 | FP16 TC GEMM | QKV N21504 K5376、out N5376 K7168、fc1 N28672 K5376、fc2 N5376 K14336。M=1,128,2048,31222,75626とtail、row/col stride明示。C/D=FP32、beta0、workspace、algorithm、cuBLASLt versionとsm70 SASSを記録。正方行列だけで代用しない |
| 4 | castとepilogue | 4種のW[N,K]、上記MのX、I8→half、BF16→FP32/halfのrange-aware変換、F32→BF16、scale/bias/SwiGLU/ConvRotを単独と一連で測る。±127 code、zero/tail/wide-range、±200k等をoracle検証。chunk間のW再cast有無も記録 |
| 5 | HBM/PCIe/NVMe | read/write/copyを区別しtraffic定義明示。HBMはL2を超える256 MiB/1 GiB等の固定bufferでウォームアップ後測定。PCIe H2D/D2H、pinned/pageable、64/256 MiB/1 GiB、必要なら同時転送。host pinが不可ならその条件を失敗として残す。NVMeは許可された固定ベンチ用file、生成物やsystem全体drop_cachesを使わない |
| 6 | 統合ring・memory | compact resident率50/75/95/100%、FC1+FC2同時lease、cold/warm reload、allocator、pin failureを確認。2-slotのprefill/steady/drainとGPU演算・H2D eventを別trace。full overlap境界と実効非overlapを照合。VMM/SMEM capabilityは[P2-01](implementation-plan.md)のgateとして確認 |

独立microbenchはwarmup10回、測定30回を原則とし、長いproduction shapeはwarmup3回・測定5回以上を別manifestで明記する。CUDA eventは同一stream内の演算、wall monotonic timeは明示syncを含むend-to-endとする。中央値、min/max、p10/p90、反復回数、誤差、workspace、peak VRAM/RSS/pinned、clock/power/ECC、GPU共有負荷を保存する。I/OのtimingとCUDA計測を混ぜない。profiler有無は別runとする。

精度oracleに合格する前の速度を採用しない。microbenchの速さをmodelの品質・end-to-end速度と置き換えない。kernel導入時は既存のspills/memcheck/racecheck/synccheck/graph/dual-GPU gateを維持する。今回はそれらのGPU gateに合格したとはしない。

### ComfyUI baselineの計測コマンド案（未実行）

Phase 2A承認後、fixtureとmanifestを確定し、idleな計測用instanceを用意してから使う。`COMFY_URL`と`APPROVED_API_WORKFLOW`は未確定のままとする。後者は承認された公開固定入力を参照する**API形式graph JSON**。cache方針は事前に`--cache-none`等で確認し、同じseedの再送がnode cache hitだけで終わった記録は採用しない。既存共有serviceの設定変更、cache消去、seed変更での回避はこのコマンドでは行わない。

以下は`POST /prompt`の送信時間だけで終わらず、**自分のprompt_idの完了まで**待つwall timeの例。APIは確認済みComfyUI revisionの[server.py](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/server.py#L1137)に基づく。`GET /prompt`はqueue件数だけを参照し、他のworkflow/historyは取得しない。node/stage別時間は別途承認した計測で収集し、このwall値をDiT単体時間とは呼ばない。新規instance起動時間も別計測する。

```bash
: "${COMFY_URL:?Phase 2A用instanceのURLを指定}"
: "${APPROVED_API_WORKFLOW:?承認済みAPI graph JSONを指定}"
export COMFY_URL APPROVED_API_WORKFLOW
python3 - <<'PY'
import json, os, time, urllib.request
from pathlib import Path
base = os.environ['COMFY_URL'].rstrip('/')
def api(path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, payload, {'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)
if api('/prompt')['exec_info']['queue_remaining']:
    raise SystemExit('計測用instanceがidleではない')
graph = json.loads(Path(os.environ['APPROVED_API_WORKFLOW']).read_text())
start = time.perf_counter()
receipt = api('/prompt', {'prompt':graph, 'client_id':'phase2a-baseline'})
prompt_id = receipt['prompt_id']
deadline = start + float(os.environ.get('BENCH_TIMEOUT_S', '14400'))
while time.perf_counter() < deadline:
    record = api('/history/' + prompt_id).get(prompt_id)
    if record is not None:
        status = record['status']
        cached = any(name == 'execution_cached' and detail.get('nodes') for name, detail in status['messages'])
        if status['status_str'] != 'success' or not status['completed'] or cached:
            raise SystemExit('失敗またはnode cache hit: benchmarkには採用しない')
        print(json.dumps({'request_wall_s':time.perf_counter()-start, 'prompt_id':prompt_id,
                          'stage_breakdown':'separate approved instrumentation required'}))
        break
    time.sleep(.5)
else:
    raise SystemExit('計測timeout: 完了時間は欠測')
PY
```

計測fixture案は、まずregistryのScene3を**prompt/ref/size/frame/seedを一切変えず**完全指定して両engineで照合し、別枠でdaily/high用の新canonical追加を承認する。Eros variantの作者推奨workflowと解析用Euler条件は別manifestにする。二段upscale・疎化が有効ならその追加演算をモデルへ入力してから比較する。上記command自体ではfixtureや生成条件を決めない。

### 更新と再判断

| フェーズ | 既存IDとの対応 | 性能モデルの更新・判断 |
|---|---|---|
| Phase 1.5 | 今回 | 初回推定、欠測、条件付き比率。Phase 2Aへ進むか判断 |
| Phase 2A | P2-01、P2-02前半 | baseline、FP16 TC/cast/HBM/PCIe/Attention、VMM/SMEM実測。model入力のkind/sourceを測定manifestへ変更し、差分と予測誤差を記録。P2B/Cの順序・継続を再判断 |
| Phase 2B | P2-02残り、P2-03 | INT8互換GEMMのproduction計測・数値oracle。初期/最適化のGEMM仮定を置換 |
| Phase 2C | P2-04 | Attentionの長さ・mask・layout別実測。Dense QK/PV実効値とworkspaceを置換 |
| Phase 2D | P2-05 | fusion、cast、scratch、ring/graph統合コストとoverlapを置換 |
| Phase 3A | P3-01、P3-04のDiT部分 | 固定conditioning/latent、全50block・全stepのDiT実測と予測誤差 |
| Phase 3B | P3-02、P3-03、P3-04残り | TE/VAE/LoRA/encode込みend-to-end、同等品質・2倍・500〜600秒の判定 |
| Phase 4 /5 | P4-01/02、P5-01 | profileで測定された律速のみ最適化、同条件Comfy比較・modern GPU回帰 |

## 再計算・入力仕様・検証

Python標準ライブラリのみ。GPU、ネットワーク、モデルfile、OS journalへアクセスしない。

```bash
python3 scripts/volta/performance_model.py --format markdown
python3 scripts/volta/performance_model.py --input scripts/volta/example-input.json --sensitivity > /tmp/volta-model.json
python3 scripts/volta/test_performance_model.py
```

`schema_version=1`。数値は原則 `{"value":0.45,"kind":"estimate","source":"assumptions"}` のrecordとし、sourceはtop-level `sources`のキー。kindは`measured/specification/source/estimate/third_party/missing`、欠測は`value:null,kind:missing`。JSON出力は完全な入力・provenance・source SHAを含む。GB=10^9 bytes、GiB=2^30 bytes、TFLOP/s=10^12 ops/s、PFLOP=10^15 ops、時間は秒、`launch_us`のみµs。`reference_pixel_frames`はpixel×frame、`input_encode_scale`は無次元倍率である。

`model`が寸法とgeometry、`hardware`が上限と容量、`scenarios`が実効仮定、`backends`が実装案、`workloads`が形状とforward scheduleを所有する。model/hardware名による演算の分岐はない。sampler/CFGを変えた場合は実際のforwardリストとconditioning/refiner回数も変更する。cacheによるQ<Kはfull-row prefillを先に記述する。

`comfy_total_s`は現在**仮の判定予算**で、出力は`conditional_ratio`のみ。欠測またはscope不一致の実測baselineなら比率はnull。将来、承認fixture・品質確認・全identity・prompt/ref/negative hash・seedと、出力`signature`に一致する`comfy_scope`を与えた場合だけ`speedup_estimate`を出す。この値も分母は推定なので実測speedupではない。fixtureの承認・manifestの真正性は別途確認が必要。weight-onlyでは比率を出さない。

NaN/Infinity、bool-as-number、負値/0 rate、非整数寸法、未知field、provenance不足、不正frames、容量超過を拒否する。sensitivityの非整数forward倍率や派生memory超過はそのpointを`total_s:null`と理由付きstatusで残し、他pointを継続する。入力そのもののmemory超過はerrorにする。

計算検証は非正方GEMM `3×5×7→210 ops`、Attention `Q3,K5,H2,d4→480 ops`、QとKの分離、frame/latent/token数、CFGとrefiner回数、cast/chunk traffic、overlap両端、stage和、R=1、単位、欠測/不一致baseline、不正入力を対象とする。FMA×2欠落、Q²への置換、overlap無視、refinerのstep重複のmutationが実際に失敗することも独立Python processで確認した。これらは計算toolの検証で、GPU演算の検証ではない。

## 更新履歴

- 2026-12-09: Phase 1.5初版。source・公開metadata・環境情報を再確認。既存ログの同条件baselineは欠測。机上モデルと3シナリオ、Phase 2A測定仕様を追加。新規render/microbenchmark、推論ソース・build設定・driver/Toolkit/モデル変更は行っていない。

## Phase 2A実測による更新（2026-12-10 JST）


**条件付きGo。** ComfyUIはEros141 frameで1569.344秒、158で1939.469秒（server時刻、各1回）。同条件telaは未実装のため、以下は実測kernelで校正したコスト推定であり、品質同等の実測speedupではない。標準H3/Euler/text512とEros/LCM/text91を別系列にした。

### 更新履歴と再現性

| 更新 | 日常141 初期/最適化・標準 s | 変更 |
|---|---:|---|
| Phase 1.5 | 798.6 / 658.5 | 未測定仮定、Comfy1200秒は仮予算 |
| 01 | 819.4 / 674.5 | 最初のL31222 packed時間から代表効率へ暫定校正 |
| 02 | 819.4 / 674.5 | shape別へ。158は982.3秒、high4288.7秒に変更 |
| 03 | — | 有効なComfy141 baseline1569.344秒。2倍の予算784.672秒を確定 |
| 04（raw上限参考） | 742.8 / 614.2 | raw GEMMとHBM/PCIe。Eros141系列は692.7 / 567.1秒 |
| 05（raw上限参考） | 695.9 / 544.3 | 別pass変換/epilogue、Comfy非DiTをproxy校正。Eros141は656.0 / 507.8秒 |
| 最終（整数対策込み） | 793.5 / 625.6 | K≤1024部分和＋FP32合算の実時間へ置換。Eros141は751.9 / 587.7秒 |

[01](benchmarks/inputs/update-01.json)、[02](benchmarks/inputs/update-02.json)、[04](benchmarks/inputs/update-04.json)、[05](benchmarks/inputs/update-05.json)の入力を保存した。同じ計算ツールで各段階の数値を再現できる。01/02は旧harness・packed oracle前の暫定結果で、最終判断には用いない。Phase 1.5の`example-input.json`と旧結果は変更せず、旧CLI JSON出力の完全一致を確認した。

raw GEMMは長K極端値で最大11216の整数誤差を示したため、最終主入力には採用しない。raw上限参考入力と最終入力を分ける。`workloads.*.measurements`は一致するM/N/KまたはQ/K/H/dの秒数だけを置換し、不一致には既存解析式を使う。identity hashから計測表を除き、測定を追加しても比較条件を変えない。19テストと秒数を2倍に壊すmutationで検証した。

### 最終時間（warm OS pagecache、新規requestの予算）

| 系列 | 初期 楽観 / 標準 / 悲観 s | 最適化 楽観 / 標準 / 悲観 s | 標準 peak GiB |
|---|---:|---:|---:|
| daily-141 | 752.1 / 793.5 / 908.7 | 584.3 / 625.6 / 740.9 | 26.00 |
| daily-158 | 926.4 / 969.6 / 1090.4 | 718.3 / 761.5 / 882.2 | 26.00 |
| high | 4216.0 / 4279.7 / 4462.2 | 3247.5 / 3311.3 / 3493.8 | 28.26 |
| practical-141 | 719.4 / 751.9 / 840.7 | 555.2 / 587.7 / 676.5 | 26.00 |
| practical-158 | 879.8 / 914.2 / 1008.5 | 678.5 / 712.8 / 807.1 | 26.00 |

楽観/標準/悲観は残る仮定の幅で、baselineの実行間信頼区間ではない。20本のGEMMと全head Attentionを実測しても、modelの数値/品質/常駐量まで測れたことにはならない。メモリ値は解析計画で、Comfy全GPU実測peak32090/32108 MiBとは別。K分割用に追加224 MiBを予算へ入れた。

### 標準推定の内訳

| 系列/案 | GEMM s | Attention s | 変換/epilogue s | その他・load・TE・VAE・出力 s | Total s |
|---|---:|---:|---:|---:|---:|
| daily-141/initial | 227.8 | 419.3 | 33.1 | 113.3 | 793.5 |
| daily-141/optimized | 189.8 | 322.5 | 0.0 | 113.3 | 625.6 |
| daily-158/initial | 255.1 | 557.7 | 36.9 | 119.8 | 969.6 |
| daily-158/optimized | 212.6 | 429.0 | 0.0 | 119.8 | 761.5 |
| high/initial | 551.5 | 3457.3 | 78.7 | 192.2 | 4279.7 |
| high/optimized | 459.6 | 2659.5 | 0.0 | 192.2 | 3311.3 |
| practical-141/initial | 225.6 | 406.9 | 32.7 | 86.7 | 751.9 |
| practical-141/optimized | 188.0 | 313.0 | 0.0 | 86.7 | 587.7 |
| practical-158/initial | 251.6 | 533.0 | 36.5 | 93.2 | 914.2 |
| practical-158/optimized | 209.7 | 410.0 | 0.0 | 93.2 | 712.8 |

GEMMはFP16 X/Wを準備済みの部分和時間（43.1–44.0 TFLOP/s）。Attentionはpacked入力と出力layoutを含む。QKV GEMM、norm/RoPEをその時間へもう一度加えない。kernel単独は約30 TFLOP/s、high約28.3 TFLOP/sで、112仕様比約25–27%。packed実効率は日常約22–24%、high約17%。Phase 1.5の25%仮定はkernel単独には近いが、50%仮定を裏付ける結果ではない。

変換はWを一度castして保持し、実測chunk2048の入力cast・3pass row/column scale+bias・FP32→BF16をM/2048倍した**推定**。tailの比例と未融合の依存コストは未測定。三pass traffic24 bytes/outputを含め、旧一律cast予算へ追加せず置換した。その他のConvRot/norm/SwiGLU/BF16 bridgeは従来の別予算を残す。

非DiTはComfy141のTE3.819秒、Video VAE27.825秒、Audio VAE0.288秒、出力2.522秒を基準に1/1.5/3倍（楽観/標準/悲観）のtela仮説を置く。textは91→基準512へ線形正規化する未校正近似、VAE/outputはpixel-frameに比例。158の実測Video VAE31.480秒に対し141からの単純比例は31.180秒だが、全shapeへの保証ではない。load/configureはstage内の遅延loadを分離できず、旧別予算のまま。これらをtela実測値と表記しない。

最適化案のGEMM1.2倍・Attention1.3倍とfusionによる別pass削除は**追加実装に対する未測定の期待値**。現行probeの達成値と混ぜない。GPU FP32へ広く退避すれば、L30801 Attentionだけで2.946秒（9.23 TFLOP/s）となり、FP16の0.899秒より約3.28倍遅い。値域問題を全体FP32化で解くとこのモデルを使えない。

### 2倍・500–600秒の条件

| 系列/案 | 条件付きコスト比 | 2倍に必要なbaseline s | 600秒に必要なAttention効率 /112 | 500秒に必要な効率 |
|---|---:|---:|---:|---:|
| daily-141/initial | 欠測 | 1586.9 | 44.2% | 79.4% |
| daily-141/optimized | 欠測 | 1251.2 | 33.6% | 50.7% |
| daily-158/initial | 欠測 | 1939.1 | 66.2% | 141.3% |
| daily-158/optimized | 欠測 | 1522.9 | 46.6% | 74.3% |
| high/initial | 欠測 | 8559.4 | 不可能（他stageだけで超過） | 不可能（他stageだけで超過） |
| high/optimized | 欠測 | 6622.5 | 不可能（他stageだけで超過） | 不可能（他stageだけで超過） |
| practical-141/initial | 2.09（品質未検証） | 1503.9 | 38.1% | 62.7% |
| practical-141/optimized | 2.67（品質未検証） | 1175.4 | 29.9% | 43.1% |
| practical-158/initial | 2.12（品質未検証） | 1828.3 | 55.6% | 102.4% |
| practical-158/optimized | 2.72（品質未検証） | 1425.6 | 40.9% | 61.7% |

必要効率は他stageを固定したcompute-onlyの必要条件。帯域制約を加えた十分条件ではない。100%を超える値は当該条件で不可能。Eros初期案は2倍予算に対する余裕4.2/5.7%で、未知コストに弱い。141最適化標準588秒は600秒を狙えるが、158最適化713秒は追加約113秒の削減が必要。tela側の品質一致が未確認なので、計算ツールのmatched speedup欄は空のまま。別ファイルの`conditional_cost_ratio`だけを示す。

### 支配要因・Sparse・次の投資先

Eros141/158初期案ではAttentionが約54%/58%、highでは約81%。GEMMだけを先行最適化するよりDenseのlayoutと値域bridgeを先に評価する。bridge/ConvRot等の未測定追加時間、Attention layout、最適化仮説、非DiT proxy倍率が支配的な未知値である。PCIe/HBMは校正済みで、PCIe帯域だけを倍にして全体が倍になる構造ではない。

[Spark分析](spark-feasibility.md)は2/8 Dense warmup、相対効率0.8、全render追加10/30/100秒と実仕事率100/75/50/25%を掃引した。追加30秒・仕事率25%ならEros141/158は約572/669秒、high約2527秒。仕事率75%のbreak-evenはEros141で約19秒なので、追加30秒なら損になる。保持率25%の実仕事率上限は約31%であり、この25%掃引とは別。Sparseの品質・時系列・音声は未検証。Denseで目標へ届くならSparkを必須にしない。

再計算は[benchmark手順](benchmarks/README.md)。集計は[summary.md](benchmarks/summary.md)、最終入力は[phase-2a-input.json](../../scripts/volta/phase-2a-input.json)、stage snapshotは[update-final.json](benchmarks/update-final.json)、条件/感度は[decision.json](benchmarks/decision.json)と[spark-sensitivity.json](benchmarks/spark-sensitivity.json)。Phase 2B以降の実装は今回行っていない。

## Phase 2B実測による更新（2026-12-10 JST）

[最終報告](phase-2b-report.md)、[leaf manifest](benchmarks/phase-2b-leaf.json)、[新入力](../../scripts/volta/phase-2b-input.json)、[再計算結果](benchmarks/phase-2b-model.json)を追加した。sm70 foundationとBF16/暫定INT8 leafを実コードで測定し、実ワークロードと一致するM30801/34457・4主要N/Kだけを更新した。全モデル・Attentionは未実装で、品質同等のspeedupではない。

| Eros系列 | 初期 標準 s | 最適化仮説 標準 s | Phase 2Aとの差 s | Comfy実測 / 推定 初期・最適化 |
|---|---:|---:|---:|---:|
| 141 | 784.650 | 634.058 | +32.723 / +46.342 | 2.0001 / 2.4751 |
| 158 | 951.048 | 764.860 | +36.875 / +52.060 | 2.0393 / 2.5357 |

新INT8 leafはK≤1024部分積をINT64へ合算し、変換/scale/bias/BF16を含めて測定した。旧43–44 TFLOP/sはFP32合算のPhase 2A履歴として残す。一括71–78 TFLOP/sは実験参考で、既定経路にも品質合格にも使わない。K sweepや融合kernelの追加最適化は実施していない。

BF16 leafは正確なFP32展開とpedantic FP32 GEMMを選んだ。従来projection3%という仮定をその実測コストで再評価し、INT8の最適化係数から独立させた。**3%は測定したモデル比率ではなく、実モデルのBF16投影shape/量は未校正。** stage内訳は1回のwarm trace比率をtotal中央値で正規化しており、個別stageの中央値ではない。追加INT64 scratchは旧FP32 sumとの差224MiBだけをreserveへ計上した。peak26GiBは引き続きTE等の仮定を含む推定で、full-model peakの実測ではない。

600秒に必要なAttention peak効率は141初期43.71%・最適化仮説34.82%、158初期66.84%・最適化仮説49.60%。500秒は順に79.45%/54.28%と148.44%/83.79%。他stage固定・帯域無視の必要条件で、未知のnorm/RoPE/fusion/graph/LoRA/TE/VAE統合費を0と測定した意味ではない。141初期は2倍予算に約0.02秒しか余裕がなく、達成保証はしない。

Phase 2A入力・manifestを変更せず、Phase 1.5/2A/raw入力の旧計算出力は開始SHAと完全一致を確認した。`python3 scripts/volta/phase2b_model.py`で再計算する。Phase 2C以降には未着手。次は別途承認後のDense Attentionを推奨し、整数厳密性・実activation・品質/速度の最終判断はbacklogとする。

## Phase 2B.5候補別モデル（2026-12-10 JST）

[比較報告](phase-2b.5-report.md)、[先行技術台帳](prior-art.md)、[新入力](../../scripts/volta/phase-2b.5-input.json)、[集計](benchmarks/phase-2b.5-model.json)を追加する。旧Phase 1.5/2A/2B入力・結果・計算toolを変更しない。再計算は `python3 scripts/volta/phase2b5_model.py`。品質一致の実測speedupは引き続き欠測である。

候補はBF16 storage＋W8A16、FP32状態＋W8A16、さらに固定投影のguarded W16とV-only lifetimeを仮定する混合案。主要4行列は同じM/N/K/dtypeに一致するcold projection実測へ置換し、W prepareを毎projection一回含める。prepared GEMM単体をGEMM stageへ置き、cold総時間との差を変換/epilogueへ置く。独立に測った各stage中央値を足してcold実測を上書きしない。optimizedはGEMM1.2倍・Attention1.3倍の旧仮説を明示的に保持するが、変換/重み準備を0にはしない。

normは2回のhidden norm＋QK/V prepareを計上する。RoPEを含まないprepare timing、残るSwiGLU/residual traffic、BF16 QKVのwiden、未計測integrationを区別し、旧`other_s`は置換する。古いConvRot/量子化予算を新しいA16 prepareへもう一度加算しない。TE/VAE/出力のComfy proxy、loadとrefinerの不確かさは残る。固定BF16投影の3%は依然として実model比率ではなく、FP32 baseline leafまたは未測定shapeのFP32 rateで評価する。混合案のW16 rateを他N/Kへ当てる部分は推定である。

hidden norm bridgeは全6Mで修正版の同じkernelを測定した。BF16 storage往復のwiden/storeを含め、FP32状態の利点を異なるnorm実装間の差から推測しない。Attention outputの必要なFP32→BF16、FP16→FP32/BF16 castも実測し、別stageへ計上する。WMMAのnative FP32出力がそのままstateになる場合のみcast0。CUTLASSを選ぶ容量感度では、FP16 intermediateとlayout変換の一時bufferも含める。

FP32退避はprojection呼出し全体の仕事率0/1/10%を楽観/標準/悲観の感度として置いた。実activationから測った頻度ではなく、row選別/compaction/graph分岐の性能も未測定である。FP32 proxyはPhase2Bの同M/N/K BF16→FP32 leafを使い、未一致shapeはFP32 rate推定と明記する。fallback仮定を0/1/10/100%へ変えて再計算できる。guard実装と品質を通る前に、0%の予算を保証値にしない。

Attentionは新しい同L/H/dの全head実測だけを置換する。L31222/34878等の未測定shapeにL30801/34457の秒数を無言で比例適用せず、その部分はPhase2B校正を保持する。旧L75626 packed時間と新WMMAの直接BLHD時間を比べる場合も、copy込みCUTLASSとFP32出力化の比較を併記する。

容量はcompressed主重み、other weight、h/attn/y、canvas/RoPE、QKV/V、half QKV、snapshot、chunk product/SwiGLU、LSE、Ring、context/safetyを分ける。QKV prepare/Attention/MLPのworking setは同時lifetimeの最大を取り、単純加算しない。旧INT64 sum用0.4375GiBを退役する。full FP32 packed QKV案と、全FP32 V＋chunk Q/K prepare案を分け、32GiBに収めるための常駐block数を明示的に再計算し、そのH2Dと初期upload費も更新する。V-only案は未実装であり、この容量値はfull-model実測peakではない。

標準FP32状態案の確定値（秒、初期 / 最適化仮説）:

| workload | Phase2B.5推定 | Phase2B保存値 | 推定peak / 常駐block |
|---|---:|---:|---:|
| practical-141 | 619.424 / 518.648 | 784.650 / 634.058 | 26.973GiB / 47 |
| practical-158 | 734.849 / 611.561 | 951.048 / 764.860 | 27.664GiB / 47 |
| daily-141 | 746.516 / 629.246 | 旧モデルを保持 | 27.051GiB / 47 |
| daily-158 | 916.337 / 764.658 | 旧モデルを保持 | 27.743GiB / 47 |
| high | 2804.769 / 2271.101 | 旧モデルを保持 | 31.857GiB / 37 |

141の最適化仮説は500–600秒内、158は600秒まで11.561秒不足する。guarded W16＋V-only案では158最適化仮説593.099秒だが、W16比率/外挿とlifetimeの追加仮定を要する。品質未検証のためtela実測speedupは出さない。全3シナリオ・候補・stageと更新Spark感度は[報告](phase-2b.5-report.md)に示す。

## Phase 2C.2 — policy別の実測overlay

`scripts/volta/phase2c2_model.py` と[新input](../../scripts/volta/phase-2c.2-input.json)は、承認済みPhase2B改の容量solver・GEMM実測を再使用し、normal/strict/diagnosticのtransform、range/prepare、Attention、finish時間と実carve bytesを置き換える。旧input/resultは保持する。

```bash
python3 scripts/volta/phase2c2_model.py \
  --input scripts/volta/phase-2c.2-input.json \
  --output docs/volta/benchmarks/phase-2c.2-model.json
python3 scripts/volta/test_phase2c2.py
```

同shape・同値を各policy/roundで再生成し交互順に測定する。実Activationのscaled semantic leafは、同Lの実測を用いた頻度0/10/50/100%の感度として独立表示し、異なるLへ無条件に倍率を外挿しない。full trajectoryにおけるscale/refusal/fallback頻度は未確定。既定予算はcomponent合格を条件とする推定であり、生成時間・品質の実証ではない。Comfy比較にはErosとRef2VA、量子化・schedule・checkpointの差を残す。Spark効果、未実装fallback成功、退役したGEMM1.2倍／Attention1.3倍は加算しない。最終数値は[2C.2報告](phase-2c.2-report.md)と[再計算結果](benchmarks/phase-2c.2-model.json)を参照。

2C.2最終再計算は新GEMM20点×3policyとAttention全stageを使用する。標準margin1GiB normalはpractical141/158=511.890/600.993秒、daily141/158=572.876/663.617秒、high2164.644秒（すべて合成unscaled leaf条件）。実L30801 semantic100%感度はpractical141=1047.629秒、同Comfy費用比約1.50で500–600秒/2倍目標を満たさない。数値不合格3/9も費用のみの感度へ含め、qualificationを併記する。生成成功・native fallback・Sparkの効果を加算しない。N3未達のためPhase2D非推奨。highの旧2149.290秒はQ再利用なし、新planは再利用ありのため、純policy比較は旧同条件2154.771秒/30.695830GiB/16と区別する。
