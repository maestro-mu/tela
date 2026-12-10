# Phase 3A — 実DiT全trajectory報告

2026-12-11 JST。対象 `feature/volta-sm70`、[依頼書](phase-3a-task.md)。Phase2D承認済みの方式と独自barの保留を維持する。

1. **実行済み:** 公開Eros INT8 ConvRot、既存CC0 toy boat、seed702026、640×1152/141frames、LCM/simple/CFG1/8step、shift12/3、LoRAなし。同じcheckpointと実conditioning/initial latent/noise/sigmaで、2 refinerと異なるDiT **50 block×8 step=400 block呼出**を実行した（モデルforwardは8回）。
2. **参照比較:** 同一ComfyUI参照に対する最終Video relL2 **15.754896%**、Audio **12.158109%**。両latentはfiniteで更新済み。局所oracleは通過したが、この差を数値一致・最終品質合格とは認定しない。
3. **実時間:** 通常DiT wall **409.708秒**、旧DiT推定430.516秒との差 **−20.808秒**。未実測TE/VAE等を旧別項に残す条件付き全生成予算 **488.070秒**。全生成・同品質速度の実測ではない。
4. **メモリ:** 50 descriptorでscratch **7.010664GiBを一つ**共有。通常50 residentの観測使用27.453GiB、最小free4.280GiB。47 resident/2-slot stagedは使用27.094GiB、free4.639GiB、host pin128.016MiB。free起点のexternal二重控除なし。
5. **実選択頻度:** native traceで高速 **22,237/22,400 head（99.272%）**、全head高速 **376/400 invocation**。semantic163 head。Comfy由来の頻度を転記していない。
6. **回帰と残gate:** CPU54、Volta7、sanitizer、failure recovery、実caller mutation、全step repeatを下表とmanifestで区別。sm70 spill0/64、modern narrow sm86は旧hot4件をFailのまま保持。公式golden・dual modern GPU・Windows・full-model CFG1/2は未実施。
7. **次段階:** 限定DiT実行は成立。3Bでは同じlatentのdecodeと品質・精度差の切り分けを優先することを推奨するが、同品質目標の達成判定は保留。**3BのTE/VAE実装・decode・動画音声生成には着手していない。**

## 入力と参照の成立性

開始localは`a95e869`、originから通常fetch/fast-forwardして`5a43f0f`へ同期。mandarinで編集し、sweetの既存dirty worktreeを保存したまま、専用`/home/mune/tela-phase3a`を作成した。upstream/mainはmerge/rebaseしていない。[Prior Art](prior-art.md)の開始mainは`281db8b`、終了前はWindows UTF8/VRAM query修正の`2a4c37f`。関連差分を読み、DiT方式の変更が無いことを確認した。PR235/tlsneo/1Catは既知SHAのまま。固定外部rootのclean検査・noticesを維持した。

Ref2VAにErosの正規化済み入力をresidualとして再解釈した2D fixtureは今回のgoldenに使っていない。既存Eros distilled 8stepの正規構成を使い、両側checkpoint SHA256を`267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`（20,197,375,632 bytes）へ固定した。base Ref2VAのscheduleやcanonical人物sceneの成功ではない。promptは既存`comfy_baseline.py::PROMPT`を一字も変更していない。

ComfyUIは既存`9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`。隔離port8290・専用base-dir・今回のrequest IDだけを使用し、VAE/decodeなしのlatent nodeで停止した。既存source、venv、model、他serviceは変更していない。初回hookのpacked tensor取り扱い失敗は再取得で解消した。さらにpositive textをnegative zero textで上書きしていた取得bugを修正し、textだけ再取得した。再取得raw positive textを**元のComfy refinerへ通した出力が、本来の8step参照のpositive text境界とbit-exact（max_abs0）**であることを別requestで確認した。古い`text-input.safetensors/text-output.safetensors`は不使用と明示する。

実inputはvideo`[1,24,42,72,40]`、audio`[1,32,2,235]`、raw text`[91,5120]`。packed orderはtext91→audio470→video30240、**L30801**。42 latent framesはH3時間配置で141 pixel framesに対応する。9個の実sigma、7個の実noise、time、row_mod、positionsを固定し、seedだけの一致を仮定しない。Comfy simpleの1000点table indexとnative既定scheduleの差を実コードで確認し、captureのexact scheduleを渡す。

[入力manifest](benchmarks/phase-3a-input.json)は全tensorのhash/shape/dtype、positive text再確認、実sigmasと取得元を記録する。[参照manifest](benchmarks/phase-3a-reference.json)はrequest/forward時間を持つ。8回のreference DiT wall合計は**1537.297秒**、request全体1542.279秒。sparse hook保存費用を含み、precisionも異なるので、nativeとの算術比を同品質高速化と主張しない。旧1569.344/1939.469秒は別の生成baselineであり今回のDiT参照時間ではない。

## 実装と意味論

[trajectory契約](dit-trajectory.md)にstageごとの保存/計算dtype、layout、audio carry/scale、位置とmodulation、LCM更新を記載した。限定`model::dense::denoise`と薄い`tela-volta-trajectory`を追加した。full engineの`model=false`と未対応featureの早期拒否を維持し、TE/VAE stubやTorch/ATen linkは追加していない。

- 既存samplerの`Slots`をcoreのcanonical ownerへ移し、time lifetimeで共通measure/carveする。`dense::Workspace`が一つのscratch/statusを所有し、全blockのimmutable descriptorが借用する。scratchのrewindはsampler live slotsを壊さない。
- checkpoint helper/AdaLN投影を共用し、actual Erosのmain/refiner INT8 ConvRot+F32 row scaleと、BF16 fixed/norm/AdaLN weightsを検査する。全重みをFP16/FP32へ一括展開せず、一行列snapshotと4096row MLP chunkを維持する。
- refinerはsampling前に一度、2block。各stepでinitial/updated latentをembedし、exact times/row_mod、weighted Q/K Norm/RoPE、block0…49、独立video/audio head、LCM updateを順序通り接続する。audioはcarried scale4からexport時`/4`。
- final headのFP32入口はFP64 RMS energyで巨大finite値の二乗overflowを防ぎ、FP32 norm/accumulation/outputを維持する。元modern BF16入口の丸め境界は保持する。sm70 RoPEのsincos併用でspillを除去し、modern側は従来命令を保持する。
- sticky fatalは列/head/sampler境界で確認し、失敗を成功latentへ渡さない。traceはarena全域とのaliasを拒否する。Slotsの二つのvector確保はplanしてからcommitし、どちらのallocation failureでも状態を保つ。
- 全stepのstreamingは一つのRing。logical pieceとphysical slotの位相をstep間で維持し、copy→compute wait→consumer event→reuseを保証する。明示staged指定のpin確保失敗はpageableへ黙ってfallbackせず拒否する。
- graphはresident限定のblock capture。step0 eager warm、step1 capture、step2…7 replay。shape/policy/source/version/residency/stream/arenaの変更ではownerをdrain/破棄して再planする。streaming/trace graphは早期拒否。

## 同一参照との誤差と局所検証

各値は全要素でVideo/Audioを別集計したrelL2百分率。packed audioのscaleはnative/referenceとも一致させた。

| step | Video prediction | Video updated | Audio prediction | Audio updated |
|---:|---:|---:|---:|---:|
| 0 | 1.704451 | 0.021221 | 4.958034 | 0.069099 |
| 1 | 4.400659 | 0.125218 | 1.603597 | 0.088263 |
| 2 | 7.166602 | 0.366006 | 1.543171 | 0.153115 |
| 3 | 9.341452 | 0.786448 | 2.312563 | 0.352682 |
| 4 | 12.422293 | 1.726402 | 3.502597 | 0.900727 |
| 5 | 14.082585 | 3.441211 | 4.566806 | 1.989859 |
| 6 | 14.910247 | 7.538190 | 8.961285 | 6.800977 |
| 7 | 15.754896 | 15.754896 | 12.158109 | 12.158109 |

最終Videoはmax_abs3.971617、p99_abs0.654398、cosine0.987629、bias0.000141、native/reference RMS1.006672/1.003809。Audioはmax_abs0.839775、p99_abs0.271245、cosine0.992599、bias0.000309、RMS0.498290/0.499078。[数値artifact](benchmarks/phase-3a-numerics.json)に各stepのmax_abs/p99/cosine/RMS/bias、block0/24/49 sparse17row×全column比較を保存した。block49 sparse relL2はstep0で2.749%、step7で19.534%へ増える。sparse統計を全rowのgateとは称さない。

Comfy V100はFP32 manual-cast stateとactivation INT8 quantization/emulation、nativeはW8A16 weight-only/FP32 stateとBF16 MatrixRoPEであり、演算経路が同一ではない。精度差の寄与は確認したが、最終差の全量をそれだけで説明したとは主張しない。

| 独立検査 | 実施範囲と結果 |
|---|---|
| Fixed embedding | 実step0の各modality17row、全5376出力/全KのFP64。Video relL2 1.752e-7、Audio1.008e-7 |
| W16 final head | 各8step×2modality=16件、実H17row、全5376K/全96または32出力。元A16 gate全件Pass、最大relL2 **1.971e-6未満** |
| Head unhappy inputs | 全K FP64 oracle、1e30/1e-30/zero、partial rows。FP32 RMS二乗overflow mutationを検出 |
| Refiner | 全91row/全K FP64 weight-onlyにnative relL2 **0.035831%**、Comfy1.164888%。activation INT8数学tierも別記、公式goldenではない |
| LCM | 実全stepのnative predictionと固定noiseから独立FP64 update。最大relL2 **3.740e-8未満**。参照とのerror recurrence residual max_abs **4.390e-7未満** |

旧Block49独自raw/row/LSE barのFailは承認済み保留のまま。今回新しい緩いbarを作ってtrajectoryをPassにはしていない。本家必須semantic、nonfinite/overflow、異常系、元A16 oracleを緩めない。誤差は初期predictionから増幅し、終端sigma0でそのままlatentへ入る。3Bではこれを最優先に視聴・decode比較し、必要ならactivation precisionとAttentionの局所差を同一入力で分離する。常時FP32 fallbackや新しい精度方式は今回追加していない。

## 時間・メモリ・実dispatch

全4runの全step prediction/updated latentと最終2latent、計18ファイルのSHAはすべて一致した。[実行artifact](benchmarks/phase-3a-trajectory.json)にcommand、binary/source/input/model hash、GPU telemetry、全block/step eventを保存した。clock固定なし。少数runの差0.3%程度からgraph/streamingの速度優位を認定しない。

| plan（8step） | DiT wall秒 | CUDA観測使用GiB | task allocation差GiB | 最小free GiB | pin MiB |
|---|---:|---:|---:|---:|---:|
| resident50 normal | 409.708 | 27.453 | 26.510 | 4.280 | 0 |
| resident50 trace | 410.157 | 27.469 | 26.525 | 4.264 | 0 |
| resident50 graph | 410.593 | 27.555 | 26.611 | 4.178 | 0 |
| resident47/2slot staged | 409.318 | 27.094 | 26.150 | 4.639 | 128.016 |

通常runの新process wall413.554秒。load/configure/fixture/conversion/upload wall2.598秒（GPU upload event2.196秒はその内数）、refiner wall0.04160秒/event0.04158秒、post-refiner plan0.01618秒、tensor archive/export wall0.38078秒。事前hash読込でfile cacheはwarmであり、cold SSD時間ではない。DiT wallはarchive時間を除く。GPU stage event合計はembed33.352ms、blocks409630.953ms、head73.168ms、sampler7.994ms。eventの計測境界/非同期費用はwallと完全一致しないため足し合わせて別の全生成時間にしない。

graph step0 eager51.098秒、step1 capture51.253秒、replay6stepは51.298…51.515秒。観測freeはnormalより約104MiB少ない。小shape APIで初回graph context reserve20MiBが残り、warm後の反復はexact free差0を検査する。長Lのfull repeatは別のprofileで区別する。

実traceはQscaled96/Kscaled163 head、V共通exponent0…6。Q/Kのfirst/mid/last row sample exponentは0…3/0…4で、全row min/maxとは称さない。semantic headはblock45=23、48=16、49=124（8step合計）、他blockは全head fast。scale traceはbounded D2Dのみで、normal時間から分離した。packed full attentionはaudio/video/textを同時に処理するため、modalityごとの独立Attention時間は定義しない。headのmodality時間は追加1step planのeventで記録する。

共有scratch7,527,642,880 bytes、通常Slots724,670,728 bytes、resident/fixed/refiner weight20,207,000,320 bytes。stream47はweight19,050,148,096 bytes＋Ring771,234,816 bytes。CUDA total34,072,559,616 bytes、plan前free33,059,766,272 bytes。marginはfreeから一度控除し、total capでは既存external/contextを一度だけ控除する。峰値はplan後・各stepのcudaMemGetInfoと10秒間隔NVMLで観測した値で、未捕捉の一時峰値を保証する値ではない。

追加のmargin0.5/2GiB、24GiB cap・35resident、CUPTI pinned/staged、full repeatの最終値は[memory artifact](benchmarks/phase-3a-memory.json)と[streaming artifact](benchmarks/phase-3a-streaming.json)に集約する。全8stepと単stepを明記し、高負荷158frames/text512は未測定とする。入力shape/step/precisionを小さくして容量合格にはしていない（安全性試験用の小fixtureは別項）。

| 追加plan（元の同じinitial latent、50block単step） | DiT秒 | CUDA観測使用GiB | device free GiB | total capに対する残余GiB |
|---|---:|---:|---:|---:|
| resident50、margin0.5GiB | 51.054 | 27.453 | 4.280 | — |
| resident50、margin2GiB | 51.021 | 27.453 | 4.280 | — |
| cap24GiB、resident35、2slot staged、margin1GiB | 51.056 | 22.785 | 8.948 | 1.215 |

通常margin1も同じresident50 live setで4.280GiBを残す。cap24は入力/precisionを変えずweight residentを35へ変更し、requested margin1GiBを満たした。3planともstep0 prediction/updated latentが通常8stepのstep0とbit一致。modality headの追加eventはvideo約7.67…7.86ms（共通modulation含む）、audio約1.32…1.35ms。これは単stepの値で、過去8stepのmodality event未取得部分を補間しない。

実full runnerのCUPTI（同じinitial latent、50blockの**単step**、47resident/2slots）は次の通り。各1.156852224GBの実weight DMAで、全copy区間とkernel区間の交差を計算した。

| source | copy数 | DMA ms | kernel重複 ms / % | 非重複DMA ms | 実DMA GB/s | steady kernel union秒 |
|---|---:|---:|---:|---:|---:|---:|
| pinned tail | 3 | 88.404 | 33.078 / 37.417% | 55.326 | 13.086 | 51.198 |
| bounded staging | 48 | 88.411 | 88.338 / 99.918% | 0.073 | 13.085 | 51.004 |

pinnedの最初の2copyはkernelとの交差が小さく、3本目は重なる。初期prefetchを含む単stepの実timelineであり、2D反復projectionの95.655/97.790%とはworkload/開始条件が異なる。今回の値で過去の結果を上書きせず、8step全体の重複率へも外挿しない。初期全H2Dは両側19.064675GB、GPU union2.046/2.064秒。export D2Hは約2.95ms、最後のkernel後のhost sync API合計0.139/0.122msで、teardown全wallとは別の狭い指標。

native CLI eventで観測した単step wallはpinned51.275秒/staged51.025秒、Ring lease host wall0.00654ms/2304.134ms。leaseにはconsumer完了とslot再利用待ちが含まれるため、2.304秒を非隠蔽PCIe転送時間と解釈しない。CUDA eventのH2D windowもhost staging間隔を含み、純DMA区間とは違う。clockとprofiler費用を含む各1回で、compute contentionや速度優位の有意差は確定しない。両profileのprediction/updated latentは通常step0とbit一致。

同一processで元の全8step graph→全8step stagedを再実行した。16 model forward完走・両最終latent bit一致、終了freeは両方32,948,617,216 bytes、pins0。graph410.079秒/stream409.812秒、外側profile wall828.835秒。RAM cap80GiB、RSS peak20,067.96MB、swap0、major faults4、SSD write0.01MB、VRAM leak0、orphans0。初回だけ残るcontext/graph reserveを除去したことにはせず、task owner解放後の同一freeを検査した。

## 性能モデル更新

[再計算artifact](benchmarks/phase-3a-model.json)は実DiT409.707816秒で旧DiT430.515645秒を置換し、旧refiner0.008118秒も実0.041599秒へ置換する。旧fixed projection推定21.122187秒はDiT内へ吸収し二重計上しない。旧caller/Attention mixtureと実値の違いもあるため、差20.807829秒のすべてを一要素の改善と断定しない。

旧load26.639926、TE5.728865、video VAE41.737338、audio VAE0.431767、output3.782838秒（合計78.320733秒）は**今回未実測のproxy**として別項に残る。条件付き合計488.070148秒は500/600秒予算に収まる算術結果だが、同品質・full-engine capacityは未検証。退役1.2/1.3係数、未実装fallback、W4/Sparkのgainは加算していない。DiT kernel時間が支配的で、graphのlaunch削減より局所精度/Attentionとweight prepareを次の調査候補とする。

## Gateと失敗履歴

| gate | 判定 / 証拠の範囲 |
|---|---|
| A1 fixture/build | Pass: same model/input hashes、positive text再確認、正規LCM8step、限定source closure |
| A2 shared memory | Pass: 一つのWorkspace、resident/2slot stream、cap/marginとalias拒否。追加planはartifactへ |
| A3 full DiT | Pass: 異なる50block×8、finite/sticky status全0、全step更新とnative video/audio export |
| A4 numerical | 局所必須oracle Pass。最終reference一致・品質は**未認定**。旧独自barは承認済み保留 |
| A5 scheduler/safety | Pass: queued/stream cancel→retry、graph/stream切替、pin/cap拒否、warm exact free/pin復帰、実全8step×2repeat |
| A6 performance | Pass: 通常/trace/graph/stream実時間、実dispatch、peak、実転送と更新予算を別集計 |
| A7 decision | 3Bで同一latent decode/品質・precision差を優先評価することを条件付き推奨。未着手 |

最終件数・個別mutation/error・hashは[verification](benchmarks/phase-3a-verification.json)とmanifestへ保存した。Release/ASan各7/7、memcheck5実行0errors、synccheck/racecheck10/10・0skip/0hazards、TSan5/5、Python92/92、CPU54/54、mutation73/73検出、negative11/11拒否。実callerのBlock skipはevent計測を保ったまま数値oracleで検出する。pin不足は正確なstaging拒否理由と両最終latentの不在を検査した。strict style/perf、diff check、final build warnings0。modern strict spillは下記の旧Failを保持する。

API memoryはcap80GiBで外側2反復、各process内でbaseline/warm/queued cancel/cap拒否/retry/graph/stream/stream cancel/retryを実行し、warm後のfree33,036,697,600 bytes・pins0へexact復帰した。wall37.413/37.748秒、RSS peak19,903.98/19,904.13MB、major faults0、warm SSD write0MB、swap0、VRAM leak0、orphans0。実model APIは外部weightを要するopt-inでdefault CTestへskipを増やしていない。sanitizerは小shape/代表integrationで、50×8そのものをcompute-sanitizerへ掛けたとは称さない。

途中の取得hook失敗、text上書き、head広値域overflow、Slots allocation原子性、trace scratch alias、冷graph reserveをleakと誤認した試験、block-skip mutationのeventエラーを修正した。修正前の失敗logはローカルに残し、最終成功とのhashを分けた。modern full buildはCUDA12.9/GCC14で完了。fresh narrow sm86 strict spillは旧4hot/6cold/1029 entries、新規増分0。古い86/89/120混在buildは15hot/18cold/3433 entriesであり、4件と読み替えない。

公式Sage kernel/modern golden、dual sm86+sm89 canonical A/B PSNR/SSIM、実modern GPU、Windows、full-model CFG1/2 graph、native TE/VAE、canonical人物/LoRA、最終視聴/品質は**Not run**。対応実機/未対応full-engine境界と3B未承認による。数学tierを公式goldenに置換しない。

## 再現と3Bへの受け渡し

`scripts/volta/benchmarks/trajectory/`にreference、assemble、run、compare、independent oracle、CUPTI、safety/mutation、bounded collectorを置いた。専用build・fresh outputで実行する。raw tensor/model/external source/binary/巨大traceは公開repoへ入れない。

```bash
source ~/.config/tela/env.sh
cmake -S native -B build-phase3a -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_TESTS=ON \
  -DH3_VOLTA_FMHA_ROOT=/home/mune/tela-phase2c-1cat \
  -DH3_VOLTA_CUTLASS_ROOT=/home/mune/tela-phase2c-cutlass
cmake --build build-phase3a -j4
# MODEL: 上記SHAの既存公開Eros。INPUT: exact positive textを含む取得済みfixture。
flock /tmp/tela-volta-phase2a.lock python scripts/volta/benchmarks/trajectory/run.py \
  --model "$MODEL" --fixture "$INPUT" --output build-phase3a/reproduced
/home/mune/venvs/comfy-v100/bin/python scripts/volta/benchmarks/trajectory/compare.py "$INPUT" build-phase3a/reproduced \
  --output build-phase3a/reproduced-comparison.json
```

新たに参照を取得する場合は`TELA_PHASE3A_REFERENCE`を専用rootへ設定し`start_reference.sh`と`reference.py`を用いる。常設Comfyへcustom nodesをインストールしない。capture後`assemble.py ROOT --text-root POSITIVE_ROOT`、実model/input hashをidentityへ固定してから比較する。raw場所と取得request IDはinput/reference artifactにある。

identity作成には`assemble.py ROOT --text-root POSITIVE_ROOT --model MODEL --request REQUEST_JSON --text-request TEXT_REQUEST_JSON --comfy-sha SHA`を使える。修復したpositiveを再確認する専用processは`TELA_TRAJECTORY_SOURCE=ROOT`も設定し、別の専用`TELA_PHASE3A_REFERENCE`で起動して`reference.py --refiner-check`を送る。`test_python.py`はComfy custom-node packageをimportせず92件をまとめて実行する。`run_plans.sh`、`run_safety.sh`/`finish_safety.sh`、`collect.py`は専用worktree/buildから実行する。collector既定は全7plan・両CUPTI・両memory profile・最終件数を検証してから完了manifestを作る。

3Bの境界は`final-normal/video.safetensors::latent`（F32、`[1,24,42,72,40]`、scale1）と`audio.safetensors::latent`（F32、`[1,32,2,235]`、carry除去済み）。各SHAはtrajectory artifactにある。reference final-latentと同条件decodeするために保持し、今回の部分step出力と混同しない。ending実装SHAと配布branchは[provenance](phase-3a-provenance.md)へ記録した。
