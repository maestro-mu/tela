# テスト・性能・品質評価計画

## Phase 3B.2 — native実APIとoracle（2026-12-11 JST）

[報告](phase-3b.2-report.md) / [最終検証](benchmarks/phase-3b.2-verification.json)。CPU54/54、SM70 Release10/10（既存7＋Video plan/Video ops/TE）、Python92/92＋品質5/5。実stock tokenizerとのtoy boat91 IDs/native positionsはstock pure-text arange契約に全一致も確認。新TEは実小型W8/W16 checkpoint・独立FP64全出力・非自明3-axis/GQA/融合順/再load。Video opsはFP64→halfのpostquant/embed/channel/batch/register/zero suffix、SwiGLU/residual、alignment/alias、NaNを検査する。Raw half Attentionのpartial/segmented出力と狭型overflowも追加した。

実共有libraryの全長2本は400block/8X0/progress metadata、owned出力、spec、失敗set rollback、queued cancel後retry、host prompt cache hit、RGB/PCM/latent exact一致、warm freeを検査。cap拒否やblank/frozen/silent PCM検査を加えた最終harnessとprofile外側repeat2はmanifestへ分離。sanitizerは小shape/代表integrationであり、全50×8をsanitizer検証したとは称さない。

既存mutation/negativeはtyped runner抽出に追従し、新TE/VAE semantic mutationを追加。最終sanitizer/TSan/mutation件数はmanifestで区別する。modern既存hot spill4はFail維持。新native視聴は未承認、3B.1視聴のみ承認済み。公式VAE/golden/dual sm86+89 canonical/full CFG1/2 graph/WindowsはNot run。次承認単位は初回PR準備、W4/Sparkは別PR。


最終mutation85/85、native ASan10/10、memcheck6件・race/synccheck14件、TSan5/5。CPU ASan/UBSan/LSanはWSL driverの最小再現付き300byte leakにより44Pass/10Fail/0skip。Failを抑制・Pass化しない。詳細は最終検証manifest。

## Phase 3B.1 — 同一VAE品質比較（2026-12-11 JST）

[報告](phase-3b.1-report.md)、[検証](benchmarks/phase-3b.1-verification.json)、[harness](../../scripts/volta/benchmarks/quality/collect.py)。実process_in/out roundtrip、同一VAE config、全141frame/PCMのfinite/非blank/非frozen/非clipping、ffprobe、mandarinの全12file hashを検証した。同じ参照latentの再decodeは全frame/PCM file bit一致。全Video decode後のharness例外→cleanup→次の全decode成功、終了時GPU baseline復帰も確認した。5件のCPU metric/identity/startupテストと既存専用buildのvolta_contract 1件が成功、skip0。

視聴素材は用意したが、agentによる動画再生・音声試聴は未実施。Q6は依頼者待ち。異なるDiT latentに同一latent VAE比較のPSNR/SSIM barを転用しない。実OOM/cancel/競合、公式fixture、dual sm86/sm89、Windows/full-model CFG1/2はNot runで、native移植/PR前の残gateを保持する。

## Phase 3A — 全trajectoryと失敗復帰（2026-12-11 JST）

[3A報告](phase-3a-report.md)、[manifest](benchmarks/phase-3a-manifest.json)。既存CPU54/Volta6/Python91/mutation62に、Volta trajectory oracle1、Python exact-positive/noise fixture1、共有status/trace mutation2、実caller mutation8、Slots原子性mutation1を追加する。sanitizer/小fixtureと長L全8stepを区別し、skip/未実施をPassへ変えない。

新検査は独立FP64 fixed/head/AdaLN、広dynamic range・partial rows、実LCM、共有Workspace/全域alias/sticky status、block順序、実API queued/stream cancel→retry、graph/stream切替、cap不足、malformed times/modality/noise/positions、pin不足、warm exact free/pin復帰。API/repeatは実weightが要るopt-inでdefault CTestへ外部依存skipを足さない。Slotsのallocation faultは両vector reserve失敗を検査し、既存concurrency suiteをTSanで5回実行する。

最終結果はCPU54/54、Volta Release/ASan各7/7、Python92/92、mutation73/73、negative11/11、memcheck5実行0errors、race/synccheck10/10・0skip/0hazards、TSan5/5。実全8step×2の同一process graph→stream反復と、小fixture API外側repeat2はVRAM leak0、orphans0。API warm SSD write0MB、exact free/pins復帰。sm70 64entries/0spill。modern narrow sm86は旧4hot spill Fail・新規増分0。個別証拠は[verification](benchmarks/phase-3a-verification.json)。

50×8が4planで完走し、18出力fileのSHAがすべて一致した。実head16件+embedding2件は元A16 gateを検査。step/modality別reference差とLCM FP64 recurrenceを保存し、新barで最終latent差を合格にしない。最終件数・失敗履歴は3A報告/manifestを参照。公式Sage/modern golden、dual sm86/89、Windows、full-model CFG1/2、decode/品質はNot run。

## Phase 2D — 実caller・lifetime・streaming gate（2026-12-10 JST）

[報告](phase-2d-report.md)、[manifest](benchmarks/phase-2d-manifest.json)。基準CPU54/Volta5/Python85/mutation46を保持し、実APIのVolta integration1とモデルPython6、mutation16を追加。結果はCPU54/54、Volta6/6、Python91/91、mutation62/62検出。独自旧raw/row/LSE未達は承認済み保留、本家必須oracle/semantic/overflow/strict/diagnosticを緩めない。

- native FP64全row/column/key block oracle（H256、L17/129）、normal/strict/diagnostic、W8/W16、FP32/BF16 input、row_mod/ranges/row offset、gate/SwiGLU/bias、48pair RoPE/packed QKV、2block sequence。
- 実Ref2VA block0/24/49、L17/30801。全output finite、長L24query×56head×全key、projection全K/column。全5局所gateをassertし、rawAttention downstream差は別記。実0→1短列、eager/capture/replay bit-exact。
- source/version/generation/backend/metadata/qknorm/tablealias/trace容量・alias拒否、fatal/warning sticky/reset、strict poison、capture中prepare、hot-swap owner再構築、shape17→129→17。
- 小budget cap、postallocation constructor失敗、queued work後bad_alloc unwind、fragments/retry、warm free delta0。同じRingのcancel後FIFO再利用、consumerに64MiB作業を持たせたwrapでpremature reuseを顕在化。
- 実50compressed weight schedule、resident50/47/40/39/0、1/2slot、pageable/pinned/bounded128MiB staging、margin0.5/1/2GiB、24/12GiB cap。firstrow16column/fullK perblockをresident/反復間bit比較し、公開値はdigestのみ。別途CUPTI copy/kernelを測定。
- 新16mutation: backend、row_mod、gate offset、norm二重、RoPE省略/二重、QKV stride、scale restore、arena不足、ring reuse、graph stale、fatal overwrite、generation、trace bounds/alias、metadata。LoRAは未対応としてmetadata/feature早期拒否を検査し、対応済みとは称さない。
- Python6は局所不合格/短列不合格/未検証shape上書き/空DMA/不完全schedule/stream identityを拒否、固定投影と未実装fallback費用分離、モデル再計算、sample値の非公開を検査する。

Volta ASan/UBSan/LSan6/6、memcheck5実行0errors、racecheck/synccheck8/8（0skip/0hazards）、sm70 SASS44entries/0spills、memory repeat2はblock/実staging双方0VRAMleak/orphan。新しい共有可変host state/worker threadは追加しておらず、TSan追加対象なし。既存modern full build/CPUはPass、strict spillは旧hot4件Fail・新増分0を保持する。style/perf strictとdiff checkを通す。

公式Sage実kernel/modern golden、sm86/89/120実GPU、Windows、full-model graph CFG1/2、canonical生成/同品質Comfy比較はNot run。理由は対応実機・fullsampler接続が無いこと。数学比較を公式合格に置換せず、3A/3Bでの最小残作業は[実装計画](implementation-plan.md)。以下は過去段階の試験計画。

## Phase 2C.3 — scale/head の検証

[報告](phase-2c.3-report.md)、[安全性manifest](benchmarks/phase-2c.3-safety.json)。既存CPU54/Volta5/Python75/mutation32を出発点とし、以下を追加する。

- 同一実9件、全出力finite scan、従来20,169 query/head rows×全keyの独立raw/prepared FP64 oracle。Vだけ/Qだけ/Kだけ/組合せ、実packed half/exponentを使用し、旧不合格は保持する。
- B2/H4、Q/K別・同head・V-only、tail query128/key256、異なる正負V exponent。全row flag配列を直接検査する。
- 同じCUDA graphでhead選択/scaleが変わり消失する入力とfatal→成功→fatal。scratch/output/LSEをpoisonしてreset/recoveryを検証する。
- 二つのfull leaf直後・semantic直前のoutput/LSEをsnapshotし、head所有者を確認する。後続semanticが誤full書込みを隠すmutationも検出する。
- 旧P-halfだけが失敗するexact変換fixture、normal/diagnostic bit一致、strict64/warning64、診断trigger reset。
- scale無視、batch誤mapping、K無視、V復元漏れ、Vでsemantic選択、output/LSE二重store、flags/診断trigger reset漏れ、any-QK/any-V summary欠落、full/mixed summary条件の追加14mutation。
- 公開trajectory全8×50のbounded統計。text refinerを対象外にする回帰、1024-row chunkを越えたtail outlier、Sage量子化のsign-half-away/full-block/zero/tailをCPUで確認する。

ASan/UBSan/LSan、memcheck、racecheck/synccheck、sm70 SASS/spill、2回memory profile、modern build/CPU、style/perfを実行する。modernの既存4 hot spillを新規退行と混同しない。新しいhost共有可変stateはなくTSan追加対象はない。full-model graph CFG1/2、sm86/sm89 canonical A/B、Windows、公式golden、Phase3生成品質は未実施なら別gateとして残す。

## Phase 2B改 — production API、容量とadmission

[報告](phase-2b-rework-report.md)のgate表と[manifest](benchmarks/phase-2b-rework-manifest.json)を正とする。新しい `volta_a16` は全出力FP64小shape、H256、W16 K tail、FP32/BF16両入力と両出力、tiny/±200000、nonfinite/wide range、不正scale、alias/scratch/version/generation/device/stream、graph poison/replay、allocation境界注入・再実行・shape往復・owned fragmentation・event完了を対象とする。A16 mutationは実production objectを置換して同じC++ testで検出する。

Attention scratch再利用後も変換済みQ/K全channelとpacked/最終output、LSE、admission、graphの旧oracleを維持する。新規公開fixtureのblock0/24/49×step0/3/7を取得し、head0 first17query×全keyを実component APIで検査する。これは外部モデルactivationの部分検証であり、telaの全head/全step品質や通過率ではない。

比較harnessもcapacity管理の対象とする。case終了後のlive allocation差を0で検査し、finite scanはbounded chunkを使う。初回reference cuBLAS workspaceは明示warmし、allocator reservedとlive tensorを混同しない。失敗した測定のログ/hashは保持し、未合格候補の速度をParetoへ入れない。fullモデルのOOM安全性、driver context破損からの回復、sm86/89 canonical、Windowsは残gate。

## Phase 2C.1 — 実行済みgate

詳細は[報告](phase-2c.1-report.md)と[manifest](benchmarks/phase-2c.1-build.json)。実APIのsmall/tail/128/512/1024、D64/72/128/Dv、B2、GQA、packed/interleaved/BHLD、top-left offset、full segments/multiple BF16 prefix、weights/lengths/empty/LSEを検証した。

raw/prepared FP64を分け、全staged Q/K channel・padding・epsilon・RoPE suffixを確認する。output/LSEだけでなく、BF16 RNE、異常statusとNaN poison、scratch/output/LSE/status poison後のgraph3 replay、失敗→成功のdevice metadata更新も検証する。長Lは全出力finite＋層別query×全K×全headのFP64であり、全出力FP64ではない。

相殺/underflow/非finite/transform overflow/FP32 overflow/BF16 cast overflowを別ケースとし、admissionはrisk guardであって普遍的なFP64精度証明とはしない。14 semantic/prepare mutationと旧leaf3 mutationを検出。Release CTest4、modern CPU54、Python44+6、ASan/UBSan/LSan、memcheck/racecheck/synccheck、strict spill、memory repeat2を実行した。

full model graph/CFG1・2、sm86/89 canonical A/B、Windows、real activation admission率はNot run。新しいshared host cache/thread stateは追加しておらず、新規TSan5× proofとは称さない。短Lの専用最適化/他backend優位はgateにしない。

## Phase 2Cの試験範囲（2026-12-10 JST）

[2C報告](phase-2c-report.md)、[最終比較](benchmarks/phase-2c-native32.json)、[gate manifest](benchmarks/phase-2c-build.json)を参照。

native APIはfull D128/MHAの12ケースで全出力FP64、B1/2、rectangular/tail、direct/pack/unpack、非default scale、alias/stride/span overflow/dim/GQA/scale/LSE/scratch不正を検査する。Graphはpoison後3replayでbit-exact、scale/LSE/graphの実mutationを検出する。3 sanitizer、strict sm70 spill、2回memory profileはこの範囲のgate。通常CPU54/54、先行fork11/11、Python38/38＋Torch policy/scan6/6を確認する。

実日常L30801/34457/31222/34878とL75626、H56/D128は全出力finite＋3query×全K×全head FP64/LSE。短L128/512/1024は全query oracle。BHLD/BLHD/QKV-stridedとLSE付きの比較、2round交互測定を行う。small dim64/72、GQA、square causalはC0外部候補の別系列であり、新native leafの合格に含めない。

**未完了:** native raw FP32/BF16 prepareの±200000/1e30/微小値/相殺/NaN/Infとscale復元、causal/GQA/他dim/別Dv、segments/prefix/weighted/all-masked。full model CUDA Graph CFG1/2、sm86/89 canonical A/B、Windows、real activation/品質もNot run。モデルはFP32 fallback率と使用可能VRAMを感度として置くが、fallback allocator fitを合格としない。

## Phase 2B.5の比較gate

[台帳](prior-art.md)、[報告](phase-2b.5-report.md)、[実測](benchmarks/phase-2b.5-comparison.json)を参照。外部原版と独立prototypeを同一sweetで比較し、source/license/入力hashと測定境界を固定する。比較済みのleafはfull engine品質合格を意味しない。

- W8A16は元基底weight-only FP64、回転基底FP64、実W8A8整数dot＋FP32 scale/bias＋BF16 RNEを別軸で検証する。全gain・全M/tail・全出力finiteとsample全Kを確認し、subnormal・ゼロ近傍のlossを相対L2で隠さない。
- normはoverflow、epsilon、zero variance、subnormal、定数row、NaN/Inf隔離を独立FP64で確認する。先行RMSNormのsubnormal失敗と修正版の成功を残す。Q/K・V共通scaleとshard mergeの成立条件を別gateとする。
- Denseは同一全head QKVでBHLD/BLHD/QKV-strided、FP16/FP32 output、copy-only/prepare込みを分ける。WMMAはoutputとLSEの両方を合否へ含め、reference NaN/+Infも拒否する。all-maskedはoutput=0/LSE=-Inf。比較用PyTorch SDPAはLSE非公開のためoutputのみを直接検証し、将来の独立CUTLASS leafはLSEも検査する。
- 新prototypeを小shapeでmemcheck/racecheck/synccheck、sm70 SASS/spills、2回memory profileへ通す。CPU policyは全NaN/部分Inf/非有限reference、LSE corruption、極小値、sample strataを回帰試験にする。実C ABIの無効寸法/epsilon/H256拒否とcleanupもlaunch前に検証する。
- 性能モデルはmatched shapeだけ実測を使い、scope違い、未合格・重複・非有限時間、stage二重計上、容量超過、品質未確認speedupを拒否する。旧入力/結果を上書きしない。

Phase 2C以降は上記に全契約・graph・real activation/canonical・sm86/89無劣化を加える。今回未実施のWindows/full model/dual-GPU品質gateを成功扱いしない。

対象コード: **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**。Phase2以降の計画であり、以下のGPU試験をPhase1で実施したという意味ではない。開発用ツールチェーンは **CUDA12.9 + GCC14**。同日後続の環境構築時に実施した検証は末尾に記録する。実機はsweetのV100、既存GPU回帰は別途sm86/sm89を使う。

## Phase 2Aで追加した検証

[実測報告](phase-2a-report.md)と[manifest/再現手順](benchmarks/README.md)を参照。小shape→production shape、固定許容差、FP64/INT32 reference、mask/all-masked/tail、抽出query×全K、CUDA event/wallの双方を独立probeで記録する。ComfyUIは新規の公開可能なboat fixtureと別instanceのみ。私的workflow、履歴、出力は使わない。

性能計算のoptional `workloads.*.measurements`にshapeが一致する実測を直接反映する一般試験を追加した。旧Phase 1.5入力のJSON出力完全一致、19 unit tests、測定Attention秒数を2倍に壊すmutationでの失敗を確認した。既存CPU suiteは53/53、0 skip。

standalone合格はT01の全体合格、productionの精度合格、品質同等の確認を意味しない。INT8長Kの一括dot、FP16値域、GQA/prefix/segments/weighted keys、graph/eager parity、全allocator、sanitizer/racecheck、sm86/89 canonical A/Bは後続の必須gate。今回実行した項目と未実行を報告書のgate表で分ける。

## Phase 1.5の計算検証と性能モデル更新

[初期性能モデル](performance-model.md)は `58278c2` を解析し、推論ソース変更・新規render・microbenchmarkなしで作成した。[計算tool](../../scripts/volta/performance_model.py)と[入力例](../../scripts/volta/example-input.json)は標準ライブラリのみを使い、[計算テスト](../../scripts/volta/test_performance_model.py)で非正方GEMM、Q/K独立Attention、frame/token、CFG/refiner、cast/chunk traffic、overlap、単位、VRAM、baseline/provenance、不正入力を確認する。この合格はT01〜等のsm70 hardware gateと分ける。

```bash
python3 scripts/volta/test_performance_model.py
python3 scripts/volta/performance_model.py --sensitivity > /tmp/volta-model.json
```

| 更新段階 | 既存ID / 試験との対応 | 次に固定・測定するもの |
|---|---|---|
| Phase 2A | P2-01/02前半、T01 | 承認fixtureと同条件ComfyUI stage別baseline、FP16 TC/cast/HBM/PCIe、既存Volta Attention、VMM/SMEM。詳細shape・warmup・反復・精度判定は[測定仕様](performance-model.md#phase-2a測定仕様) |
| Phase 2B /2C | P2-03/04、T02〜05 | production GEMM/Attentionの数値oracle・実効性能・workspace |
| Phase 2D | P2-05、memory/graph gate | fusion、変換、ring、scratch、overlapの統合コスト |
| Phase 3A | P3-01/04の一部、T06〜08 | 固定conditioning/latentでDiT単体・全step |
| Phase 3B | P3-02/03/04残り、VAE/end-to-end gate | encode・TE・VAE・LoRA込み品質と全体時間 |

各測定のsource/fixture hash・条件・誤差・時間を保存し、入力の`kind/source`と性能レポートの更新履歴に反映する。元予測と測定の差を記録し、全体2倍と500〜600秒を別軸で再判定する。日常640×1152/141fと高負荷768×1376/243fは分析用shapeであり、既存canonicalを改変したrenderは行わない。一致する実行fixtureの追加承認を得るまでは欠測として扱う。

## 再現manifestと数値判定

各試験はsource SHA、build/compiler/Toolkit/library、driver、GPU名/CC/VRAM、clock/power/ECC、実行コマンド、モデル/LoRA/tokenizer/fixtureのrevisionとhash、dtype/backend/fusion、residency/ring、cache/graph状態を記録する。renderではpromptの**byte列**、ref/audio、seed、Sampler、sigma/knots、CFG、shift、解像度、frame数/fps、audio mode、decode/出力codecも固定する。model hashは既存ファイルをreadonlyで求め、元ファイルを書き換えない。

数値比較は本物のproduction entryを呼び、oracleは `native/tests/` に置く。CPU FP64 direct dot/softmax、GPU FP32 library baseline、現行quantized INT32 dotの意味を比較する。zeroに近い出力はabsolute error、それ以外はrel_l2/cosine/max/p99等で見る。全tensorでNaN/Inf数、min/max/RMS/amax/非零率を記録する。規定のないtoleranceを後から合格するまで広げない。

**許容差の固定手順:** 最適化前に同じ入力のFP64/FP32基準と量子化・BF16丸めによる誤差を測り、production shapeごとの数値barをfixture/結果表へ固定する。その後compat backendを評価する。Phase1ではoracleを実測していないため、根拠のない`1e-2`等を最終合格値として宣言しない。bar未確定は未合格と扱う。ゼロ入力・完全表現可能な小整数の基礎例、algebraic/tiling同値変更、同一deviceのresident/streamed同一演算、eager/graphは該当範囲でbit-exactを要求する。異なるGPU/異なる精度の全推論へbit-exactを要求しない。

新しい回帰testは修正を意図的に戻すmutationで一度失敗を確認する。CPUでGPU数式を再実装しただけのtestや、完走/exit0だけの判定を合格条件にしない。

## 段階別の検証

「既存」は現在のCMake登録名、「提案」は新backend実装時に追加するtest名。Phase 1ではnative testソースを追加していない。Phase 1.5の独立計算テストは上節を参照。

| Gate | 実コードと既存test | 追加する一般試験・合格証拠 |
|---|---|---|
| T01 toolchain/build | [native/CMakeLists.txt:1](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/CMakeLists.txt#L1)、[同:14](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/CMakeLists.txt#L14)、`gpu_read`、`gpu_pick`、doctor | 提案`volta_device`。sm70 SASS、C++20、FP16 TC/FP32 acc、SMEM上限、VMM小map/read/write/release、device所有、合法backend選択。FP8/FP4/Spark未対応はload前エラー |
| T02 INT8 schema/dequant | `core_safetensors`、`model_linears`、`kernels_linear_int8`、`native/tests/int8_oracle.h` | 提案`volta_convrot`。group256の基底vectors、複数group、q/scale→逆ConvRot、row scale極小/極大/zero、tail row、壊れたshape/metadata/truncated shard。回転を抜くmutationで失敗 |
| T03 A16 GEMM | `kernels_linear_bf16`、`kernels_linear_int8`、`nn_primitives` | 提案`volta_gemm`。下表production shape、M小/大/tail、I8 code→half dot→F32 scale/bias→BF16、原基底復元案との区別、F32 baseline。fused/unfused/gate/SwiGLU/direct Qwen callも全入口。wrong dispatch mutation検出 |
| T04 range bridge | `kernels_norm`、`kernels_linear_norm`、LoRA tests | 提案`volta_range`。0、subnormal付近、±65504、±65520、±200000、異符号相殺、wide-scale、非有限入力、underflow。scale復元、bias/gate/residual/LoRA後のfiniteとFP32基準。clampによる見かけの成功は禁止 |
| T05 Attention | `kernels_flash`、`kernels_attn_oracle`、`kernels_attn_quad_overflow`、`vae_dec_attn` | 提案`volta_attention`。QK/PV/softmax FP64 oracle、full/causal/GQA、padding/segment/weighted keys/prefix/kv_out、all masked/empty/tail、不正dims。N² allocationがないこととpeak bounds。mask/normalization/scale mutation検出 |
| T06 Qwen | `text_encoder_kernels`、`text_encoder_layer`、`text_encoder_bf16_parity`、`text_encoder_encode`、`text_encoder_vision`、`qwen3vl_prefix_hotswap` | uncached promptの各layerと最終states、tokenization/tags/keep、INT8/必要なBF16投影、prefix on/off/切替、vision full Attention。blob cache hitだけで検証しない |
| T07 refiner/DiT step | `model_block`、`model_sampler`、`model_load`、`model_cuda_graph` | 提案`volta_model_step`。refiner→埋込み→全50blocks→head、block毎amax/NaN/Inf、CFG1/2。resident/streamed/linear2slot、初期sigma/末尾sigma、video/audio同時。単一blockだけで全DiT成功としない |
| T08 denoise | `model_sampler`、`model_reuse`、`engine_render` | 全schedule、deterministic/stochastic履歴、step noise、negative CFG、mask、cancel/retry。step毎latent誤差と品質を追う。render直後だけのNaN検査では中間overflowを見逃す |
| T09 VAE | `kernels_conv_prepare`、`kernels_conv_convolve`、`vae_encode`、`vae_decode`、`vae_image_decode`、`audio_vae_encode` / `audio_vae_decode` | Video encoder FP16 conv、decoder INT8互換、Audio FP32、Image attention。temporal padding、部分tile/境界seam、encode/decode shapes、RGB/PCM有限、DC/clip/RMS/silence、tile変更oracle |
| T10 full pipeline | `engine_render`、`engine_media` | 下記canonicalのexact入力でT2V/I2V/Ref2VAを順次検証。RGBフレームの黒一色/飽和/フリーズ、音声の無音/clip/同期、ffprobeのfps/duration/streamを確認 |
| T11 low memory/lifecycle | `core_heap*`、`core_ring`、`ring_dual_lease`、`heap_fold_spill_under_cgroup`、`model_weight_backing`、`branch_heap_lifecycle`、`concurrency` | roomy→tight→roomy、park→restore、pin失敗、read error/truncated cache、concurrent writers/reload、例外/cancel unwind、NVMe disk full。元checkpoint不変、FIFO lifetime、VRAM leak0、warm writesなし |
| T12 modern regression | sm86+sm89の既存cpu/l0/l1/goldenとcanonical A/B | policy既定値・現行kernel選択・eager/graph bit-exact、PSNR/SSIM/visual、time/VRAM/RAM regression。Windows CPU/buildも維持。V100だけの成功でPR可としない |

追加のhost契約試験として提案`volta_gemm_contract`を設ける。M=0と不正/負dims、nonempty null pointer、16B不整列、input/output/scratch overlap・alias、不正strideを実production入口で検査する。契約上のemptyは無アクセスno-op、それ以外はlaunch前に明示host errorとし、出力/周辺canaryが不変であることを確認する。vectorized loadや`__restrict__`の前提違反も数値試験とは別に検出する。

### Production GEMM shapes

DiT標準dimsは [native/src/models/h3/config.h:7](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/config.h#L7)、[native/src/models/h3/dit.cpp:41](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L41)から算出する。QKV `[N,K]=[21504,5376]`、out `[5376,7168]`、fc1 `[28672,5376]`、fc2 `[5376,14336]`。Mは小batch、quant group/tileの直前直後、canonical requestの**実際のrows**を測定して使う。Qwen/vision/VAEは各checkpointとconfig由来の実寸法を追加する。toy shapeだけでspills/perfを評価しない。

INT8→FP16 code案では±127がhalfに収まる事実だけで数値同等としない。長いKでINT32 exact dotとFP32 accumulationの丸め差、scale/bias/output packing、zero/tail、gateと次層quantを確認する。raw BF16 bridgeには別途dynamic scaling/FP32 pathのoracleが必要。

### Attentionのメモリgate

概算N=16384、H=56、FP16 score全保存なら `H*N*N*2` = **28GiB**（1 sample、softmax/出力等を除く）。このNはメモリ説明用のtensor shapeであり、新しいrender fixtureではない。長sequenceはすぐ32GiBを超えるため、tile score/FP32 online m,l,outputでbounded workspaceを要求する。

head_dim128に加えQwen GQA/vision/VAEの実shapeを網羅する。partial warp、非連続stride、prefix付きcausal、空segment、negative/zero key weightの契約を確認。Flash APIのnorm/RoPE/segments/prefix/key_bias/kv_outを省略して通る小testを完成扱いしない。unsupported contractは明示エラー、production callerを無言で違う計算へ落とさない。

## Canonical fixtureと生成gate

renderのprompt/ref/seed/解像度は **[docs/calibration/canonical_scenes.md:1](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/docs/calibration/canonical_scenes.md#L1)から完全一致で使用**する。ここでは新しいpromptや縮小解像度を発明しない。最小負荷の調査はkernel/layer/固定latentの試験で行い、renderは既存sceneのまま実施する。

| 対象 | 既存canonical指定 | 実行時の注意 |
|---|---|---|
| Ref2VA / speech / quant | Scene4 Cara Bed Whisper、`cara-face.png`、`736x1312`、73frames、audio generate、seed42、`04_cara_bed_whisper_ugc.txt` | 六sectionと(S1)/`<d>[English] ...</d>`をそのまま。LoRA/knots/stepsは選んだcanonical variantを固定。flat/overcast daylightとdeep focusも保持 |
| I2V | Scene3 La Dama Milan Café、`dama_4mp_milan_cafe.png:736x1024`、736×1024、73frames、audio generate、seed1494、`03_dama_milan_cafe_i2v.txt` | first-frame入力でI2V経路を確認。既存sceneのpromptを書き換えず、UGC speech専用のScene4と条件を混ぜない |
| Ref2VA guide | Scene1 `2 · crush`、`dama_sheet_final.png:0.92mp`、`guide-crush-3s.mp4`、0.92mp、73frames、audio forced、seed1489、`01_dama_crush_ref2va.txt` | guide、Qwen vision、Video/Audio encoder、forced PCM、canonical Pika/knotsを確認。Spark onはVolta未対応ならcompute差を明示しDenseへ揃えて比較 |
| 純T2V動画 | 現registryに完全指定の純T2V video fixtureを確認できない | **未準備gate**。I2Vからrefを外してT2V fixtureと称しない。承認済みcanonicalへ追加入力を固定してから実行 |
| 約0.7MP / 6秒の最終目標 | 現registryにこの組合せの完全指定fixtureを確認できない | resolution/frame/seed/promptを勝手に作らず、fixture登録後に500–600秒目標を評価。73frameの数値を6秒へ外挿しない |

モデル/LoRA/steps/knots/CFGはsceneの複数variantを混ぜず、選んだ一つをmanifestに全て展開する。既定showcase quantは `--quant dit=int8 --quant text=int8` を明示し、既存disk上のINT4自動選択を避ける。Volta互換backendの計算設定と、保存形式INT8は分けて記録する。Spark/graphs/cache offはcompute制御として明示し、Comfy比較でも同じDense意味に揃える。

Phase1では重み・canonical画像/動画・promptファイルの新規ダウンロードも生成もしていない。後続は既存ローカルモデル/承認済みcanonical assetを使い、私的outputをfixture探索に利用しない。canonicalに明記がないSampler等の条件は将来の試験開始時に合意・固定し、既定値任せの結果を比較表へ混ぜない。

## Sanitizer・memory・graphの実施方法

repo-localの基礎gate（buildはsweet。以下は**後続フェーズのコマンド例**）:

```bash
source ~/.config/tela/env.sh
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 scripts/check_spills.py build-volta --strict-hot
bash scripts/racecheck.sh build-volta
COMFYUI_MODELS=off ctest --test-dir build-volta --output-on-failure -L cpu
ctest --test-dir build-volta --output-on-failure -L l0
ctest --test-dir build-volta --output-on-failure -R 'model_sampler|model_cuda_graph|kernels_attn_oracle|kernels_attn_dense|kernels_attn_spark|kernels_conv_convolve'
```

[native/CMakeLists.txt:481](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/CMakeLists.txt#L481) `h3_add_test`は77をskipとして登録する。**0 failuresだけでは0 skipsを意味しない**。CTest出力/Testing XMLで実行数とskipを確認する。cpu suiteは0-skip、sm70必須testsも0-skip。modern-only GPU testsは事前support表で分離して対象外数を明記し、sm70の代替testを必ず実行する。

重要な登録の罠として、`kernels_attn_dense` / `kernels_attn_spark` / `kernels_conv_convolve`はソースがtests/l0でも登録labelは**l1**、`kernels_attn_oracle`は**golden**（[native/CMakeLists.txt:575](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/CMakeLists.txt#L575)以降）。`-L l0`だけでAttention/conv検証済みとしない。上記regexのSparkはsm70で未対応なら明示対象外、Dense互換の追加testで実演算を検証する。

[scripts/racecheck.sh:61](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/scripts/racecheck.sh#L61)以降も固定test集合を持ち、未実装modern kernelのskipを許す。新しいVolta multi-warp kernelsと必要testsを登録/選別し、各required kernelのmemcheck/racecheck/synccheckが実際に実行された証拠を残す。単にscript exit0を根拠にしない。production shapesで`check_spills.py --strict-hot`のhot spills0を確認する。

CPUはASan/UBSan、streaming/cache/worker/shared policyを変更する場合は `native/tests/cpu/concurrency.cpp`へ8–16 threadsの実コードstressを追加し、`TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1`で5回連続0 reports。同期にはbarrier/atomic/condition variableを使い、sleepでraceの有無を決めない。GPU resourceはteardown完了後に同一deviceのfree VRAM delta0を確認し、contextやlibrary初期化は測定前に揃える。

`profile_mem.py`は承認済みcanonical commandを引数にして、`--repeat 2`、`--warm-max-write-mb`、`--ram-cap`を用いる。cap値と許容warm writesはfixtureの既知cold setup/出力書込みから事前固定する。host peak/page faults/pinned peak/NVMe read/write/VRAMを記録。低RAM cgroupではswapを無効化し、元checkpointのhashが変わらないことを確認する。warm outputの動画書込みと、予期しないweight/cache再生成を分ける。

GEMM/SwiGLU/Attention/reduction変更は`test_model_cuda_graph`、CFG1/2、同deviceでeager/capturedの`max_abs_diff==0`。shape/backend/dtype/weights/LoRA/residency/pointer変更でcache無効化を確認する。初期eager検証に合格しても、最終kernel PRのgraph gateを省略しない。

## 性能と品質の比較

sweetのV100上でComfyUIとtelaを**同じtask・同じモデル・同じ入力・同じSampler schedule・同じ精度意味・同じcache状態**に揃える。V100と3090、DenseとSpark、INT8とINT4、new promptとcached promptを同じspeedup棒に混ぜない。現行ComfyUI SHAはREADMEの値を初期記録とし、実測時に再取得する。新しいPyTorchへの差替は行わず、必要なら別途隔離して比較する。

| 計測項目 | 境界・方法 |
|---|---|
| load/configure | process開始→engine ready。cold file/pagecacheとwarmを別集計。cacheを捨てるためsystem全体drop_cachesは無断実行しない |
| Text Encoder / input encode | uncached prompt、vision/Video/Audio encodeを区別。cached-hitも別行。persistent cacheを無効化/隔離して未対応pathを隠さない |
| DiT | refiner、各step、total。LoRA/fusion/chunking/residency、DMA、cast/dequantの内訳 |
| VAE | Video/Image decode、Audio decode、encodeを別。tiled shapeとseam設定も固定 |
| output | RGB/PCM→ffmpeg encode/mux、wall total。GPU-only timeと混ぜない |
| resource | peak VRAM/RSS/pinned、page faults、NVMe reads/writes、PCIe実効GB/s、power/clock/throttle |

`[tela:perf]`と`native/src/core/perf.*`の既存stage情報、CUDA events（GPU）、host monotonic clock（wall）、`scripts/profile_nsys.sh`を併用する。warmup後の複数runで中央値と範囲/ばらつきを示し、coldは独立実行として記録する。profilerあり/なしの時間を混ぜない。長いprofile時も既存ComfyUIのservice停止やdriver変更をしない。

品質は同一latentのcomponent誤差、各step latent、decoded RGBのPSNR/SSIM、visualとtemporal flicker/identity/lip-sync、音声のRMS/clip/同期・台詞の一致を併用する。出力codec差でPSNRを歪めないよう比較前RGB/PCMを使う。tensorの許容差を画像の見た目だけで緩めず、metricが良くても黒画像/無音/品質劣化を許さない。最終quality barは固定oracle/canonicalから事前登録する。

全体目標はComfyUI比2倍以上、約0.7MP/6秒を500–600秒以内、重大な品質劣化なし。比較fixture未準備・未実測の現時点では**達成可否未判断**。kernel単独TFLOPSや外部RTX2060/SXM2の報告から換算しない。

## Phase 1で実施した検証

- mandarin/sweetの対象SHA、branch、remotes、未コミット状態、sweetのGPU/OS/compiler/Toolkit配置候補/PyTorch build情報をreadonly確認した。
- 現在のloader→dispatch→kernel、Qwen/VAE、memory/Sampler境界をソースで追跡。公開Issue/PR/commit、NVIDIA仕様、既存fork/ライセンス、Hubメタデータを調査した。
- `python3 scripts/style_scan.py . --include-tests --strict`は終了コード0。今回production変更はなくrule scanの対象は限定的で、既存duplicate helpers/copy-pasteの参考表示を修正したという意味ではない。`python3 scripts/perf_lint.py --strict`も終了コード0、0 violations。
- 7成果物、Markdown local link/anchor、固定SHAソース参照のファイルと行番号、balanced fences、差分範囲を検証した。Simplicity / Maintainability / ExtensibilityとTest Rigorの独立した読取り監査を行い、I2V conditioning、出力view寿命、参照行、ISA追加、host契約試験の指摘を修正した。これらは文書・計画の確認である。
- Phase1の調査時点ではCUDA Toolkit/nvcc未発見のためsm70 compile/GPU tests、ctest、spills、racecheck、profile_mem、canonical render、Comfy比較は**未実施**。その後の環境構築時に実施した範囲は次節の通り。Phase1の文書検証を実機gateの合格と置き換えない。

## 環境構築後の検証（2026-12-09）

環境構築時のsource SHAは両台とも **`e3be1f60a0b2f0a281239a9def8def998f2d838f`**。CUDA12.9（nvcc 12.9.86）、GCC/G++14.3.0、CMake4.2.3、Ninja1.13.2、ccache4.12.3を使用した。Ubuntu26.04/glibc2.43向けCUDAヘッダー互換修正と環境変数は[README](README.md)を参照。

| 確認対象 | mandarin | sweet |
|---|---|---|
| tela CLI / CPU test targets | `build/`、Release、sm86向けビルド成功 | `build/`、Release、sm86向けビルド成功 |
| CPU suite | 53/53成功、0 skips（通常環境） | 53/53成功、0 skips（`COMFYUI_MODELS=off`） |
| C++20 CUDA kernel + cuBLASLt初期化probe | GTX 1050 Ti / sm61で成功 | V100 / sm70で成功 |
| probeのCompute Sanitizer memcheck | WSL/WDDM debugger interfaceに接続できず未完了 | 0 errors |

sweetの初回CPU suiteは `regressions_v0518` のみ失敗した。既存ComfyUIモデルの探索ログがdry-run subprocessのJSON出力に混ざるためで、テストコマンドにだけ `COMFYUI_MODELS=off` を指定して53件すべての成功を確認した。通常のモデル探索設定は維持する。

両台の `~/.local/state/tela-toolchain/` に `tela-configure.log`、`tela-build.log`、`tela-cpu-tests.log`、`smoke-test.log`、`smoke-memcheck.log` を保存した。sweetの修正条件でのCPU suiteは `tela-cpu-tests.isolated.log` に記録している。

以上はツールチェーンの確認であり、**tela本体のsm70対応、FP16 TC/cuBLASLt GEMM、VMM/SMEM probe、production形状の数値oracle、racecheck/synccheck、spills、profile_mem、canonical render、Comfy比較は未実施**。T01全体やPhase2→3のgateを通過したとは扱わない。
## Phase 2B実施結果の追記（2026-12-10 JST）

[Phase 2B報告](phase-2b-report.md)、[leaf manifest](benchmarks/phase-2b-leaf.json)、[数値契約](bf16-bridge.md)を追加した。sm70 foundationのCPU/GPU tests、V100全BF16 encodingの変換・identity、RNE境界、通常/広値域GEMM、INT8 K=1/127/1024/1025/6144/25600と主要production N/K・M30801/34457、tail、alias、短scratchを検証した。productionは全出力finite＋抽出3行×3列の全K oracleであり、全行列FP64 oracleではない。極端な相殺のabsolute差は報告に残す。

memcheck/racecheck/synccheck、sm70/89/120 spill検査、2回のメモリprofile、展開/RNE/整数合算のmutation proofを実施。modern CPU suiteとsm86 CLIを再buildした。full model、CUDA Graph CFG1/2、sm86/89実機canonical品質/性能、Windowsは今回未実施。foundation成功でこれらの後続gateを免除しない。Phase 1/2Aの旧試験記録・未合格gateは以下に保持する。

## Phase 2C.2 — policy分離と実native output

旧32 semantic/raw FP64 oracle、12 prepared leaf oracle、6 cancellation-risk fixture、range/metadata/prefix/mask/empty/LSE、旧mutationは削除しない。strictを明示して旧期待を保存し、normal/diagnosticのraw/prepared・scaled/unscaled oracle、warning-only成功、warning＋fatal、graphの失敗→成功→失敗/reset、非finite half復元、正負logit overflow、BF16 output overflowを追加する。既定normalでwarning buffer省略も試験する。

実Activationのbarは[数値契約](numeric-contract.md)に実測前に固定。旧9件の各status/poisonを厳密再現し、全56head・全長native finite scanとtext/audio/video・位置・wide range/outlier query×全keyのFP64参照を別coverageで記録する。prepared参照はnative scratchの実half/exponentをコピーする。原post Norm/RoPEへ再transformしない。

再現コマンド（sweet、固定external rootsとCUDA12.9/GCC14、共有lockを使用）:

```bash
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/capture_numeric.sh
LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 \
  flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_attention.py --output build-volta-numeric/results/attention-real.json
LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 \
  flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_performance.py --output build-volta-numeric/results/performance.json
python3 scripts/volta/mutation_component.py --build build-volta-numeric --policies
```

A16の実全行入力・全出力scanと層別全K oracle、sanitizer/memory/spills/build/CPU/Pythonの結果・正確な実行commandは[2C.2報告](phase-2c.2-report.md)と比較manifestを参照。upstream full-model graph CFG1/2、modern dual-GPU canonical/Windowsの未実施gateをcomponent graphへ読み替えない。
