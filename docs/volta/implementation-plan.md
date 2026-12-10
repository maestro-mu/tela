# Phase 2以降の実装計画

## Phase 3B.2とPR順序改訂（2026-12-11 JST）

依頼者は3B.1 toy boatの映像・音声を視聴/試聴し承認済み。[3B.2報告](phase-3b.2-report.md) / [native pipeline](native-pipeline.md)。raw textから通常CLI/C APIの全native T2VA coreを実装・実生成した。vision/prefix/Video encode/ref/LoRA/CFG2と公式・modern/Windows gateは未完で、全Phase完了/merge-readyとしない。

新順序は **Native TE/VAE＋全stage統合core → 初回Volta PR準備**。従来Phase4のW4A16/INT4とSpark全面移植を初回PRの前提から外し、それぞれ別PRとする。今回W4/Spark開発・upstream PR投稿に進まない。次段で限定T2VA PRかref対応込みかを確定し、必要adapterと必須gateを閉じる。既存W8/W16/Attentionを維持し、追加高速化やBlock49再設計で範囲を膨らませない。以下は旧ロードマップの履歴。


## Phase 3B.1 完了と次段判断（2026-12-11 JST）

[3B.1報告](phase-3b.1-report.md)。既存最終latentのhash・実VAE入口を確認し、同一ComfyUI VAEで両側動画/PCMと比較素材を作成した。Q1〜Q5 Pass。依頼者が動画・音声品質を確認するまでQ6は保留し、native TE/VAE/full pipelineは開始しない。視聴で十分なら現在のW8A16/Attentionを維持して次段を検討し、問題があればVAE入口を確認した上で同一inputの限定精度調査を提案する。latent relL2を減らすこと自体を実装目標にしない。

## Phase 3A 完了範囲と3B境界（2026-12-11 JST）

[3A報告](phase-3a-report.md)と[trajectory契約](dit-trajectory.md)を現行状態とする。以下の「3A未着手」は履歴。正しい同一Eros conditioning/initial latent/schedule、共有Slots/Workspace、2refiner・固定projection・全50block×8step・video/audio head・LCM、resident/streaming/graph接続を完了した。全step出力のbit一致、実reference比較、実dispatch/時間/peakをartifactへ保存した。

別承認の3Bでは、保持した同一fixtureの両latentを同条件decodeしVideo15.75%/Audio12.16% relL2差の品質影響を優先評価する。precision差の分離、native TE/VAE/通常full-model接続、LoRA/CFG2、modern/Windows hardware gatesを残す。3Bは未着手。旧独自bar保留と本家必須gateは維持し、同品質速度目標は未認定。W4/Spark/上流PRも未着手。

## Phase 2D 完了範囲と3A前の残gate（2026-12-10 JST）

[報告](phase-2d-report.md)、[build/caller](backend-integration.md)、[memory](memory-performance.md)。限定 `h3_volta_dit` の実caller、FP32 state、中央policy、実重み代表block/0→1短列、全50圧縮重みRing schedule、graph/status/lifetime/recoveryを追加した。`model=false`、通常 full engine/CLI は未対応。Phase2C.3独自bar保留は承認済み。以下の過去の2D未着手表記は履歴である。

**3A以降は未着手。次の手順は承認後に実施する計画であり、今回の実行記録ではない。**

1. 同じ公開Ref2VA SHAをread-onlyで使用し、[canonical_scenes.md](../calibration/canonical_scenes.md)からscene/ref/prompt/seed/resolutionをそのまま選ぶ。canonicalで必要なLoRAを勝手に外さない。未対応LoRAが必須ならその構成を拒否したままadapter gateを閉じる。
2. 最小の固定conditioning/latent runnerを通常のH3 loader/embedding/modulation/positionに接続する。同一checkpointの正しいblock0入力、curve/modality/position、conditioning/latentを取得し、既存Eros正規化inputをresidualと見なすfixtureから置き換える。生tensorは専用build配下へ保存し、公開物はhash/shape/誤差のみ。
3. `dit_sampler.cpp::layout_dit_slots/prepare_dit_plan` の既存Slots/planにFP32 Hと共通一つのblock arenaを配線する。50個のowning Blockを並べてscratchを50倍確保しない。resident/Ring lease/versionをgraphの固定binding領域へ反映し、全50blockはeagerから開始する。
4. `dit.cpp` のembedding/final head/refiner、CFG1分岐と固定投影W16、schedulerの全step更新を接続する。CFG2/LoRA/window等は明示的に対応した後でfeature gateを解除。graph変更時はdrain→invalidate→replan→warm→recaptureし、`test_model_cuda_graph` の同意味論を維持する。
5. 固定入力・全50block/全step、正常/strict/diagnostic、同shape hot swap・residency変更、margin/host pin budgetの再測定を行う。実telaのhead dispatch頻度と下流誤差、500–600秒予算を更新する。TE/VAE、encode/decode、動画音声品質・同品質Comfy比較は3B承認後。

full link blockerはmodern Dense/Spark PTX（ldmatrix/cp.async/modern mma）、INT4/W4A8/fused epilogue、DWD、Qwen encoder/LM cache、image/video convolutionとFP16 attention、audio D256、通常full Model/samplerのBF16 Slots closure。stubでlink成功にしない。必要TUを一つずつtyped adapterへ接続し、[feature matrix](backend-integration.md)の拒否を維持する。

## Phase 2C.3 — 実 Activation の高速経路

[報告](phase-2c.3-report.md)、[scaling](attention-scaling.md)。V scaleとkernel選択を分離し、Q/K全rowのGPU head flagsでfull/semanticを選ぶ。Q/output再利用と既存strict診断を保持する。通常推論にfull FP32 fallbackや常時2/3 QK productを追加していない。

A1を単独で測定後、head選択とQ/K直接half候補を別variantで比較した。productionは既存row scaleを維持するhead分離を採用する。head共通温度、direct threshold変更、K側residual/限定FP32は追加の契約・品質gateが必要な候補として残す。

旧独自raw/row/LSE barの不合格は保存し、本家の評価式と同じ数学比較tierを別に提示する。正式な独自bar変更/保留は依頼者の承認事項。公式fixtureとPhase3の動画/音声品質を省略しない。**Phase 2Dは未着手であり、自動開始しない。** 詳細な移行推奨/残gateは2C.3報告とモデルに従う。

## Phase 2B改 — isolated production GEMMと容量・性能

[成果物](phase-2b-rework-report.md)と[memory契約](memory-performance.md)を追加した。A16 typed component、FP32 RMSNorm/epilogue、1行列snapshot、chunkとdirect FP32 output、staged-Q再利用を実装し、Prior Art FirstでFT fused decodeとPR235 K-tile scalingを評価した。選択目的は数値品質・容量・安全なlifetimeを満たす最短時間である。

2Dへの移行判断では実activationのAttention拒否を先に解決する。全nn/model接続、full DiT/TE/VAE、全scheduler/VRAM planner、Sparkは今回実装しない。次回のbinding/graph keyにはchunk/workspace/output precision/admission policyとsnapshot version/generation/address/device/streamを含め、source変更・shape/residency切替でgraphを無効化する。単一streamに制限したnon-owning契約を、既存Ctx/Arena/Ring/event leaseへ接続する。

TE/DiT/VAE stage最大と非同期overlap live set、fallback reserve、actual allocation probe、失敗時empty状態と再plan、連続動画のcancel→cleanup→再実行、host pinned/commit budget、50/50residentとstreaming、canonical/Windowsを2D/3で閉じる。既存vram option0優先を一般的な最速選択の証明にしない。重大なquality/容量/時間tradeoffは実測GiBと秒で提示し、全面統合の承認範囲を広げない。

## Phase 2C.1 — component完了と後続境界

[報告](phase-2c.1-report.md)を現在の進捗とする。C1 semantic/typed Prepare/admission/graph/sanitizer/実測lifetimeを閉じ、1Cat Q64/K128のprepared full長L leafを保持した。追加semanticsは同じprimitivesのQ64/K64 leafで扱い、短L高速化backendを増設しない。

L≤128の性能保留は承認により解除済み。機能/数値/安全性検証は必須のまま。APIはcaller-owned stream/scratch/statusを固定し、Ctxのmeasure/executeは同じcarve、全bufferはfinishまでlive。topology/addresses/precisionの変更には再plan・graph破棄が必要。

未接続のAudio D256、Image VAE FP16 adapter、KV cache writer/prepare_only、model graph/実activationは[interface](dense-attention-interface.md)の明示gateへ残す。model capability=false、modern既定値、C ABI/checkpointは維持した。GEMM再設計/Phase2D/3A/全model port/Sparkへ自動着手しない。

## Phase 2Cの到達点（2026-12-10 JST）

W8A16＋FP32内部状態を承認済みの主候補とする。[2C報告](phase-2c-report.md)と[境界](dense-attention-interface.md)が現在の状態。以下の2B.5「未承認」は履歴である。

- C0: peisuke FA2をsweetで隔離build/runし、WMMA/CUTLASS/1Cat H3を同一値・LSE・layoutで比較。最新source/権利と本家SOL基準を再確認。
- P2-04の最小leaf: optional prepared-half/full/D128/MHA/batch/stride/native FP32 output＋LSE。固定外部BSD header、shared carve、Graph/0-spill/sanitizer、load前のmodel拒否を維持。
- **P2-04/C1全体は未完了。** FP32/BF16 weighted norm→RoPE→range guard、scale復元、causal/GQA/D64/72/別Dv、prefix/segments/weighted/valid/all-maskedを次のgateに残す。現leafの成功を全Denseやfull modelの成功としない。
- GEMMの再設計、FasterTransformer型fused decode、PR235のwarp scaling、Phase2D/3Aは自動開始しない。旧FP32/INT64 referenceと旧モデル結果を保持。残C1の方式選択で先行より遅い方式を要する場合は、数値と根拠を示して承認を求める。

## Phase 2B.5による再選択（2026-12-10 JST、提案）

[Prior Art台帳](prior-art.md)と[比較報告](phase-2b.5-report.md)を以後の開始・方式決定gateにする。新しい依頼書もこのgate、固定SHA、同一sweetの性能/精度/容量/権利比較、未測定事項を参照する。以下のPhase 2Bの判断は履歴であり、最終演算方式の承認ではない。今回production変更と2C本実装は0。

1. 承認後の2CはSm70 Denseの短/長L比較を再確認し、WMMA/CUTLASS/Sm70 FA2からtyped half→FP32/BF16 leafを選ぶ。全mask/LSE/GQA/prefix/segments/weighted-key/scale復元を先にoracle化する。
2. 2B差分はW8A16＋FP32状態を主候補に再設計する。FasterTransformer型fused decodeもFP32出力/ConvRotの境界を揃えて比較し、materialized A16の採否を決める。旧整数・FP32 leafはreferenceとして残す。
3. 2Dはtyped Linear/Mlp/AdaNorm/Gate、QKV/V lifetime、既存VRAM/Ring/graphへ接続する。current row_mod、LoRA row offset/Kronecker、CFG/windowを保つ。Tensor/Ctx allocator、公的C ABI、checkpointを全面改造しない。
4. 3Aで固定実activation、50block全step、BF16/FP32状態、guard/FP32退避頻度と実費、音声/相殺を評価し、3Bで同条件E2E品質・2倍・500–600秒を判定する。Sparseはdense warmup、route/reblock/summary/exactを含む独立gateとする。

変更候補は `kernels/linear/compat.*`/既存Lt cache、`kernels/norm/`、`kernels/attn/compat.*`、`nn/{linear,mlp,norm}.*`、H3 DiT/graph/embed/window、`dit_sampler.cpp::layout_dit_slots` と既存 `vram::Option`。Qwen visionのFAST_TF32とLM prefix/GQA、各VAE dtypeは個別gateで、同時に一律変更しない。既存modern GPUの無劣化・canonical/graph gateを維持する。

## Phase 2Bの達成範囲（2026-12-10 JST）

[報告](phase-2b-report.md)を追加。優先順はsm70 foundation build/capability、BF16 storage→明示FP32演算、Attention境界、暫定INT8 leaf。P2-02は明示source集合のfoundation targetとして成立し、full engine/CLI buildは未合格。P2-03はstandalone probeからproduction leafへ進め、実機oracle・同形状測定・sanitizerを通した。BF16の極端な相殺は未解決、generic multiply/fusion/LoRA/direct caller統合も未実施。

次の推奨作業は、別途承認後のP2-04 Dense Attention。設計は[dense-attention-interface.md](dense-attention-interface.md)へ固定した。INT8の追加K探索や独自融合は今回行わず、精度と性能の最終方式、実activation分布、品質伝播を別議論のbacklogにした。Phase 2D/3への自動続行はしない。新しい条件付き見積もりは[Phase 2Bモデル](benchmarks/phase-2b-model.json)を参照。

## Phase 2Aによる更新（2026-12-10 JST）

[実測報告](phase-2a-report.md)、[実行手順とmanifest](benchmarks/README.md)、[Spark分析](spark-feasibility.md)を追加した。P2-01は独立probeの項目別gateとして評価し、P2-02のproduction target分離やpolicy追加は実施していない。下記の旧工数と全体gateは保持する。

次の承認単位は、メモリ効率Dense AttentionのSm70 leaf/layout境界と、BF16値域・INT8 code-dotの数値境界を先に固める案。GEMM単独TFLOP/sだけで全面移植へ進まない。長K一括FP16/FP32 GEMMの整数誤差、部分和による追加時間、全体500–600秒の条件は実測報告で判断する。SparkはDenseの結果と追加開発費用を踏まえて再審査し、自動的な必須条件にしない。

production `.cu`/CMake/dispatch/推論パイプラインへの接続、sm86/89回帰、全契約・品質検証は次Phaseの承認後。今回のstandalone sourceをproduction backend完成として取り込まない。

P2-02の必要箇所も開始SHAで再確認した。`native/CMakeLists.txt:14`の既定archは86/89/120、`:137`付近の`_h3_kernel_sources`はkernels配下を再帰収集し、別途family内kernelと`tela_w4a4`も構築する。将来のsm70 targetは許可したsourceを明示列挙し、modern-only ISAのTUをcompile対象へ混ぜない。`gpu/profile.h::Facts`と`profile.cpp::read`は既にCC/SM/L2/SMEM/VRAMを持つが、`supported(attn::Path)`はINT8経路をsm70で拒否しない。中央policyで合法なlinear/attentionの組合せと未対応機能のload前拒否を決める必要がある。各callerへ`if(sm70)`を散在させない。これらは設計確認で、CMake/policy自体の変更・sm70本体ビルドは未実施。

基準コード: **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**。本書は調査に基づく提案であり、実装を開始・承認済みとする仕様ではない。Phase1では推論コードを変更していない。工数はCUDA/C++に習熟した1名の実働人日、実機予約/権利確認待ちは含まない。

環境構築の追記（2026-12-09）: mandarin/sweetに **CUDA 12.9 + GCC 14** を導入済み。sm86向けCLI/CPU testsと各実GPUの小CUDA probeを確認した。以降はこのツールチェーンを基準とし、Volta backendの実装・実機gateは下記計画に従う。[導入結果](README.md)、[検証範囲](test-plan.md)

Phase 1.5の[性能モデル](performance-model.md)は初期案のdaily標準約799秒を示すが、同条件ComfyUI baselineは欠測。Phase 2Aの測定までを推奨し、Phase 2B以降の実装開始は別途承認とする。以下の既存作業IDと工数・oracle gateを保持しつつ、性能モデルを更新する段階を細分化する。

| 段階 | 既存ID | 性能モデル更新と判断gate |
|---|---|---|
| Phase 1.5 | 性能分析 | 式・仮定・3シナリオ・感度。測定値と推定値を入力でも区別 |
| Phase 2A | P2-01、P2-02前半 | 同条件ComfyUI、TC GEMM、cast、HBM/PCIe、Volta Attention、VMM/SMEM。数値oracleと実測効率で継続・2B/2C順序を再判断 |
| Phase 2B | P2-02残り、P2-03 | INT8互換GEMMのproduction shapeと誤差・scratch・時間 |
| Phase 2C | P2-04 | Attentionのshape/segment/mask別の誤差・workspace・時間 |
| Phase 2D | P2-05 | fusion/変換・ring・graph統合コストと実効overlap |
| Phase 3A | P3-01、P3-04のDiT部分 | 固定conditioning/latentの全50block・全step、予測と実測の差 |
| Phase 3B | P3-02、P3-03、P3-04残り | TE/VAE/LoRA/encode込み同等品質の全体時間、2倍と500〜600秒を判定 |

Attentionが初期モデルの最大律速なので、独立Volta Attention probeをPhase 2Aへ前倒しする。P2-03の接続完了まで性能確認を待たない。全体速度比1.2倍未満は方針の再検討、1.5〜2倍は追加最適化余地の審査、2倍以上は品質・絶対時間目標も含めて継続を判断する。自動的な続行・中止とはしない。各段階のmanifestを入力provenanceへ反映して再計算する。

## 基本方針

V100は新model familyではない。`gpu::Facts`を根拠に、保存形式と実行backend、Attention、fusion/feature可否を一つの明示policyから決定する。host各所へ`if(sm70)`を散在させず、device-only ISA guardとruntime dispatchを別々に成立させる。通常sm86/89/120経路の既定選択とhot kernelを維持し、互換kernelは独立したleaf/targetへ置く。

既存C ABIのbackend内部選択で足りる範囲はABI変更なし。storage Format::int8をFP16計算のためだけに別checkpoint形式へ変更しない。BF16 host/hidden storage、FP32 latent/residualを必要に応じ維持し、GEMM/Attention境界でrange-aware変換する。virtual backend frameworkや全モデルのtemplate化は不要。[docs/CODING_STYLE.md:147](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/docs/CODING_STYLE.md#L147)以降のRAII/measure/graph/determinismを採用条件とする。

## 依存関係

```mermaid
flowchart TD
    P1[Phase1 evidence / docs] --> P15[Phase1.5 performance model / decision]
    P15 --> T[Phase2A CUDA 12.9 + GCC 14 / baseline / device probes]
    T --> B[sm70 target + capability policy]
    B --> G[INT8 codes A16 GEMM + BF16 bridge]
    B --> A[bounded-memory Dense / causal Attention]
    G --> F[fusion policy / Ctx / graph keys]
    A --> F
    F --> Q[Qwen LM + refiner + one DiT step]
    Q --> V[Video decode + Audio FP32]
    V --> E[full denoise + canonical render]
    E --> I[Video encoder + Qwen vision + I2V / Ref2VA]
    I --> O[Phase4 INT4 / tile dequant / optimizations]
    O --> P5[Phase5 matched benchmark / modern GPU gates / upstream PR]
```

GEMMとAttentionの調査・実装は独立作業に分けられるが、pipeline integrationへ進む前に同じdtype/workspace契約へ揃える。未対応機能を一つずつ暗黙fallbackさせない。

## 作業パッケージ

| ID / Phase | 内容・変更候補 | 依存 / リスク | 完了証拠 / 概算 |
|---|---|---|---|
| P2-01 | 導入済みCUDA12.9/GCC14でsweetのFP16 TC/cuBLASLt GEMM/VMM/SMEM probe。配置とlibrary pathを記録 | nvcc/C++20、小CUDA kernel、cuBLASLt初期化、CPU53/53は確認済み。Ubuntu26.04/glibc2.43は公式組合せ外でCUDAヘッダー互換修正あり。GEMM/VMM等は未検証 | nvcc/version、compiler、sm70 SASS、small GEMMとVMM実行ログ。1–3日、環境調整で延長 |
| P2-02 | `native/CMakeLists.txt`のsm70 object/ソース集合、既存unsupported targetsの扱い。`gpu/profile.{h,cpp}`とlinear/attn enum等の必要最小追加 | P2-01。CLIだけ通してkernelが抜ける構成を完成扱いしない。mixed fatbinは後段で検証 | native sm70 targets compile/link、doctor、合法/非合法policy CPU test、verbose gencode。2–5日 |
| P2-03 | `kernels/linear/blas.*`再利用、専用compat .cuでINT8 code→half TC+F32 epilogue prototypeとBF16→FP32/range-aware半精度bridge | P2-02。INT32 dotとの差、ConvRot/scale/bias、非block BF16 projection、値域 | production shape・wide-range GEMM oracle、dequant比較、無alloc hot path。4–8日 |
| P2-04 | full/causal/GQA/segments/prefixを扱うcompat Attention。候補は既存Sm70 CUTLASS FMHAまたはtile GEMM+online-softmax、専用prepare/norm/RoPE adapter | P2-02。license/header依存、mask、layout、N² workspace、fragment。候補比較後に一方を選ぶ | scalar FP64/FP32 oracle、長sequence memory上限、mask/prefix/head shape。6–12日 |
| P2-05 | `nn/linear.*`、`nn/mlp.*`、direct callerのfusion policy、Ctx計測、WarmShapeKey/GraphKey。initial feature表とfail-fast | P2-03/04。gate/qnorm/SwiGLUがgeneric dispatchを迂回。silent旧kernel選択、cache衝突 | call reachability表、CPU policy tests、scratch bounds、sanitizer。3–5日 |
| P3-01 | `qwen3vl.cpp/weights`のINT8 GEMM direct callとBF16 path/Attention、Qwen vision FP32、H3 text refiner・投影を接続 | P2 gate。H3 profileとQwen WeightPrecisionは別、cached promptで未対応を隠せる | uncached LM出力、prefix on/off、refiner、全50block単step。4–8日 |
| P3-02 | `video_vae.cpp` decoder INT8/Attention、`audio_vae.cpp/codecs.cpp` FP32 math、Image VAE Flash adapter | P3-01。出力dtype flagとcompute方式の違い、VAE tile seam | video/audio decode oracleとcanonical latent比較、finite RGB/PCM。4–8日 |
| P3-03 | `video_vae_encode.cpp`→`conv/convolve.cu`のSm70 FP16 conv、Qwen vision input、I2V/Ref2VA layout | P3-01/02。FP16 encoderもSm80、conv padding/temporal/tile境界 | encode/decode roundtrip、first/last frame、static/video/audio refs。4–8日 |
| P3-04 | 全denoise、必要LoRA、initial supported matrix、docs/doctor表示。既存`:fold` scalar fallback/非融合branchを検証 | 各component oracle。canonicalのLoRAを無断で外さない。実機負荷・fixture不足 | canonical end-to-end、CFG1/2、streamed/resident parity、eager/graph gate。3–6日 |
| P4-01 | INT4 DiT/Qwen schema別decode→A16、SVD/Hadamard/smooth、tile dequant、scale-aware caching | Phase3完成。old-fork権利が未解決なら直接流用せず許可済み基盤を利用 | format別oracle、品質、traffic/VRAM実測。7–15日 |
| P4-02 | measured bottleneck順にDMA overlap、tile/SMEM/register調整、chunking/head groups、必要ならSpark/reuse | P4-01とprofile。FP8/FP4 native不可、Sparse routing/exact双方の再設計 | hot spills0、nsys、同shape/同条件A/B。5–15日。Spark本格移植は別見積り |
| P5-01 | Comfy matched benchmark、品質判定、sm86+89無劣化、Windows/modern build、upstream用最小PR分割とCLA/notices | 実機確保、canonical fixtures、third-party権利。PR投稿は今回行わない | 完全なmanifest/logs、lint/tests/hardware gates、review可能diff。5–10日 |

Phase2+3は概ね **31–63人日（約6–13週）** の幅で見込む。新規kernelをscratchから最適化し、環境・license・数値問題を解く場合は上振れる。既存Sm70演算の安全な再利用が成立すれば短縮余地がある。Phase4/5は上表の別工数で、500–600秒や2倍性能をこの見積りから保証しない。

## Phase 2 → Phase 3の判定基準

以下を**すべて**満たして初めてpipelineの正常動作確認へ進む。compileだけのPhase2で生成成功を宣言しない。

1. sweetのCUDA12.9/GCC14 toolchainでtelaのsm70 C++20ビルドが再現可能。nvcc、host compiler、library version、gencode、source SHAを記録し、cuobjdumpでsm70 SASSを確認する。既存の小probe成功だけでこのgateを通過扱いにしない。driver/ComfyUIに変更なし。
2. GPU認識・doctorとCPU policy testsがV100を正しく扱い、FP8/NVFP4/Spark/DWD等の未実装機能はmodel load前に明示拒否。sm86/89の既定選択は従来通り。
3. VMMが利用可能で小map/read/write/unmap/releaseが成功。利用不可ならallocator代替の範囲を再見積りしてgateを止める。単にV100という名称で利用可を仮定しない。
4. 必須GEMM（INT8 storage、BF16固定projectionのbridge）とbounded-memory Attentionが実機でoracle比較に合格。wide-range、tail/partial warp、不正shape、scale、mask/GQA/prefixを含める。許容差は[test-plan](test-plan.md)の事前oracle手順で固定。
5. 実装対象のqnorm/gate/SwiGLU/direct dispatchが互換policyへ到達し、測定scratchと実使用scratchが一致。production shapeでspills0、memcheck/racecheck/synccheckに実質skipなし。
6. CPU testsは0-skip。unsupported modern-only GPU testsは事前に対象外として分類し、必要なsm70 testsを`exit77`で通過扱いしない。modern build/既定policy比較も実施し、hardware無劣化gateはPR前に必須とする。

## 初期support範囲と拡張順

初期候補は標準H3、INT8 ConvRot storage、Dense exact互換計算、FP32 Audio VAE、通常Video VAE、eager。Qwen/refiner/必要projectionを含む。CUDA Graph、attention reuse/TeaCache、Spark、DWD、NVFP4/FP8、INT4、windowingの各機能は、同じpolicyで「対応済み」「明示的に非対応」を区別する。

既定preset [native/presets/default.txt:1](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/presets/default.txt#L1) はSparkをonにするため、V100で単に未指定のまま既存presetへ任せてはいけない。互換Denseを既定とする解決、または非対応設定の早期エラーを一箇所で行う。canonicalの入力prompt/ref/seed/解像度は維持し、compute設定の差はmanifestに記録する。canonical preset内のSparkやLoRAとの衝突も試験前に明示解決する。

LoRAは基準sceneに必要なため、Phase3の生成gate前に対応する。初期LoRAなしcomponent試験だけで最終生成gateを置き換えない。graphsを初期offにする場合もPR前の`test_model_cuda_graph` bit-exact gateを免除しない。新backendのgraph対応またはtestの適切な対応範囲を実装し、sm86+89では既存gateを維持する。

## リスクと未解決事項

| 項目 | 判断・次の実証 |
|---|---|
| FP16 range / 数値精度 | quantized-domain A16で避けられる箇所とBF16 projection/Attentionを分ける。±200k、scale復元、残差相殺、LoRAをoracle検証。安易なclampは禁止 |
| library実行可否 | cuBLASLt FP16→FP32の全production shape、strides、bias/workspaceを実測。unsupported shapeの別cuBLAS API導入要否を決める |
| workspace・residency | INT8全常駐が見込めてもQwen/VAE/activation込みでfitするとは限らない。FC1/FC2同時寿命、conversion scratch、32GiB budget、pin不足を測定 |
| external kernels | V100 forkはfoundation-onlyで旧base。現mainへ無条件cherry-pickしない。旧license/CLA権利未解決。PyTorch/CUTLASS候補も必要header集合とmask仕様未確定 |
| toolchain | CUDA12.9/GCC14導入済み。Ubuntu26.04 native userlandでヘッダー互換修正後のビルド・小CUDA probeを確認。公式OS検証対象外であり、FP16 TC/cuBLASLt production shape・VMM・SMEMのgateは未完了 |
| performance | PCIe3実効帯域、dequant/cast/attention、cold/warm loadを未測定。Comfy比2倍の達成可否は未判断 |
| canonical fixtures | 現registryに純T2V動画と約0.7MP/6秒の完全指定fixtureがない。勝手にScene3からrefを外す、frame数を変えることはしない。承認済みcanonical追加後にそのgateを実行 |
| hardware regression | sm86+sm89の実機枠はsweetにはない。現時点で合格扱いせず、PR前に確保。RunPodを無断起動しない |
| 分散境界 | Request保存は不完全、audio latent公開なし。今回は位置の特定までで、通信/protocol/RunPod設計は追加しない |

## upstreamへ向けた変更構成

調査文書はforkの `feature/volta-sm70` に保持する。将来はtoolchain/feature policy、GEMM、Attention、component integration、streaming、最適化の順に、各PR単独でbuild/test可能な単位へ分ける。中間段階はfoundation-onlyと明記し、CLI全体対応と称しない。

upstreamへ持ち込む前に最新mainへrebase/差分を再調査し、現代GPUの数値・性能回帰、Windows、House audits、third-party notices、CLA条件を満たす。調査docsを全てcherry-pickしない。Issue/PR投稿、第三者への連絡、費用の発生する実機利用は今回の作業範囲外である。

## Phase 2C.2 — 実Activationの数値受入れ

[依頼書](phase-2c.2-task.md)の範囲で、immutable Component planにnormal/strict/diagnosticを追加する。旧quality bit16/64の拒否fixtureはstrictに保存、diagnosticは別device warningへ返し、normalは品質上界診断を省く。実overflow・非finite・metadata/shape/alias/capacityの失敗は維持する。新しいGEMM方式、nn/model全面接続、scheduler、Sparkは追加しない。

公開Eros/ComfyUIの既存9captureをhash照合して再使用し、同じ公開toy-boat fixtureの専用processから全56head QKVと主要4投影の全K入力を追加採取する。実C++/CUDA APIの出力をraw/prepared独立FP64で分解し、旧strict拒否と通常出力誤差を別々に判定する。範囲・合否・残gateは[2C.2報告](phase-2c.2-report.md)、根拠は[数値契約](numeric-contract.md)を参照。

Phase2D以降の全面統合は未着手・別承認。Component合格をtela全trajectoryや動画・音声生成品質の合格に置き換えない。
