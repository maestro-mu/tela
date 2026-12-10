# Phase 2C.2 — 数値policy分離と実Activationの残精度gate

2026-12-10 JST。[作業依頼](phase-2c.2-task.md)。**過剰なruntime拒否を分離し、A16の実入力精度は合格した。一方、全56head Attentionの受入れN3は未達であり、Phase 2Dへの移行を推奨しない。** 不合格を閾値変更やadmission成功だけで合格にしていない。

1. **上流必須と独自条件:** upstreamのFP64/FP32 oracle、量子化・丸めbaseline、graph/quality gateを維持する。V変換絶対`.001`、relative narrow、QK/PV保守上界、A16 relative`.001`のruntime拒否はfork独自。[数値契約台帳](numeric-contract.md)に固定SHA・file:line・適用scope・公式/先行/独自を区別した。
2. **数値policy:** Attention RequestとA16 Planにnormal/strict/diagnosticを追加。旧strict拒否・poisonを保存し、diagnosticのquality bitは別device warnings、normalは品質上界診断を省く。非finite・実overflow・metadata/shape/alias/capacityの失敗はfatalを維持する。
3. **実native Attention:** 旧head0/17query×全keyの9件はnormalで9/9正常・既存oracle合格。追加の全56head・全長9件も全出力finite、normal/diagnostic全出力/LSE bit-exact。ただしraw FP64基準とprepared LSE基準は各6/9合格。後段block49の3件を不合格として残す。raw最大head relative L2は3.30355%、最大rowは12.87974%。
4. **A16実入力:** 実W8A16のFP32/明示BF16丸め72/72が従来のglobal`.002`・row`.004`・per-cell FP64基準に合格。旧・新strictは全72ケースでstatus/出力bits一致。実BF16固定重み＋入力proxy12/12もnormal合格だが、実final-head入力は未取得。
5. **性能・容量・fallback:** normalはAttention診断scratchをL30801で0.051405GiB、L75626で0.126215GiB削減し、A16追加scratchは0。合成条件のpractical141予算は511.890秒/30.391GiB。実scaled semantic leafを全invocationへ当てる同Lの**費用のみ**の感度は1047.629秒。既存FP32 SDPAは後段3件の出力基準に合格し約3.03秒/回、allocator増分0.822481GiB（出力）を測定した。production fallbackは未実装・予算へ成功を加算しない。
6. **Phase 2D判断:** N3と実scaled leaf費用が残るため保留を推奨する。精度経路とLSE契約の追加検証を先に行う。全面nn/model統合、tela nativeのfull DiT/生成、scheduler、Spark、Phase 2D以降には着手していない。

## Gateと成果物

| Gate | 判定 | 根拠・残条件 |
|---|---|---|
| N1 upstream | 完了 | [数値契約](numeric-contract.md)、[Prior Art](prior-art.md)。既存必須barは変更なし |
| N2 policy | 完了（isolated components） | typed3policy、独立warnings、異常系・strict・graph・mutation試験 |
| N3 real Attention | **未達** | 正常なnative出力9/9は取得。全headのraw/prepared LSEと新比較tierは6/9。生成品質合格ではない |
| N4 A16 | 実W8A16合格、固定head実入力は残gate | 72/72、W16実重み/input proxy12/12。[A16証拠](benchmarks/phase-2c.2-a16.json) |
| N5 safety | 対象component完了 | [安全性](benchmarks/phase-2c.2-safety.json)。full-model/dual-GPU/Windowsは別の未実施gate |
| N6 performance | 測定・再計算完了、目標未実証 | [性能](benchmarks/phase-2c.2-performance.json)、[GEMM](benchmarks/phase-2c.2-gemm-performance.json)、[予算](benchmarks/phase-2c.2-model.json)。実scaled/精度経路込み500–600秒・2倍は未達/未実証 |

## Git・環境・再現性

mandarin開始localは`cd63f9544ef191797d475d7917f9ac4e326210d8`。originをfetchし、mandarin/sweetとも`969f7201cd96ce9eb8f3763363c9bdb4cd5b5036`へfast-forwardした。upstream mainは開始・終了とも`6e629214acb5a4af14f38e0318350225467aea68`、PR235はopen/head`99b976103656b84790ab405c3598e399ec191043`。main/upstream merge/rebase、force-push、外部投稿は0。production/test実装commitは`330a03894e1d8678a5ddaed394dedcfeff26d6ab`。最終成果物commit/終了SHAは完了報告と`git rev-parse HEAD`で確認する。[manifest](benchmarks/phase-2c.2-manifest.json)は実装commit・収集HEAD・成果物SHA256を保存する。

V100-PCIE-32GB/sweet、CUDA12.9.86/GCC14、既存GPU lock `/tmp/tela-volta-phase2a.lock`、専用`build-volta-numeric`/`build-volta-numeric-asan`を使用した。1Cat/CUTLASSの固定root・noticesを維持し、nativeにTorch/ATen/c10を持ち込まない。終了時external residencyは658MiB、memory877MHz、ECC Enabled。clock固定、既存service停止、OS/driver/Toolkit/venv変更、RunPod課金、モデル取得、私的output/workflow/history/chat/認証情報閲覧は0。専用ComfyUIは別port8292で起動し、そのprocessだけを終了した。

実行時sweet HEADは969f720＋未commit sourceであり、測定したsource/binary/model/capture/logはSHA256で識別する。実装commitとの照合をmanifestに保存する。生tensor、モデル、巨大raw log、外部source/binaryはcommitしない。公開物はboundedな誤差分布・比較manifest・再計算入力である。

## 実Activationと数値契約

旧9captureの全hashをPhase2B改manifestと一致確認し、変更前の実APIを再実行した。旧status80が8件、64が1件、全出力/LSE poison、受入れ0/9を再現した。[変更前証拠](benchmarks/phase-2c.2-before.json)と旧[報告](phase-2b-rework-report.md)は保存する。

追加採取は同じ公開Eros/ComfyUI・CC0 toy boat、seed702026、640×1152、141frames、8steps、LCM/simple、CFG1。model SHA256は`267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`。post Norm/RoPEのFP32 Q/K/Vをstep0/3/7×block0/24/49、全56head、L30801/D128で採取した。text `[0,91)`、audio `[91,561)`、video `[561,30801)`の区分、先頭/中間/末尾、uniform、Q peak/dynamic-range、KV outlier rowsを層別選択した。全20,169 query/head rows×全key、2,581,632出力要素を各独立FP64参照と比較した。native全出力は各captureでscanしたが、全N²のFP64参照を計算したとは称さない。

原post Norm/RoPEへ再norm/RoPEを適用しない。raw QKV/pre-norm tensorはAttention用には未取得であり、GEMMのmodule入力と混同しない。native scratchから**実際のhalf/exponent**をcopyしたprepared FP64 QK/softmax/PVを別に使い、元入力変換とkernel演算誤差を分離した。N² score materializationは行わず、参照は選択query×全keyの範囲とする。

旧head0/17queryの9件は実native出力でraw/prepared oracle合格。raw relative L2は0.03680–0.07615%、max absは0.00922–0.08456。旧無guard FP64 emulationの誤差をnativeの合格根拠には使わない。

全56headの結果は次のとおり。relative L2はcase全体で平均した値ではなく、head/rowそれぞれの最大値。

| step / block | raw最大head relL2 | raw最大row relL2 | raw max abs | prepared最大head relL2 | prepared LSE失敗head |
|---|---:|---:|---:|---:|---:|
| 0 / 0 | 0.07987% | 0.16677% | 0.048333 | 0.05218% | 0/56 |
| 0 / 24 | 0.04711% | 0.12132% | 0.042415 | 0.03741% | 0/56 |
| 0 / 49 | 1.71372% | 7.93458% | 8.972774 | 0.06572% | 14/56 |
| 3 / 0 | 0.08117% | 0.13074% | 0.048205 | 0.06633% | 0/56 |
| 3 / 24 | 0.03713% | 0.20224% | 0.036678 | 0.03171% | 0/56 |
| 3 / 49 | 3.30355% | 8.08528% | 22.323932 | 0.06563% | 14/56 |
| 7 / 0 | 0.09319% | 0.17755% | 0.055911 | 0.08179% | 0/56 |
| 7 / 24 | 0.04787% | 0.14014% | 0.055965 | 0.03362% | 0/56 |
| 7 / 49 | 1.99384% | 12.87974% | 15.831438 | 0.05928% | 15/56 |

全9件でnormal admission0・warnings0、diagnostic admission0・warning80、strict admission80/全出力/LSE poison。全長のnormal/diagnostic output/LSEはint32 viewでbit-exact。旧head0 subsetのstrictは元の80/64と各fixtureごとに完全一致する。p99、near-zero absolute error、全head/row分布、scale exponent、leaf選択は[Attention証拠](benchmarks/phase-2c.2-attention.json)を参照。

prepared **出力**の既存`.004` row/head・`.002*max(1,Vpeak)` absolute基準は全504headで合格した。一方、prepared LSEの旧`.0001+2^-20*abs(ref)`は後段43head/438 sampled rowsで不合格、最大差は約0.011804。prepared relative L2だけを見て「prepared全合格」とはしない。raw出力の後段誤差にはQ/K half化が強く寄与する。LSEはFP32 QK accumulation/scale復元/logsumexpを含む追加分離が残る。NVIDIAはf16 MMAのaccumulationを少なくともsingle precisionとし、順序・rounding等は固定していないため、IEEE RNEの仮定だけから任意入力の保証を作らない。[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

### 事前固定したBF16比較と高精度候補

旧raw `.004` 不合格を保存した後、別のfork独自実験v1を新たに固定した。`R=raw FP32 QKVのFP64結果`、`B=BF16-RNE QKVのFP64結果`に対し、headとrowそれぞれのL2/absolute誤差を既存barまたはBの誤差以下とする。BにP/output丸めを追加せず、既存prepared出力/LSE条件も保持した。式・source・binary・capture・query選択hashを**測定前**のcontract JSONで固定した。これは上流の公式Volta閾値でも数学的な誤差floorでもない。

BF16 comparisonのhead集約条件自体は504/504合格だが、11row/8headがrow条件に不合格。prepared LSEも残るため、v1総合は6/9合格・3/9不合格であり、通常policy9/9精度合格と読み替えない。[比較証拠・固定式](benchmarks/phase-2c.2-comparison.json)

必要性を限定確認するため、block49の3件で既存PyTorch2.10のFP32 EFFICIENT_ATTENTIONだけを強制して実行した。全長出力finite、同じquery/headの独立FP64に対する既存出力barに3/3合格。最大head relL2は0.003884% / 0.003825% / 0.008473%。warm medianは3025.779/3029.846/3031.383ms。Torch allocator追跡の増分は883,126,272bytes（0.822481GiB、returned FP32 output）、output以外の追跡temp増分は0bytes。context/reserved/external allocationを含む完全なproduction予算ではない。

functional SDPAはLSEを公開しないので、LSE合格を推測しない。Torch依存のleaf比較であり、native fallback、precision選択、lease/graph/cache連携は実装していない。全面FP32化を既定にせず、次の承認対象には高誤差head/queryの限定FP32 QKまたは精度表現の比較、LSE誤差の分離、追加GiB/秒・適用率と32GiB計画を含める。現在の不合格を隠したnative fallback成功や生成品質を仮定しない。

## A16の拒否を実出力で解決

全step/block×主要4投影の全M/全K入力を保存し、FP32実入力とその明示BF16丸めを実production APIで比較した。FC2は実FC1出力からeager数学的FP32 SwiGLUを作ったもので、元fused hiddenのbit-exact captureとは区別する。FC1生出力もhash付きで保存した。

変更前の実productionはstep7/block49/FC1 FP32のtext row34だけをstatus2で拒否した。input amax93.0307、pack exponent−4。28,672出力がNaN、Inf0。実際のnative pack/snapshotを使った無poison診断ではhalf非finite0・zero loss0、当該row relL2 0.000236042、max abs0.006700287、従来per-cell bound合格。非拒否3行の全86,016出力は元productionとbit-exactだった。独立FP64変換のrisk推定だけでproduction guardを変更していない。

この実証後にrange_loss2を品質記録としてstrict/diagnosticへ分離し、normal/diagnostic/旧新strictを再評価した。

| 対象 | normal | strict受入れ | 判定・coverage |
|---|---:|---:|---|
| 実W8A16 FP32/BF16丸め | 72/72 | 71/72 | 全M×N finite scan、層別row/column×全K FP64、max case relL2 0.000209620、max row0.000407991 |
| 実BF16固定head重み＋block49入力proxy | 12/12 | 0/12 | video/audio stored weightのsnapshot品質guardをstrictが拒否。max case relL2 0.000232713。実final-head activationは未取得 |

normal/diagnosticの全出力はW8の72/72でbit-exact、旧・新strictの全出力bits/statusも72/72一致。W16 proxyも旧新strict一致を保存する。global`.002`、row`.004`、per-cell `sum_abs*.002+abs(FP64)*1e-6+1e-40`を変更していない。weight-only FP64、元W8A8の数学的quantization診断、native出力を分けて報告した。W8A8診断はComfy native outputではない。

## 安全性・回帰

[安全性manifest](benchmarks/phase-2c.2-safety.json)にcommand・source/binary・build cache・log hashを保存する。

| 検証 | 結果 |
|---|---|
| modern sm86 Release build / CPU | build成功、54/54、failed0/skip0 |
| Volta Release CTest | 5/5、failed0/skip0 |
| ASan/UBSan/LSan | host .cpp/test instrumentation、5/5、leak/error0 |
| mutation | Attention旧14＋policy5、A16旧8＋policy5、計32/32検出 |
| CUDA sanitizer | component/A16 memcheck、dense/component/A16 racecheck＋synccheck計6、error/hazard/warning0 |
| sm70 SASS/spills | hot0/cold0、HMMA1792、LDSM/LDGSTS/LDL/STL0 |
| profile_mem | component/A16各repeat2、各2GiB host cap、VRAM leak0、OOM/orphan0、warm writesは上限1MiB内（component約0.09MB、A16 0MB） |
| Python | stdlib suite57/57、benchmark18/18（既存6＋capture4＋numeric4＋comparison4）、failed0/skip0 |
| style / perf / diff | strict scan違反0、perf違反0、diff check成功 |

modern sm86のstrict spill検査は**既存未変更kernel4件でexit1**。変更したcompat kernelには新規spill0。[modern検査と未変更source hash](benchmarks/phase-2c.2-modern-spills.json)を保存した。過去の15件はsm86/89/120を含む別arch集合の結果であり、4件への改善とは称さない。今回のsm70 strict gateは0で合格した。full-model graph CFG1/2、sm86/sm89 canonical A/B PSNR/SSIM・visual、Windowsは対象機/統合未提供のため未実施。component graphを代用合格にしない。新しいhost共有可変stateはなく、TSan追加対象はない。

## 性能・メモリの再計算

性能script初回の集計例外はpublication前に修正し、全20点を再測定した。失敗logも専用buildとmanifestのhashに保持する。

前回と同じ合成値・5 production L・4投影で、GEMM20形状×3policyを交互2round測定し60/60合格。全invocation coldにweight prepare、activation pack/range、GEMM、finishを含める。normalの4投影合計coldは362.805/404.958/366.853/410.175/885.969ms。同時strict比の改善は約0.1–0.6%であり、大きなGEMM最適化とは主張しない。[GEMM比較](benchmarks/phase-2c.2-gemm-performance.json)

Attentionもtransform、range/prepare、attend、finishを分け、normal/strict/diagnostic、4096＋実日常4L＋highを同一seed規則・2交互roundで測定した。normalでQ/K double2 errorとV peakの診断配列を除き、strict/diagnosticは保存する。警告scalarは4bytes、A16追加scratchは0。Q/output再利用、GEMM FP32直接出力、same-stream lifetime、1つずつのexpanded weightを保持する。

標準margin1GiB、capacity31.732422GiB、external0.642578GiBの**合成unscaled full leaf条件付き費用予測**は次のとおり。生成成功時間ではない。

| workload | normal 推定s | peak GiB | resident/50 | 依頼書の旧最良比s |
|---|---:|---:|---:|---:|
| practical-141 | 511.890 | 30.391 | 50/50 | -4.846 |
| practical-158 | 600.993 | 30.588 | 47/50 | -7.600 |
| daily-141 | 572.876 | 30.504 | 50/50 | -5.885 |
| daily-158 | 663.617 | 30.701 | 47/50 | -10.022 |
| high | 2164.644 | 30.570 | 16/50 | +15.354 |

highの旧最良2149.290秒はQ再利用なしの比較planだった。Q再利用ありの旧同条件最良は2154.771秒/30.695830GiB/16blocksであり、新2164.644秒/30.569615GiB/16blocksとの比較でpolicy分の削減は0.126215GiB。6blocks増を診断配列削減だけの効果としない。今回は新policy全20点をchunk4096で測定した。旧4chunk frontierは保存するが、未測定の新policy/他chunkへgainを転用しない。

**実activationは9/9がscaled semantic Q64/K64を使った。** L30801のnormal Attentionは1896.638–1898.614ms（median1898.080）で、合成unscaled full Q64/K128の558.732msと異なる。全forward/blockでの頻度は未測定だが、実測を省いて511.890秒を代表的な実入力時間と呼ばない。同L・同residencyの費用のみの感度は次のとおり。数値不合格3件も費用測定として含み、qualification数を付記し、成功として加算しない。

| semantic頻度（仮定） | practical141 standard費用s |
|---|---:|
| 0% | 511.890 |
| 10% | 565.464 |
| 50% | 779.760 |
| 100% | 1047.629 |

0%条件では500–600秒内・Comfy費用比約3.07倍だが、100%感度は約1.50倍で両目標を満たさない。異なるLへ倍率を無条件に外挿しない。Eros/ComfyとRef2VA合成componentのcheckpoint・schedule・品質差、full trajectoryのprecision/fallback頻度、非DiT/transfer/allocatorの仮定を残す。FP32 prototypeを組み込むならさらに時間とbuffer lifetime/residencyの再計算が必要。未実装fallback成功、GEMM1.2倍・Attention1.3倍、Spark効果は加算しない。[再計算入力](../../scripts/volta/phase-2c.2-input.json)、[model](benchmarks/phase-2c.2-model.json)

## 再現commandと次のgate

ビルド・sanitizerの完全commandは安全性manifest、capture/比較のsource hash・raw log hashは総合manifestに保存した。既存専用captureはhash照合して再使用し、再取得時は別の専用作業領域を使い、既存fixtureを上書きしない。

```bash
source ~/.config/tela/env.sh
cmake -S native -B build-volta-numeric -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_WARNINGS_AS_ERRORS=ON \
  -DH3_VOLTA_FMHA_ROOT=$HOME/tela-phase2c-1cat \
  -DH3_VOLTA_CUTLASS_ROOT=$HOME/tela-phase2c-cutlass
cmake --build build-volta-numeric -j6
bash scripts/volta/benchmarks/build_numeric.sh build-volta-numeric
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/capture_numeric.sh
export LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_attention.py --output build-volta-numeric/results/attention-real-final.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_comparison.py --previous build-volta-numeric/results/attention-real-final.json \
  --output build-volta-numeric/results/attention-comparison-replay.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/phase2c2_a16.py --samples build-volta-numeric/activation \
  --model "$HOME/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors" \
  --output build-volta-numeric/results/a16-real.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_gemm_performance.py \
  --model "$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
  --output build-volta-numeric/results/gemm-performance.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/numeric_performance.py --output build-volta-numeric/results/performance.json
python3 scripts/volta/phase2c2_model.py
```

Attentionの上記2 commandは記録された3/9精度不合格を再現してexit1となる。例外を隠して成功扱いしない。`build_numeric.sh`にA16 adapterのg++-14/C++20/-O3/-Wall/-Wextra/-Werror/-sharedとVolta/core static librariesのlink commandを保存した。旧strict binaryは変更前buildから `liba16-strict-baseline.so` へ別名保存し、実入力評価はそのSHAと全出力bitsも照合する。新規環境での旧比較用binaryは969f720のCMake/source/adapterから別buildする（新binaryを旧baselineとして代用しない）。全policy/ASan/mutation/memory commandは安全性manifestのcommandsを参照。比較v1の固定JSONを変える場合は新output pathを使い旧証拠を保持する。

実測ではV scaleだけでも共通scaled flagがsemantic leafを選ぶため、Q/K scale不要のhead群も長L費用差の影響を受ける。将来の限定比較には、共通V scaleを出力で安全に復元できるfull leafの検証も候補となる。ただし今回のkernel最適化や予算gainとして実装・加算していない。

次の精度gateは、後段のQK表現精度とLSE誤差を独立FP32/FP64でさらに分離し、必要なhead/query限定経路を容量・速度・graph/lease込みで確定すること。W16 final-head実入力、tela W8A16全trajectory、canonical動画・音声品質は残gate。今回の変更を全モデルの品質合格とせず、**Phase 2D以降は未着手**である。
