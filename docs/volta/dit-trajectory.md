# Phase 3A DiT trajectory contract

対象は固定 conditioning と initial latent からの限定 Dense CFG1 デノイズ。通常 full model capability、TE/VAE、動画・音声 decode は対象外。[依頼書](phase-3a-task.md)の gate を個別に判定する。

## 公開 fixture と参照

既存 CC0 toy-boat fixture の prompt は `scripts/volta/benchmarks/comfy_baseline.py::PROMPT` をそのまま使用する。seed 702026、640×1152、141 frames、8 steps、LCM/simple、CFG1、shift video=12 / audio=3、追加 LoRA なし。Eros distilled checkpoint を両側に使う。base Ref2VA に同じ8step scheduleを当てた品質試験ではない。canonical人物sceneのref/LoRAを外した成功とは称さない。

- Checkpoint: `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors`、20,197,375,632 bytes、SHA256 `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`。
- ComfyUI: `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`、既存 source/venv/model を変更せず、専用 port8290 と今回の request ID だけを使用。
- Reference hook: `scripts/volta/benchmarks/trajectory/`。VAE/decode node を持たず、KSampler の latent 出力で停止。
- 実入力は seed から再構築せず、sampler の initial FP32 video/audio、7個の実 step noise、9個の実 sigmas、正の5120次元 text states、position IDs、stepごとの times/row_mod を固定する。
- Initial video `[1,24,42,72,40]`、audio `[1,32,2,235]`。42 video latent frames は H3 の `(1,4,4,4,4)` 時間配置で141 pixel framesに対応。
- Token order は `[text 91 | audio 470 | video 30240]`、L=30801。ref/keyframe/denoise mask は無し。

Comfyのsimpleは1000点shifted tableからindexを選ぶため、native `shifted_schedule` の既定値で置換しない。refinerはsampling前に一度だけ実行する。正負両conditioningのpreprocessが呼ばれるため、正の入力を負のzero入力で上書きしない。取得時の修復・hashと比較結果は[報告](phase-3a-report.md)へ記録する。

## Native execution

`model::dense::denoise` と `tela-volta-trajectory` が明示的な限定entry。`h3_volta_dit` の閉包に既存 sampler、固定投影/head、共有AdaLN projection、typed checkpoint helperを追加する。Torch/ATen runtime依存、未対応TUのstub、full engineのcapability変更は無い。

| Stage | 入力 / 保存 | 計算 / 出力・順序 |
|---|---|---|
| Condition projection | F32 Qwen states、BF16 weight/bias | W16A16 → FP32 H |
| Refiner ×2 | 実Eros INT8 ConvRot weight/row scale | W8A16、FP32 norm/residual、full text attention、RoPEなし、gate=1 |
| Refiner final norm | BF16 weight | FP32、sampling全stepで共有 |
| Video patchify | FP32 sampler x `[C,T,H,W]` | row `[t,h/2,w/2,C,dy,dx]`、FP32 |
| Audio pack | FP32 carried x | stereo channel-major `[ch,t,C]`、`sigma_a/sigma_v` carry |
| Fixed patch projection | BF16 W、F32 bias | scalar FP32 accumulation/output、Hにtext/audio/video順で配置 |
| Time / modulation | 実times、1025×8 curve、BF16 AdaLN W/bias | 既存curve補間、FP64 8項投影→FP32、row=`time*3+tag` |
| DiT ×50 | block0…49の異なる実weight | W8A16、FP32 H、AdaNorm→QKV→weighted Q/K RMS/RoPE→Dense→out/gate→MLP/gate |
| Final head | 実H、BF16 norm/W、F32 modulation/bias | FP64 RMS energy→FP32 norm/modulation/accumulation、video96 / audio32 を別々に実行 |
| Prediction | video/audio velocityと元x | video `x+sigma_v*v`、audioはcarry/scale/signを復元 |
| LCM | 実sigmas、prediction、実step noise | `x_next=(1-sigma_next)*prediction+sigma_next*noise`、終端はpredictionそのもの |
| Export | FP32 packed carried latent | videoそのまま、audio `/4`、各streamを元shapeへ戻す |

Comfy V100はBF16保存からFP32 manual castで実行する。native内部もFP32で、既存modern BF16 overloadの丸め境界は保持する。main/refinerのW8A16、Comfyのactivation INT8量子化、native BF16 MatrixRoPE等のprecision差を、入力・schedule・modalityの意味論差と区別して報告する。単一global平均でaudio/video差を隠さない。

## Shared memory と lease

全50 descriptor が一つの `dense::Workspace` を共有する。workspaceはstatusと専用scratch sub-Ctxを所有し、latent/H/refiner/rope/modulation等は既存 `Slots`/`arena::pack_slots` で配置する。blockの `rewind_to(0)` をsampler全体のCtxへ適用しない。

`Block` はweight/source/version/generation、shape/policy/device/stream、全input/scratch bindingを固定する。所有arenaとborrowed入力、trace出力のaliasをenqueue前に拒否する。statusはtrajectory開始時に一度resetし、後続blockの成功でfatalを消さない。block列・head・schedulerの合法境界で確認し、失敗latentを成功出力へ渡さない。

Streamingは全stepのpiece順を一つのRingに固定する。logical blockごと・physical slotごとのdescriptorをplanし、`lease → 全consumer enqueue → guard release/event → 次copy` を維持する。奇数個のoffloadでもstep間のslot位相を正しく進める。pageable、pinned tail、既存128MiB bounded stagingを区別する。streaming graphは受理しない。

Resident graphはstep0でeager warmし、その後同じdescriptorのcapture/replayを使う。source/shape/policy/residency/stream/arenaを変える場合はownerをdrain/破棄し再planする。scale traceとgraphの同時指定は実行前拒否する。graph captureとsteady時間を分離する。

## Local artifacts と再現

Raw tensorはsweetの専用 `tela-phase3a/build-phase3a/` のみ。公開repoにはhash、shape、small summaryを置く。`inputs.safetensors` はinitial video/audio、text states、exact sigmas、times、row_mod、positions、step_noiseを持つ。nativeはstep別prediction/updated packed latentと、最終video/audioをF32 Safetensorsで保存する。

`video.safetensors::latent` と `audio.safetensors::latent` は3Bで同じfixtureをdecodeするための境界。部分step runのファイルを最終8step latentと混同しない。各ファイルのhash・dtype・shape・scale・実行commandはmanifestを参照する。今回decode/視聴/PSNR/SSIMを実行しない。

実fixture SHA256は`66a656b6d9bfc394c8929aef4e382464295f9e121eef18ab368d8abf8fe4cbed`。実sigmasは`[1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0]`。通常8stepの最終Video SHAは`e19ea84dd8509f1bb4eca708760735146a5d5b64645e28c859edc502d2211e91`、Audioは`6b0f95ef30f637248b25e4b8dcdac6247ba6ce1c5b98d5c26f3b09ccd3dbc784`。normal/trace/graph/47stream全18step/finalファイルが一致した。

native entryの引数は`CHECKPOINT FIXTURE OUTPUT [STEPS] [RESIDENT] [MARGIN_GIB] [GRAPH] [TRACE] [SOURCE] [CAP_GIB]`。SOURCEは0pageable/1pinned-tail/2bounded-staging、STEPS0は全fixture step、CAP0はdevice free起点。fresh output directoryを要求する。`run.py`は同じ引数を名前付きで渡し、事前model/input/source/binary hashと完了manifestを記録する。`assemble.py --model MODEL --request REQUEST_JSON --comfy-sha SHA`で成功referenceのidentityも生成できる。再取得positiveを使うときは`--text-root`と`--text-request`を付け、元参照のrefiner境界との再確認を残す。
