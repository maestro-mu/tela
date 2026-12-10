# SM70 native pipeline — Phase 3B.2

2026-12-11 JST。実測・品質・未完gateは[報告](phase-3b.2-report.md)、固定条件は[依頼書](phase-3b.2-task.md)。通常 `tela render` と ABI v5 `libh3.so` に raw text-to-video/audio の native 経路を接続した。runtimeはC++20/CUDA/cuBLASLtと既存FFmpeg出力のみ。Python/Torch/ComfyUIはoracle作成・比較専用である。

## Stage contract

| Stage | 入出力・所有者 | 数値/メモリ契約 |
|---|---|---|
| tokenize | canonical Tokenizer / prompt_format → IDs/tags/3-axis positions | 既存Qwen設定・特殊token・prompt整形を共有。追加promptは発明しない |
| TE | Fp32Encoder → owned F32 `[text,5120]` | LM causal GQA D128、Q/K weighted RMS、split MRoPE、ConvRot W8A16 / BF16 W16A16。FP32 state。32B GPU資源をTE終了時drain/release |
| pack | 既存 geometry/pack/layout/sampler → Request | 通常tela seed noise。純text/audio/video順のみ。packのBF16保持用copyとは別に元F32 conditioningをDiTへ渡す |
| DiT | typed TrajectoryInput spans → owned F32 video/audio | 現行50block、refiner、W8/W16、head別full/semantic Attention、LCMを維持。caller device/stream、Slots/Workspace/Ring、audio /4一回 |
| video | Fp16Decoder → owned RGB8、診断F32 | 固定FP16 checkpoint、FP16 state、FP32 GEMM accumulation、D64 interleaved QKV/partial24-pair RoPE。stock spatial overlap64、temporal padding/chunk/blendを共有 |
| audio | 既存 DecoderHostModel FP32 → stereo PCM | 32kHz、hop800、carry除去済みlatent。decoderはD256 Attentionを使わない。encoder既存D256 leafをD128で置換しない |
| publish | 既存 Engine/C API/media | 全stage成功・最終cancel確認後のみ結果を公開。bufferはengine所有、次render/set/free/closeの通常契約に従う |

stageのweights/workspaceは同時常駐させない。TE→DiTではconditioningだけ、DiT→VAEではlatentだけをhostに保持する。TEは圧縮全LM常駐の単一合法plan、DiTは既存resident/staged runner、Videoは4tile batch/固定chunk。通常統合は50residentで、TE部分常駐・統合plannerの複数候補探索は未実装。stage peakを加算した値を必要VRAMと称さない。

`vram::usable_bytes` のNVML/CUDA free・context/safety余白・明示capを使用する。TE/Videoはweight+scratchを事前検査。Arena/Bump/CtxとPinnedUploaderを共有し、重み全量のFP16展開を避ける。TE/Videoのupload slot32MiB、既存DiT staging上限128MiB。診断のpeak/転送量/待ち時間が未測定の項目を0と扱わない。

## 対応範囲と明示拒否

| 機能 | 状態 |
|---|---|
| raw T2VA、Dense、CFG1、LCM、generated audio | CLI/C API、Eros INT8 toy boat全長で実機確認 |
| W8A16/W16A16 LM/DiT leaves | 維持。W16 TEは独立小型oracle、実32B BF16全生成は未実測 |
| full prompt host cache | 同じengine/configでhit、set成功時invalidate。prefix/KV cacheではない |
| progress/cancel/free_vram、失敗set rollback | 実共有libraryで検証。queued block cancel後再生成、buffer所有権とfree復帰 |
| `h3_inputs.request` | 既存診断用latent-only契約。encode/decode省略。純T/A/V・identity row order・固定shift/LCMのみ。refs等は拒否 |
| DiT graph/staging | 既存小fixtureでgraph/eager/47stagedを検証。統合全長graph/partial residencyは未認定 |
| Qwen vision D72 / video encode / ref adapters | 未実装。Ref2VA/I2V/FL2VA、guides、ref audio、LoRAを早期拒否 |
| prefix writer / prepare_only / kv_out / generation | 未接続。全prompt host cacheと区別 |
| CFG2、別sampler/shift、forced/reuse audio、H3-Image | 統合対象外、明示拒否 |
| Spark/reuse/DWD/window/inpaint/facefix/export/preload | 対象外、明示拒否。特殊modern decoder quantも拒否 |
| W4A16/INT4、Spark開発 | 別PR。今回着手しない |

`--quant vae-video-dec=fp16` はnative decoder用の明示指定。modern buildはこの新指定をload前に拒否し、既存INT8/INT8:BF16/INT4の既定と性能経路を維持する。GPU profile/bannerはFP32 state/A16 compatを表示する。nativeではstageごとにreleaseするため、modernのkeep/preloadによるGPU常駐高速化と同じ性能契約ではない。

## Build / CLI

sweet専用checkout `/home/mune/tela-phase3b2`、GPU lock `/tmp/tela-volta-phase2a.lock`。固定外部rootのSHA/licenseは[Prior Art](prior-art.md)を参照。CUDA13でSM70をbuildしない。既存service/model/venvを変更しない。

```bash
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DH3_VOLTA_FMHA_ROOT=/home/mune/tela-phase2c-1cat \
  -DH3_VOLTA_CUTLASS_ROOT=/home/mune/tela-phase2c-cutlass
cmake --build build -j 3
cmake --install build --prefix /home/mune/tela-phase3b2/install
```

公開toy boatのverbatim `scripts/volta/benchmarks/comfy_baseline.py::PROMPT` を `toy-boat.txt` に保存する。canonicalの代用品として別prompt/seed/resolutionを作らない。

```bash
flock /tmp/tela-volta-phase2a.lock \
  bash scripts/volta/benchmarks/native_pipeline/render.sh build/tela \
  /home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors \
  /home/mune/ComfyUI/models /home/mune/tela-phase3b2/toy-boat.txt \
  /home/mune/tela-phase3b2/outputs/native-cli.mp4
```

harnessは640×1152/141frames/24fps/seed702026、CFG1/LCM8、shift12/3、正確な9点knots、Spark/reuse off、generated audio、DiT/text INT8・Video FP16を明示する。一般modelへこのEros scheduleを自動適用しない。

## C API / 再現gate

public header `native/include/h3/engine.h`、ABI v5のstruct・20個のexportを維持する。通常のh3_open→set_progress→h3_render→get_output_spec→free_vram→closeを使う。入力promptはcaller所有、render出力はengine所有。progressのdevice X0 pointerは当該callback/streamの既存寿命に従う。

```bash
flock /tmp/tela-volta-phase2a.lock \
  python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 \
  --forbid-nonzero --forbid-oom --forbid-orphans --json final-api-memory.json -- \
  build/test_volta_pipeline \
  /home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors \
  /home/mune/ComfyUI/models /home/mune/tela-phase3b2/toy-boat.txt \
  /home/mune/tela-phase3b2/outputs/c-api-final \
  /home/mune/tela-phase3a/build-phase3a/reference/tensors/inputs.safetensors
```

各processで全長2本、queued cancel、warm cache、bit exact RGB/PCM/latent、400block/8X0、全stage順序、finite/nonblank/nonfrozen/nonzero PCM、所有権・spec・step時刻・cap拒否を検査する。raw renderには最後のfixture fileは不要であり、testがexact knotsを読むためだけに使う。外部weightを要するためdefault CTestへskipを足さない。

局所gateは `ctest --test-dir build --output-on-failure`、`scripts/racecheck.sh build`、新 `native_pipeline/mutate.py`、既存component/a16/integration/trajectory mutation、strict spill/style/perf。TE/video Opsの小型FP64 oracleと全modelの品質を混同しない。全長をsanitizerへ掛けたとは称さない。

[compare.py](../../scripts/volta/benchmarks/native_pipeline/compare.py) は既存oracle環境でTE positive/同一latent全frame・PCMを比較し、PNG/WAV/MP4を専用reviewへ保存する。通常runtimeからは呼ばない。mandarinの視聴入口は `work/volta/phase-3b.2/review/index.html`。

`native_pipeline/tokens.py` は実Comfy MiniMaxH3TokenizerをCPU-onlyで呼び、native `tela-volta-text ... --tokens-only` の91 IDs/native positionsのpure-text arange契約との完全一致を検査する。通常TE runtimeへComfyを導入する処理ではない。

## PR前に別hardwareで実行するgate（今回Not run）

sm86/89はそれぞれCUDA12.9の独立buildを作り、公式 `H3_DATA`（`pattn1/goldens/oracle_cases.bin`、Sage/flash goldens、`R3-VAE/references/*` と `r3cap/*` 等）を揃える。欠落によるSkipをPassへ読み替えない。

```bash
ctest --test-dir build-modern --output-on-failure -L l0
ctest --test-dir build-modern --output-on-failure -L golden
ctest --test-dir build-modern --output-on-failure \
  -R 'kernels_.*golden|vae_decode|vae_encode|audio_vae|model_cuda_graph'
bash scripts/racecheck.sh build-modern
python3 scripts/check_spills.py build-modern --strict-hot
```

`test_model_cuda_graph` のCFG1/CFG2 `max_abs_diff==0`を保持する。sm86・sm89双方で[canonical scene routing](../calibration/canonical_scenes.md)のprompt/ref/seed/LoRA/step/音声modeをそのまま使用し、Dense比較時だけ双方Spark offへ揃える。複数sceneのbefore/after全frame品質・PSNR/SSIM/時間・VRAM/RSS/swap/leak、各5frame stripとnative-resolution detail cropを確認する。現nativeのref/vision/encode/LoRA未対応と公開rootのLoRA欠落を先に解消し、別sceneやforced audioで新speech成功に置き換えない。

WindowsはCUDA12.9/MSVCでbuild・CTest・C consumer・UTF8 path・unsupported modeエラーを実機確認する。今のLinuxのcompile/export検査では代替できない。これらの費用発生/外部連絡/upstream PR投稿は今回行わない。

最終native実装commitは`5ec5caa`、測定収集の確定は`b5fbd1f`。native進捗STEP_X0にも実step wallを通知する。codec schema/dtypeはweight load前に全tensorを検査し、明示tokenizer名はmodel rootから解決する。`test_volta_pipeline ... --request-only` は承認入力からcropした小shapeで、最終X0 cancel→非公開→retry、latent-only、codec早期拒否とtokenizer rootをRelease/ASanで検査する（品質renderや性能測定とは別）。
