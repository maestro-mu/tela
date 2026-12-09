# 全体アーキテクチャと実行境界

対象: **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**。本書は現在の処理を説明する。Volta向け変更は[実装計画](implementation-plan.md)を参照。

## ディレクトリと責務

| 場所 | 責務・最初の識別子 |
|---|---|
| `native/apps/tela/` | CLI、render/quantize/refmod/doctor/serve。`main`、`render::run`。モデルを直接呼ばずC ABI/engine facadeを使う |
| `native/include/h3/engine.h` | C ABI。`h3_inputs`、`h3_outputs`、`h3_open_ex`、`h3_render` |
| `native/src/engine/` | family probe/登録、options、render facade、media、inpaint。`Pipeline`、`Family`、`RenderResult` |
| `native/src/models/h3/` | H3固有のpipeline、layout、pack、DiT、VAE、prompt、cache、refmod |
| `native/src/models/qwen3vl/` | Qwen language/vision、tokenizer連携、重み形式別loadとstreaming |
| `native/src/models/common/` | Sampler、graph、quantize、VRAM fit、tokenizer、BlobStore等 |
| `native/src/nn/` | model非依存のTensor、Ctx、Linear、Mlp、norm、Flash interface |
| `native/src/kernels/` | CUDA/PTX leaf。linear/attn/flash/conv/norm/common等 |
| `native/src/lora/` | fold、branch、ref branchのweight更新・低rank演算 |
| `native/src/gpu/` / `plan/` | GPU Facts/precision選択、Dense/Spark planとlayout/reuse |
| `native/src/core/` | Safetensors、Arena/Heap/Ring、PinnedUploader、OS、perf、CUDA RAII |
| `native/tests/` / `scripts/` | cpu/l0/l1/goldenの実コード試験、lint/sanitizer/spill/memory/profile |

依存の読み方は「矢印元が矢印先を使う」。モデル固有includeの入口は`engine/registry.cpp`に集約される。

```mermaid
flowchart LR
    CLI[apps/tela] --> E[engine facade / C ABI]
    E --> R[registry]
    R --> H[models/h3]
    H --> Q[models/qwen3vl]
    H --> C[models/common]
    Q --> C
    H --> GP[gpu / plan]
    C --> NN[nn / lora]
    NN --> K[kernels]
    GP --> K
    K --> IO[core RAII / OS / Safetensors]
```

## `tela render`から出力まで

T2V基本経路はpromptだけをconditioningへ渡す。I2V/Ref2VAでも基本のDiTとSamplerを共有し、入力encodeとlayoutが増える。

```mermaid
flowchart TD
    CLI[main → render::run → run_clips] --> OPEN[Engine ctor → h3_open_ex]
    OPEN --> SET[detail::set / family probe / gpu::read]
    SET --> CONF[H3Pipeline::configure → stage_weights → model::load]
    CONF --> CALL[h3_render → detail::render → H3Pipeline::render]
    CALL --> INPUT[resolve_inputs / geometry / windows]
    INPUT --> COND[run_conditioning_and_pack → Cache::refresh]
    COND --> PROMPT[Codecs::encode_prompt → prompt_format::encode]
    PROMPT --> QW[text_encoder::encode → run_pass]
    COND --> REF[encode_sheets / guides / keyframes / sound]
    REF --> VENC[Video VAE / Audio VAE encode]
    QW --> ENC[Encoded]
    VENC --> ENC
    ENC --> PACK[engine::pack → init_request_noise]
    CALL -->|request input| READ[request::read]
    PACK --> REQ[model::Request]
    READ --> REQ
    REQ --> PREP[model::prepare → model::render]
    PREP --> REFINE[run_refiner]
    REFINE --> LOOP[run_denoise_loop]
    LOOP --> EVAL[evaluate_with_capture]
    EVAL --> EMB[embed_layout_inputs → run_dit_blocks]
    EMB --> BLOCK[run_block_impl / AdaLN]
    BLOCK --> LIN[QKV projection → Attention → out projection → SwiGLU]
    LIN --> HEAD[capture_head_outputs]
    HEAD --> STEP[CFG / masks / step_sampler_staged / history]
    STEP -->|next sigma| LOOP
    STEP --> RES[Result video/audio FP32 latent]
    RES -->|normal render| DEC[Codecs::decode]
    DEC --> VV[Video VAE or Image VAE]
    DEC --> AV[Audio VAE or forced input PCM]
    VV --> OUT[RenderResult → h3_outputs]
    AV --> OUT
    OUT --> MEDIA[write_clip → ffmpeg / libx264 / AAC]
    RES -->|request mode| LAT[CLI video-only latent Safetensors]
```

図中の実際の呼出位置:

| 段階 | 関数とソース参照 | 確認する処理 |
|---|---|---|
| CLI | [native/apps/tela/main.cpp:12](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/main.cpp#L12) `main`、[native/apps/tela/render.cpp:723](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/render.cpp#L723) `run`、[同:466](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/render.cpp#L466) `run_clips` | CLI options、clip/shot/request経路の分岐 |
| open/configure | [native/apps/tela/render.cpp:334](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/render.cpp#L334) `Engine`→[native/src/engine/c_api.cpp:38](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/c_api.cpp#L38) `h3_open_ex`→[native/src/engine/engine.cpp:236](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L236) `open`、[同:244](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L244) `set` | checkpoint/family probe、options validation、GPU選択、pipeline作成 |
| GPU | [native/src/gpu/profile.cpp:47](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/gpu/profile.cpp#L47) `read`、[native/src/gpu/profile.cpp:85](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/gpu/profile.cpp#L85) `pick`、[native/src/engine/registry.cpp:26](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/registry.cpp#L26) `builtin_families` | CC/SM数/VRAM/SMEM/L2、precision policyとtested表示 |
| H3 configure | [native/src/models/h3/pipeline.cpp:411](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L411) `configure`、[同:607](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L607) `stage_weights`（[同:643](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L643) `model::load`）、[同:664](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L664) commit | plan→一時stateへload→commit。weightとCodec stateはengine lifetime |
| モデルload | [native/src/models/h3/dit_weights.cpp:368](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L368) `check_linear`、[同:727](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L727) `stream_dit_blocks` | dtype/schema検証、resident prefix、tail/backing/quant/fold |
| Safetensors | [native/src/core/safetensors.cpp:152](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/safetensors.cpp#L152) ctor、[同:161](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/safetensors.cpp#L161) `load_shard`、[同:218](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/safetensors.cpp#L218) `load_index` | header/bounds/dtype、shard index、MappedFile。whole checkpointをGPU tensorへ一括転送しない |
| render facade | [native/src/engine/c_api.cpp:52](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/c_api.cpp#L52) `h3_render`→[native/src/engine/engine.cpp:319](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L319) `render`→[native/src/models/h3/pipeline.cpp:462](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L462) `render` | configureとrenderで保持stateと一時stateを分ける |
| conditioning | [native/src/models/h3/pipeline/encode.cpp:456](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline/encode.cpp#L456) `resolve_inputs`、[同:523](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline/encode.cpp#L523) `run_conditioning_and_pack`、[同:245](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline/encode.cpp#L245) `run_conditioning` | geometry、input codec要求、encoder callbacks、Cache::refresh |
| Qwen | [native/src/models/h3/codecs.cpp:599](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L599) `encode_prompt`→[native/src/models/h3/prompt_format.cpp:97](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/prompt_format.cpp#L97) `encode`→[native/src/models/qwen3vl/qwen3vl.cpp:1699](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl.cpp#L1699) `encode`、[同:1252](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl.cpp#L1252) `run_pass` | H3 prompt整形、tokenization、vision prefix、LM、BF16 prompt states |
| pack/noise | [native/src/models/h3/pack.cpp:692](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pack.cpp#L692) `pack`、[同:547](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pack.cpp#L547) `init_request_noise` | semantic layout、text/cond、seed由来noise、clean/mask、sigma scheduleとstep noise |
| denoise入口 | [native/src/models/h3/pipeline.cpp:687](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L687) `run_dit`→[native/src/models/h3/dit_sampler.cpp:1139](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_sampler.cpp#L1139) `prepare`、[同:1145](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_sampler.cpp#L1145) `render` | fit/arena/graphs、request upload、refiner、denoise、host result |
| forward | [native/src/models/h3/dit_sampler.cpp:999](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_sampler.cpp#L999) `run_denoise_loop`→[native/src/models/h3/dit.cpp:1163](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L1163) `evaluate_with_capture` | input embed→50 blocks→video/audio prediction→Sampler |
| block | [native/src/models/h3/dit.cpp:900](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L900) `run_block_impl`、[同:379](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L379) `run_full_attn` | AdaLN、QKV、plan/attention、out+gate、SwiGLU |
| decode | [native/src/models/h3/pipeline.cpp:739](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline.cpp#L739) `decode_outputs`→[native/src/models/h3/codecs.cpp:1075](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L1075) `decode` | normal Video VAE、single-image ImageDecoder、generated audioまたはforced PCM |
| media | [native/src/engine/engine.cpp:170](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L170) `populate_outputs`→[native/src/engine/media.cpp:603](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/media.cpp#L603) `write_clip` | engine-owned view、RGB24をffmpeg stdinへ渡し、音声mux。latentは動画ではない |

`Codecs`は必要なencoder/decoderを遅延loadする。promptのpersistent blob cacheとQwen prefix KV cache、H3 conditioning cache、DiT graph/attention reuseは別のcacheである。prompt cache hitだけでText EncoderのVolta対応を検証したことにはならない。

## T2V / I2V / Ref2VAの差分

| モード | 基本経路に増える処理 | 追跡箇所 |
|---|---|---|
| T2V | prompt→Qwen→Request。参照sheet/guide/keyframeなし。音声はAudioMode次第 | [native/src/models/h3/pipeline/encode.cpp:523](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline/encode.cpp#L523)、[native/src/models/h3/pack.cpp:692](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pack.cpp#L692) |
| I2V | first/last/pinned frameをKeyframeInputsへ。Qwen visionにも入力し、Video VAE Encoderでframe latentを作り、cond_videoとlayoutのKind::condへ追加する。通常keyframeはclean/maskを初期化する方式ではなく、clean/maskはcanvas由来 | [native/src/models/h3/pipeline/encode.cpp:456](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pipeline/encode.cpp#L456)、[native/src/models/h3/codecs.cpp:640](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L640)、[同:767](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L767) `encode_keyframes`、[native/src/models/h3/pack.cpp:418](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pack.cpp#L418)、[同:558](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/pack.cpp#L558) |
| Ref2VAの静止画 | sheetsをQwen visionとVideo VAE Encoder(count=1)へ。ref_img segmentsとcond_videoを追加 | [native/src/models/h3/codecs.cpp:750](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L750) `encode_sheets` |
| Ref2VAの動画 | guidesをVideo VAEへ、Qwenには間引いたframesをvision inputへ。位置/時間/conditioningをlayoutで保持 | [native/src/models/h3/codecs.cpp:670](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L670)、[同:809](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L809) `encode_guides` |
| Ref2VAの音声 | guide/standalone/target音声をAudio VAEでencode。forced出力は入力PCMを利用、generate出力はlatent decode | [native/src/models/h3/codecs.cpp:854](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L854) `encode_sound`、[同:1113](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/codecs.cpp#L1113)以降 |

参照画像のencodeはVideo VAE Encoderであり、single-frame出力用の2D ImageDecoderではない。このためImageDecoderの互換化だけでI2V/Ref2VAは成立しない。CFGはnegative prompt、unconditional layout/evaluateを追加する。LoRA、Spark、windowing、DWDはさらに独立した条件である。

## 主要データと寿命

| データ構造 | 型・配置 | 所有者と寿命 |
|---|---|---|
| `h3_inputs` | [native/include/h3/engine.h:57](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/include/h3/engine.h#L57)、prompt/RGB/PCM等のhost pointer | caller所有。同期render中に参照 |
| `Prompt` | [native/src/models/h3/stages.h:36](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/stages.h#L36)、BF16 statesとtags/keep | encoder出力、conditioning Cacheで再利用 |
| `Sheet/Guide/AudioTrack/Keyframe` | [native/src/models/h3/stages.h:47](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/stages.h#L47)以降、FP32 latentとshape | host vectors。入力digestに応じCacheが保持 |
| `Encoded` | [native/src/models/h3/stages.h:98](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/stages.h#L98) | prompt/negative/refs/audio/keyframe/canvas/refmodを集約 |
| `layout::Layout` | [native/src/models/h3/layout.h:20](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/layout.h#L20) | segments/tags/positions/engine_row。意味上の順序とGPU処理順の対応 |
| `model::Request` | [native/src/models/h3/dit.h:39](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.h#L39) | host所有。BF16 text、FP32 video/audio/cond/noise/clean/mask、sigmas、Sampler、CFG等 |
| `Latents / Buffers` | [native/src/models/h3/dit.h:142](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.h#L142) / [同:150](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.h#L150) | GPU非所有views。Arenaのnoise/x/historyとBF16 hidden/attention scratch等 |
| `Model` | [native/src/models/h3/dit.h:211](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.h#L211) | profile、Heap、branch Heap、Arena、weights、plan/graph。engine/pipelineが所有 |
| `Result` | [native/src/models/h3/dit.h:78](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.h#L78) | host FP32 video/audio latent、timings、任意DWD frame |
| `RenderResult` | [native/src/engine/pipeline.h:60](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/pipeline.h#L60) | engineがdecoded RGB/PCM/video latentとmetricsを保持 |
| `h3_outputs` | [native/include/h3/engine.h:80](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/include/h3/engine.h#L80) | engineのlast_resultを参照する非所有view。次render/close、free_vram、結果を破棄する再設定で無効。audio latentは公開しない |

出力viewは [native/src/engine/engine.cpp:355](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L355) のfree_vramと[native/src/engine/engine.cpp:292](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/engine/engine.cpp#L292)のfamily再設定でも破棄される。C headerの簡略な寿命コメントだけでpointerを保持し続けない。

Video latentは通常 `[24,T,H,W]`、audio latentは `[32,2,T]`、text statesは `[text_rows,5120]`。生成pixelのframe数/寸法とlatent shapeは異なるため、形状変換をgeometry/layout/pack側で追う。初期xは`init_request_noise`内で `sigma*noise + (1-sigma)*clean` から構成され、stochastic Sampler用step noiseも事前生成する。

Samplerの静的入力はRequest.sampler/sigmas/step noises。[native/src/models/common/sampler.h:14](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/sampler.h#L14)に9種類、[同:38](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/sampler.h#L38) `history_count`、[同:70](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/sampler.h#L70) `StepCoeffs`。動的履歴はGPU Buffersの現在xと過去予測、[native/src/models/h3/dit_sampler_internal.h:70](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_sampler_internal.h#L70) `StepHistory`が管理する。`step_sampler_staged`がcoefficientsと共通CUDA step kernelを使う。完了latentと途中Sampler状態は同じものではない。

## GPU / RAM / NVMeストリーミング

重みのstorageとGPU計算scratchを分け、予算に応じたresident prefixだけをVRAMへ置く。[native/src/models/common/vram.cpp:89](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/vram.cpp#L89) `usable_bytes`、[同:100](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/vram.cpp#L100) `fit_resident`、[同:105](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/common/vram.cpp#L105) `pick`が固定領域・workspace・ringを含む候補を評価する。実行shapeで再fitし、単にVRAM総量だけで常駐層数を決めない。

```mermaid
flowchart LR
    DISK[Safetensors / generated spill on NVMe] --> MAP[MappedFile / Heap backing]
    MAP --> PIN[PinnedUploader staging / pinned RAM]
    PIN -->|copy stream| RING[Ring slots]
    RES[resident Heap prefix] --> COMP[compute stream / DiT block]
    RING -->|copied event wait| COMP
    COMP -->|freed event| RING
    COMP --> TEMP[temporary compute workspace]
```

- **転送単位:** block ring、または`RingMode::linear_2slot`によるheader/QKV/out/fc1/fc2の行列pieces。[native/src/models/h3/dit.cpp:451](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L451) `run_dit_blocks_eager`と[native/src/models/h3/dit.cpp:900](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L900) `run_block_impl`がleaseしてweight pointerをrebaseする。fc1/fc2は同時に`lease_pair`されるので、展開バッファも2行列分の寿命を考慮する。
- **同期とoverlap:** [native/src/core/ring.cpp:186](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/ring.cpp#L186) ctor、[同:242](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/ring.cpp#L242) `upload_piece`、[同:290](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/ring.cpp#L290) `acquire`、[同:307](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/ring.cpp#L307) `release`。copy streamはfreedを待ち、H2D後copiedをrecord。compute streamはcopiedを待つ。RAII Guard/DualGuardがslot寿命を管理する。背景uploader threadはdeviceを明示する。
- **pinned staging:** [native/src/core/pinned_uploader.h:27](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/pinned_uploader.h#L27)は既定2×64MiB staging、CPU worker。[native/src/core/pinned_uploader.cpp:152](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/pinned_uploader.cpp#L152) `plan_read`でcached/direct/pagecache readを選ぶ。pin不可時はbounceと同期copy等でoverlapが減る。128GB RAMすべてをpinできるという意味ではない。
- **Heap:** [native/src/core/heap.cpp:87](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/heap.cpp#L87) `map_pages`、[同:620](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/heap.cpp#L620) `host_copies`、[同:637](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/heap.cpp#L637) `set_resident`。Driver VMMによるstable VAと物理resident範囲、borrowしたcheckpoint mapping/host shadowを管理。VMM capabilityはsweetの実機ゲートに残る。
- **NVMe:** [native/src/core/heap.cpp:567](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/core/heap.cpp#L567) `spill_device_range`とSpillSessionは生成/変換済み重みのfile backing。直接GPUがSSDを読むGDSではなく、CPU読込み→pinned→H2Dの経路。元checkpointは変更しない。
- **Qwen:** [native/src/models/qwen3vl/qwen3vl.cpp:971](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl.cpp#L971) `stream_layers_pageable`は1/2slotとcopy stream/thread/events、[同:1278](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl.cpp#L1278)付近はpinned Ring経路。最終prompt statesはhost BF16に戻る。

sweetではPCIe3×16、NVMe、RAM128GBを利用する余地がある。ただし既存DiT plannerの [native/src/models/h3/dit_sampler.cpp:559](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_sampler.cpp#L559) `k_pcie_gbps=24.0` はsweetでの実測値ではない。実効帯域、pin上限、cold page fault、NVMe読込み、演算とDMAのoverlapを別々に測る。FP16互換導入後は固定scratch・展開バッファ・常駐率を再計算する必要がある。[メモリ容量の計算](quantization-and-gemm.md#vram使用量とストリーミングへの影響)

## denoising単独実行を検討するための境界

最も明確な既存境界は **`model::Request → model::prepare/render → model::Result → Codecs::decode`**。入力noise、schedule、conditioningはhost構造へまとまっている。weights/profile/plan/arenaはModel側の別状態である。

[native/src/models/h3/request.cpp:169](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/request.cpp#L169) `request::read`、[同:222](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/request.cpp#L222) `write`にSafetensors形式があり、video/audio/text/positions/segments/sigmas等を保存する。`native/tools/capture/capture.py`、`native/apps/validate/main.cpp`も既存の検証用consumerである。

ただし、この形式はRequestの全fieldをserializeしない。text_uncond/layout_uncond/cfg_scale、DWD adapter、動的layout等を任意にroundtripできない。CLI [native/apps/tela/render.cpp:441](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/render.cpp#L441) `run_request`はconditioningとVAEをskipし、[同:463](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/apps/tela/render.cpp#L463)で**video latentだけ**を書き出す。model::Resultにaudio latentはあるがC ABI/CLIはaudio latentを公開せず、通常出力はPCMである。単独latent→VAE decodeのCLIも今回確認できなかった。

したがって既存機能は検証用の部分的な保存・再実行の入口であり、分散推論や途中再開が完成しているわけではない。将来はmetadata、CFG、audio、Sampler状態の完全性を別途検討する。本PhaseではRunPod分散の設計・実装を行わない。
