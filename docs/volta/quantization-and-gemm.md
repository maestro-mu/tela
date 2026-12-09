# 量子化・GEMM・ストリーミング解析

対象コード: **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**。以下のcapacity値はソース寸法からの計算で、GPU実測ではない。提案したVolta演算pathは未実装。

## 保存形式と実行pathを分ける

[native/src/kernels/linear/linear.h:16](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/linear.h#L16) `Format`はint8/bf16/int4/nvfp4、[同:25](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/linear.h#L25) `Path`はbase/w4a8。**FP16 execution pathは現在ない。** BF16形式のGEMMにFP16への自動fallbackもない。[native/src/kernels/linear/blas.cpp:321](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/blas.cpp#L321) `dense_gemm`は対応algorithmがなければthrowする。

| 方式 | 重みstorage / activation | scale・補正 | 主な計算とaccumulator | V100での判断 |
|---|---|---|---|---|
| BF16 | Wと入力/output BF16。F16/F32 checkpointもloaderでBF16へ正規化 | bias等BF16 | cuBLASLt、CUDA_R_16BF、COMPUTE32F | BF16 TCなし。FP16/FP32 bridgeが必要 |
| FP16 | Image VAE等の独立経路にはある。DiT Formatにはない | componentごとのdtype | Image VAEはCUDA_R_16F/COMPUTE16F | library GEMM再利用候補。DiT全体のhalf化とは別 |
| INT8 | W I8[N,K]、X BF16→ConvRot→I8[M,K] | W row scale F32[N]、X row scale F32[M]、group256の回転 | Sm80 INT8 TC、INT32 dot、FP32 epilogue→BF16 | storageとCPU/GPU decodeは再利用候補、native GEMMは要置換 |
| DiT INT4 / W4A4 | packed signed nibble、X groupwise INT4 | F16 group scales、smooth、Hadamard、BF16 lowrank residual | INT4 TC/INT32 partial→FP32 scale accumulation、一部half2 temporary | V100不可。decodeしてA16計算はPhase4候補 |
| DiT W4A8 | 同じINT4 checkpoint、X groupwise INT8 | 同じSVD/Hadamard/smooth補正 | s4をs8へunpack→INT8 TC、INT32 partial、FP32 scales、BF16 lowrank補正 | V100のINT8 TCなし。名前のA8を互換性と取り違えない |
| Qwen `text=int4` | INT8 codeをgroup32 affine nibble圧縮→実行前INT8へ戻す | U16 low/span、元F32 row scale | 元のINT8 GEMM | DiT SVDQuant INT4と別。圧縮部分は再利用余地 |
| NVFP4 | E2M1 nibble weight、FP4 activation | 16要素block UE4M3 scale、F32 scale2、optional smooth/H16/rank32 | Blackwell block-scaled MMA、FP32 accumulation系 | 初期対象外。保存形式のdecodeとnative MMAを分ける |
| NVFP4A8 | 同NVFP4 W、Xは**MXFP8 E4M3 group32** | 同weight scaleとactivation block scale | Blackwell専用MMA | A8はsigned INT8ではない。初期対象外 |

## INT8の形式と数学

### 認識とロード

[native/src/models/h3/dit_weights.cpp:368](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L368) `check_linear`は、I8 `[N,K]` weight、F32 `[N,1]` weight_scaleを要求する。`.comfy_quant`は[native/src/models/h3/dit_weights.cpp:34](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L34)のJSON文字列 `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}` と完全一致を確認する（[同:380](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L380)付近）。意味が同じでもJSONの空白等が違えば通ると保証できない。

`load_linear`（[native/src/models/h3/dit_weights.cpp:72](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L72)）は保存形式=targetかつfoldなしならraw copyし、条件が合う非resident weightは元checkpointのmappingをborrowする（[同:76](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L76)以降）。変換/foldではstored stageへupload→F32へ復元→LoRA fold→targetへ再quant（[同:99](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L99)以降）。既存モデルファイルへの上書きではない。

公開Hubは `hf models info Comfy-Org/MiniMax-H3 --format json` / `hf models list ...` でメタデータだけ確認した。revision **`4b53a35191437de05370da548e59aeabe2a5a09a`**にFL2VA/Ref2VAのpruned/non-pruned `*_int8_convrot.safetensors`、Qwen INT8 ConvRot、Video VAE INT8/FP16、Audio VAE FP32が存在する。[公開ファイル一覧](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a)

これは「一覧に存在すること」の確認であり、巨大weightの実header/全tensor検証は行っていない。Phase2以降は既存ローカルweightをreadonlyでschema確認する。一般INT8、GGUF、FP8 scaled、GPTQ/AWQ等を同一形式としない。ComfyUIが読むモデルでもtela loaderが対応する名前・dtype・metadataである必要がある。

### Activationとpacking

[native/src/kernels/linear/int8.cu:114](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L114) `quantize_rows`はBF16入力をfloatへ広げ、K方向256要素のConvRotを適用する。rowごとの最大絶対値から `s_x=max(amax,1e-30)/127` を求め、signed code `[-127,127]` とF32 scaleへ量子化する。通常round-to-nearest、weightの再quantにはseed付きstochastic rounding経路もある。

X codesはrow-major `[M,K]`、scaleは `[M]`。`coded_bytes` / `coded_at`（[native/src/kernels/linear/int8.cu:1553](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1553) / [同:1557](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1557)）がコード領域とscaleを256B alignで配置する。Wもrow-major `[N,K]`とF32 `[N]` scale（[native/src/kernels/linear/linear.cpp:34](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/linear.cpp#L34) `weight_bytes`）。特殊なTensor Core interleaveをファイルへ焼き込んだ形式ではなく、kernelが必要なtile/layoutへ読み込む。

ConvRotをRとすると概念的には `q_x≈R(x)/s_x`、`q_w≈R(w)/s_w`。内積は回転基底で計算し、`s_x*s_w`を戻す。Rの規約は[native/src/kernels/linear/convrot.cuh:8](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/convrot.cuh#L8) `rotate_group16`で、group256のtranspose/shared/shuffleと1/16正規化を伴う。原基底の重み復元は [native/src/kernels/linear/int8.cu:276](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L276) `dequantize_rows` の通り **q×scaleの後、逆ConvRot**が必要。単純なq×scaleだけを通常のWとして使うとモデルが変わる。

### GEMMと融合経路

[native/src/kernels/linear/int8.cu:989](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L989) `GemmBase`はCUTLASS Sm80、m16n8k32、signed INT8×INT8→**INT32 accumulator**。row-major WをGEMM Bとしてcolumn-majorに解釈し、epilogueでactivation row scale×weight row scaleをFP32で適用し、biasを加えてBF16へ戻す（[同:1006](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1006)以降）。[同:1623](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1623) `multiply`はshapeとL2に応じdirect/adapterを選ぶが、どちらもVoltaのINT8 TCにはならない。

[native/src/nn/linear.cpp:30](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/nn/linear.cpp#L30)付近の`exec`はnorm/quant/output/gate/LoRAの融合可否を決める。通常GEMMだけでなく、INT8の `multiply_gate`（[int8.cu:1637](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1637)）、`multiply_swiglu`（[int8.cu:1664](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1664)）、`multiply_swiglu_quantize`（[int8.cu:1689](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int8.cu#L1689)）を調べる必要がある。[native/src/nn/mlp.cpp:112](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/nn/mlp.cpp#L112) `use_fused_sq`はshapeによる融合を選び、[同:168](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/nn/mlp.cpp#L168)でINT8直接呼出を行う。[native/src/models/h3/dit.cpp:139](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L139) `should_fuse_gate`もquantized形式に基づく。新backendのcapabilityをこの選択とscratch測定へ一貫して反映しないと、新pathへ切り替えたつもりで既存Sm80 kernelへ入る。

## INT4 / NVFP4の追加事項

DiT INT4は [native/src/models/h3/dit_quantize.cpp:196](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_quantize.cpp#L196) `inspect_w4a4_layer`、[native/src/kernels/linear/int4_quant.cu:1264](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int4_quant.cu#L1264) `layout_weight`を読む。codes U8 `[N,K/2]`、disk scales F16 `[N,K/group]`、group64/128/256、BF16 lowrank up/down、smooth_scaleを保持する。runtimeではscaleを `[K/group,N]`へ並べ替え、smoothをdownへfold（[同:1313](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/int4_quant.cu#L1313) `prepare_weight`）。Hadamard/SVDQuantのresidual補正はユーザーLoRAとは別で、省略すると復元が変わる。generic `linear::dequantize_weight`はINT4でthrowする（[native/src/kernels/linear/linear.cpp:159](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/linear.cpp#L159)）。INT8復元helperをそのまま使えない。

Qwen `WeightPrecision::int4`は [native/src/models/qwen3vl/qwen3vl_weights.cpp:593](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl_weights.cpp#L593) `pack_w4_rows`と [native/src/models/qwen3vl/qwen3vl.cpp:348](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl.cpp#L348) `materialize_weight`で元INT8 codeを圧縮・復元する別形式。`load_w4a8`（[native/src/models/qwen3vl/qwen3vl_weights.cpp:1900](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/qwen3vl/qwen3vl_weights.cpp#L1900)）はSVDQuant schema側である。

NVFP4は [native/src/models/h3/dit_quantize.cpp:218](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_quantize.cpp#L218) `inspect_nvfp4_layer`、[native/src/kernels/linear/nvfp4_quant.cu:674](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/nvfp4_quant.cu#L674) `place_weight`。DiTはComfyUI swizzled scaleを拒否する箇所があり、Qwenの別repackと同一視しない。A8のactivation layoutは[native/src/kernels/linear/nvfp4_quant.cu:628](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/nvfp4_quant.cu#L628) `layout_coded`、native dispatchは[native/src/kernels/linear/nvfp4_quant.cu:650](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/nvfp4_quant.cu#L650) `dispatch_gemm`→sm120 check→120a kernel。scalarのF32/BF16 dequantは存在するが、その存在だけでは全NVFP4 pathのsm70対応にならない。

## LoRA

INT8/BF16 baseへの`:fold`はload時にF32復元→`lora::fold`→再quantし、checkpointを変更しない。[native/src/lora/fold.cu:113](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/lora/fold.cu#L113) `try_fold_gemm`がBF16 cuBLASLtを試し、[同:199](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/lora/fold.cu#L199)付近で不成立なら[native/src/lora/fold.cu:21](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/lora/fold.cu#L21) `patch`のscalar FP32積和+BF16 roundingへ戻る。汎用fallbackは再利用候補だが速度は未測定。

`:branch`は別weight/演算を保持する。[native/src/lora/branch.cu:1285](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/lora/branch.cu#L1285) `detail::bf16_gemm`にはscalar fallbackがある一方、同ファイルのfusionにはBF16 MMA/cp.async/ldmatrixもある。全branchが対応済みとは扱わない。ref branchもこの共通処理を使う。self-contained INT4/NVFP4 checkpointは [native/src/models/h3/dit_weights.cpp:561](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit_weights.cpp#L561) `validate_quantized_checkpoint`でfold/overlayの制約があり、branchを推奨する。初期Phase3で外せないcanonical LoRAは互換branchまたは既存foldの意味保存を先に検証し、無断で重みや設定を変えない。

## V100向けGEMM方式の比較

FP16 Tensor Coreで計算する方式にも、**元のBF16 activationを使うweight-only復元**と、**現行INT8量子化済みdotをFP16 TCで計算**する二つがある。後者はINT8値±127をhalfへ正確に表現し、FP32積和の後にF32 scale/bias/gateを適用する案。回転基底を保つので逆ConvRotは不要で、元activationをhalfにしてoverflowさせる問題も避けやすい。ただしFP32 dotと現行INT32 dotの丸め差はoracleで確認し、同一結果と断定しない。BF16固定投影/refiner、Attentionの値域問題は別に残る。

| 案 | VRAM・転送・帯域 | 計算・逆量子化コスト | 難度・初期判断 |
|---|---|---|---|
| 全INT8重みをFP16へ展開→cuBLAS | 主要4行列だけ35.89GiB。FP16をhostからstreamすると転送2倍 | 展開一回なら償却しやすい | **常駐案は不採用**。32GiB超。host FP16保持+streamは可能性としてあるがPCIe負荷大 |
| 行列ごと原基底へdequant→FP16 cuBLAS | INT8常駐/streamを維持、数百MiBのtemporary | 逆ConvRot・scale・castを行列ごと。Mが大きいほど償却 | 正確性基準候補。ただしactivation scale/range設計が必要。weight-only化で現行activation quant誤差が変わる |
| 回転済みINT8 codes→FP16 TC、F32 scale epilogue | INT8 storage維持、half code temporaryを行列/tileに限定 | inverse rotationなし、code castとF32 epilogue。現行activation quantを保持 | **初期INT8互換候補として先に小probeで比較**。既存Coded再利用。INT32との差・融合入口を検証 |
| tile単位decode/cast→FP16 TC | global全行列temporaryを削減、compact storage帯域を維持 | shared/register内decode、group境界・Volta tile・barrier/fragmentが難しい | Phase4の最適化候補。最初から巨大custom kernelにしない |
| DP4A INT8 | 既存codes/scalesを保持、INT32 acc | TCを使わずpacked integer dot。reduction/epilogueを新規実装 | 数値基準/小M候補。大MでFP16 TCより速い保証なし、sweetで比較 |
| CUTLASS Sm70 / cuBLAS /既存Volta kernelを流用 | 採用kernelのdtype/layout/workspace次第 | FP16 TC+FP32 accは既存libraryに任せられる | 第一候補は既存DenseGemm infrastructureとvendored Sm70。ConvRot、quant schema、epilogueはtela側で接続 |

[native/src/kernels/linear/blas.h:14](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/blas.h#L14) `DenseGemm`はab_type/cd_type/compute/strides/workspaceを持ち、[native/src/kernels/linear/blas.cpp:233](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/kernels/linear/blas.cpp#L233)はdevice+shape+dtype等のalgorithm cacheを所有する。これをFP16入力/FP32出力・accで再利用できるかsweetのCUDA12.9/GCC14環境で確認する。cuBLASLtの初期化は確認済みだが、production shapeのGEMMは未検証。対応algorithmがないshapeだけを扱う場合もsilent fallbackにせず、明示policyとtelemetryを持つ。cuBLASExが必要なら追加library依存を独立して評価する。[cuBLAS12.9 API](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html)

FP16の最大有限値65504を超えるBF16/FP32値はcast時点で破綻する。FP32 accumulatorを選ぶだけでは救えない。zero/小値/大値、scale overflow/underflow、非有限入力、residual/LoRAの相殺を試験し、clampで問題を隠さない。第三者Turing報告は[互換性文書](sm70-compatibility.md#既存事例と取り込み条件)に示すが、sweetではまだ再現していない。

## VRAM使用量とストリーミングへの影響

標準H3の寸法は [native/src/models/h3/config.h:7](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/config.h#L7) 以降、行列定義は [native/src/models/h3/dit.cpp:41](https://github.com/sfumato-ai/tela/blob/32bdd2494f15a87f9dc4b0f4926055c8b72d3280/native/src/models/h3/dit.cpp#L41) `add_block_linears`。hidden=5376、attention width=56×128=7168、FFN=14336、50blocks。

| 行列（1 block） | 要素数 | I8 MiB | F16/BF16 MiB | F32 MiB |
|---|---:|---:|---:|---:|
| QKV `[21504,5376]` | 115605504 | 110.25 | 220.5 | 441 |
| out `[5376,7168]` | 38535168 | 36.75 | 73.5 | 147 |
| fc1 `[28672,5376]` | 154140672 | 147 | 294 | 588 |
| fc2 `[5376,14336]` | 77070336 | 73.5 | 147 | 294 |
| block合計 | 385351680 | 367.5 | 735 | 1470 |
| 50blocks（GiB） | 19267584000 | **17.9443** | **35.8887** | **71.7773** |

scale/header/refiner/embeddings/activations/Attention/ring/LoRA/VAE/Qwenを除外した下限。prunedや別familyでは実checkpoint寸法から再計算する。モデルのファイルサイズをそのままpeak VRAMとはしない。

最大1行列のhalf temporaryは294MiB、既存F32 dequant temporaryは588MiB、両方同時なら882MiBにinput/output/library workspace等が加わる。fc1+fc2の同時half所有は441MiB。global一行列を必ず持つ設計にせず、寿命/tiling案ごとに`nn::Ctx::measure`へ計上する。

既存Ringはnonresident pieceをINT8のまま転送できるため、提案backendではcompute側で必要な範囲だけ展開する。新temporaryの完了前にslotを返さないこと、fc1/fc2 `lease_pair`の同時寿命、copy stream→compute streamのevent依存、resident/streamed切替時のgraph無効化を保持する。展開済みcacheを作る場合はweights/LoRA世代、device、dtype/scale policy、shapeをkeyへ含め、warm SSD書込みを増やさない。

RAM128GBとNVMeはcompact checkpoint/host tailを保持する余地があるが、Qwen BF16全展開等まで併置すると余裕は急減する。pin可能量・OS headroomは別に計測する。PCIe3×16での実効帯域と逆量子化時間を計り、resident prefix・ring・scratchを共同で再fitする。現行24GB/s定数からV100の所要時間を外挿しない。
