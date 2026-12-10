# Phase 2Cへ渡すDense Attention境界

## Phase 2Cの実装済み境界（2026-12-10 JST）

Phase 2B.5のW8A16＋FP32状態は承認済みの主候補。[今回の報告](phase-2c-report.md)が現状であり、以下の2B/2B.5節は設計履歴である。全semantic adapterの完成とは区別する。

`kernels/attn/compat.h` は **finite prepared half / full noncausal / D=Dv128 / MHA** に限定した内部API。`Shape{queries,keys,heads,batches,kv_heads,dim,value_dim}`（後3値を省略すると拒否）、要素単位int64 `View<T>{data,row_stride,head_stride,batch_stride}`、FP32 outputと自然対数LSE `[B,H,Lq]` を受ける。QK/PV、online max/sum/output状態はFP32、PV operand Pはhalf丸め。FP16出力のcastではない。入力scaleは有限・正のFP32値。FP32 QK自体のoverflowを防ぐrange admissionはまだない。

- BLHD、BHLD、fused QKV-strided、head/row方向のpadding、batch、rectangular fullを処理する。重ならないrow-major/head-major viewだけを受け、それ以外のstrideはhostで拒否する。strideの型はint64だが、選択CUTLASS kernelのint32 index上限も検査する。
- 16-byte aligned contiguous BLHDは直接実行する。その他はcaller-owned scratchへpackし、必要ならFP32出力をunpackする。`DensePlan`がdevice・shape・pack policy・scratch bytesを持つ。measure/executeは同じ`carve`を使う。scratch上限の保守的問い合わせは`bytes(shape)`、実際の必要量は`plan(...).scratch_bytes`。directの場合は0。非contiguous QKV・contiguous outputのsquare形では `6*B*L*H*128` bytes（256-byte carve alignmentを加算）。
- plan時だけdevice/architecture照合とkernel attributeを設定する。executeはDeviceGuard、入力/出力/LSE/scratchのspan・alignment・alias検査とlaunchのみ。hot allocation、host sync/download、ATen/Python runtimeは0。任意streamでの同時使用には各呼出専用のscratch/output/LSEが必要。
- payloadのfinite/admitted-rangeはcaller前提であり、GPU値をhostへ戻して検査しない。`scale`のNaN/Inf/0/負値はhostで拒否する。null/misaligned LSE、入力/出力alias、scratch alias、不足scratch、plan作成後のalignment/pack-policy変更も拒否する。
- zero keys/queriesは明示エラー。all-maskedの0/−Inf、causal、GQA、D64/72、異なるDv、segments、prefix、weighted-keyはこの型では提供しない。呼出adapterをまだ接続していないため、既存modelをfull計算へ黙って置き換えない。FP32/BF16 raw QKV→weighted RMSNorm→RoPE→range guard→half、head共通V scaleと復元も **C1未完了gate**。

固定外部sourceは1Cat H3 `d02a050666497ba88c9c048f656f46ae544fc170` とCUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`。CMakeの明示した2 rootが一致・cleanのときだけsm70 allowlistへ追加する。外部コードはrepositoryへ転載しない。必要BSD noticeはbuildの`notices/`へコピーする。modern targetから新TUを除外し、sm70 model capabilityはfalseのまま。

Phase 2Dのcache/graph keyは固定backend＋外部revision、B/Lq/Lk/H/D/Dv、stride/alignment/pack policy、operand/state/output precision、mask topology、device、全binding/scratch addressを含める必要がある。値を書き換えるbufferはaddress/lifetimeを固定する。今回のplanはcacheやmodel graphを実装しない。

## Phase 2B/2B.5の設計履歴

**Phase 2B.5追記:** [同一sweet比較](phase-2b.5-report.md)で長Lの先行WMMAと既存Sm70 CUTLASSを評価した。下記の現行設計契約は保持し、production leaf/adapterは未追加。新しいhalf→FP32 outputとQKV/V lifetimeの提案は末尾へ区別して追記する。[Prior Art](prior-art.md)を2C開始・方式確定の必須gateにする。

2026-12-10 JST、Phase 2Bの設計成果。**この文書は実装契約であり、Phase 2Cのkernel・adapterは追加していない。** sm70 capabilityは全Attentionを未実装として拒否する。

## 現在の接続点

| 所有箇所 | 実際の入力・役割 | Phase 2Cで必要な境界 |
|---|---|---|
| `kernels/attn/attn.{h,cu}` `source` | DiT QKV `[L,3,H,D=128]`、Q/K/V offset `0/HD/2HD`、row stride `3HD`、head stride `D` | BF16 QKVから独立prepare、Dense専用leaf。既存INT8/FP8 prepareを流用しない |
| `kernels/attn/phases.h` `Source` | qkv/normed/centred、QK norm、rope、reuse | semanticな情報は参照可。quantized operands/modern ISAは不採用 |
| `nn/flash.h` `packed_qkv` | `[L,(Hq+2Hkv)D]`、Q/K/V offset `0/HqD/(Hq+Hkv)D`、head stride `D` | Qwen GQAのHq/Hkvを維持 |
| `nn/flash.h` `interleaved_qkv` | `[L,H,3,D]`、Q/K/V offset `0/D/2D`、row stride `3HD`、head stride `3D` | DiTの並びと混同しない。Video/Image VAE用 |
| `kernels/flash/flash.h` `Args` | causal/full、norm、RoPE、segments、prefix、weighted key、kv_out、prepare_only | public引数を保ち、型付き内部adapterへ。`.as_fp16()`だけではsm70対応にならない |
| `models/qwen3vl/qwen3vl.cpp` `attend_lm` | prefixを先にcausal処理しKV保存、その後clip segmentsへprefixを供給 | prefixは全clipから参照可能、clip同士は隔離。cacheの層/slotを保持 |
| `models/h3/video_vae.cpp` / `image_vae.cpp` | segment付きfull、独自norm/RoPE、非128 head dimあり | dimensionはmodel configから渡す。sm70でのlegal tileを事前検証 |

## 内部leafの固定契約

NVCC-free headerに、非所有の `View<T>{data,row_stride,head_stride,batch_stride}`（strideは**要素単位のint64**）、`Shape{batch,q_rows,k_rows,q_heads,kv_heads,q_dim,v_dim}`、`Mask{full,causal}`、segment/prefix descriptor、FP32 logit scale、FP32 key bias、typed BF16 output、workspace pointer/bytesを持つflat引数を置く。dtypeとpointer型を別々の矛盾するflagにしない。half operand leafとFP32 operand leafを別signatureにし、未実装dtypeを明示拒否する。推論専用dropout=0、backwardなし。

Q/K/Vの準備はFP32 norm→RoPE→range判定→layout変換。既存storageとprefix保存はBF16。入力QKVをin-place更新せず、prepare済みbufferを同じstream上に生成する。prefix KVは `[2,Hkv,prefix_stride,D]`、`prefix_stride>=prefix_rows`。GQA mappingは `kv_head=q_head/(Hq/Hkv)`、HqがHkvで割り切れない場合は拒否する。

Q/Kを `Q'=Q·2^-eq`, `K'=K·2^-ek` へscaleしたら、**各QK tileのlogitをsoftmax max/expより前に** `2^(eq+ek)/sqrt(D)` で復元する。head/row/tileごとの指数を明示的に持ち、全行で一定と仮定しない。key bias `ln(weight)` は復元後に加える。QKのscaleをsoftmax後に掛け戻すことは禁止。FP32 logit/softmaxのoverflowや失われる小値が許容契約を外れる入力は、明示FP32計算またはfailとし、clampや無言half化は禁止。

VのscaleはPVの**部分outputの合算前**に復元する。オンラインsoftmaxのrunning max/sum、output accumulatorはFP32。重みPをhalfへ丸める場合は独立の精度barで評価する。BF16 bridgeの「入力をFP32へ展開できる」ことだけでQK/PVの全値域を保証しない。

maskはsoftmax前の `-Inf`。causalは各segment内のquery位置に対しcurrent keys `k_local<=q_local`、prefix全体は可視。異なるsegmentのcurrent KVは不可視。paddingを確率に混ぜず、all-masked queryのoutput=0、LSE=`-Inf`、NaN=0件を独立oracleで固定する。ゼロkey/空segmentは定義済みall-maskedとして処理するか、adapter検証で拒否し、未初期化outputを返さない。weighted keyの0はmask、負値/NaN weightは入力エラー。正の重みはFP32 lnを事前計算する。

## layoutとworkspace

候補Aはstrided BLHDを直接受けるleaf。candidate BはBHLD contiguousへ一度prepareしてから呼ぶ。まず同じprepared値を両方へ渡してkernel差を測る。copy-onlyはidentity layout copyを単独計測し、packed kernel全時間−contiguous kernel全時間をcopy時間と呼ばない。既存Phase 2A値はFP16でnorm/RoPEを含まないのでadapter込みの目標値ではない。

全score N²のallocationは不可。prepared halfの基本容量は `2B·(Lq·Hq·D + Lk·Hkv·(D+Dv))` bytes、FP32はその2倍。別途FP32 output accumulator `4B·Lq·Hq·Dv`、必要ならLSE `4B·Hq·round_up(Lq,alignment)`、row/tile scale、segment/prefix metadata、選択kernelのbounded workspaceを加算する。tile scoreはshared memory/registerだけに置く。workspace上限は選択kernelとshapeから計算し、512MB等の固定成功保証は設けない。

`measure` と実行で同じcarve関数を使い、Ctx scopeをquery出力の最終利用まで保つ。ring由来重み/入力はeventでconsumer完了までleaseを維持する。prefix cacheはadapter scratchと別寿命。streamを跨ぐ共有にはeventが必要。

Phase 2DのWarmShapeKey/GraphKeyにはbackend・dtype・tile/layout・batch/Lq/Lk/Hq/Hkv/D/Dv・mask・segment/prefix topology・prepare precisionを含める。GraphKeyにはstreamと全binding address、scale/metadata address、prefix/cache version、workspaceも含め、shape/precision/residency変更時にgraph/cacheを無効化する。値の可変bufferをkeyから省略する場合はアドレスが安定し内容更新がcapture順に保証されることを明示する。

## 独立Sm70候補と依存

Phase 2A環境と同じ [PyTorch `449b1768`](https://github.com/pytorch/pytorch/tree/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention) を固定してsourceを確認した。`kernel_forward.h`、`gemm_kernel_utils.h`の `DefaultGemmType<Sm70,half_t>` は `8x8x4` Volta MMAを選ぶ。PyTorchのCUTLASS submoduleは `f88806b1e31dfa579842638740216dd41fc6c588`。repo内CUTLASSとの同一性は未確認で、混在を既定にしない。

直接headerをincludeするだけでは独立しない。`kernel_forward.h` は `ATen/cuda/PhiloxUtils.cuh`、`c10/util/Exception.h`、curand、`at::PhiloxCudaState`、`TORCH_CHECK`に依存する。関連headerは `epilogue/{epilogue_pipelined,epilogue_rescale_output}.h`、`gemm/{custom_mma,find_default_mma,mma_from_smem}.h`、`transform/tile_smem_loader.h`、`debug_utils.h`、`gemm_kernel_utils.h` とその推移的iterator依存。`pytorch_utils.h`のdtype→ATen変換とhost dispatch macroは不要候補。

Phase 2Cではdropoutなしのcompile-time specializationからPhilox state/curandを除去し、host検証をtelaのruntime_errorへ移す最小leafをまず別targetでcompileする。license/noticeを残し、必要header閉包をmanifest化してから採用する。PyTorch全体やATen ABIをtelaの依存にしない。BSD-styleのPyTorch LICENSEとBSD-3-Clause CUTLASSの原文を保持する。今回外部sourceのvendoring・旧forkからのcopyは0件で、CLA署名やupstream投稿もしていない。

## 次の限定実装とoracle順

1. `kernels/attn/compat.{h,cu}` と独立source targetでhalf full attention、最小strided view、FP32 softmax/output、no dropoutを実装。ここで初めてkernel候補のheader閉包・sm70 SASS・zero spillsを検証。
2. 小shape FP64 scalar oracleでtail/partial warp、full、causal、GQA、segments、prefix、weighted key、padding/all-masked、head dimsを通す。scale復元忘れとmask方向をmutationで検出。
3. `attn::Source`、`flash::Args`のBF16 prepare adapterを接続。QK norm/RoPEを元の順序で比較し、極端値・相殺を含むFP32 referenceを固定。
4. Phase 2Aと同じL=30801/34457/75626、H=56、D=128、packed/contiguousでwarmup3/5、layout copyとkernelを分離する。TE/VAEの実config形状は別系列。clock/power/ECC・GPU競合・全workspaceを記録。
5. 全model/fusion/graph接続はPhase 2D以降。sm86/89のcanonical品質/graph gateを維持する。Spark/reuse最適化は今回追加しない。

上記は次フェーズの作業提案であり、開始には別途承認が必要。

## Phase 2B.5の見直し案（未承認）

long-LではSM70 WMMAの直接BLHD/QKV-strided入力＋FP32 outputを有力候補とし、short-LのCUTLASS優位を残す。候補選択はshape/layout/precisionを持つ一つのtyped planへ集約し、GPU/モデル判定を各callerへ散在させない。FP32出力のflat signatureをhalf/BF16出力と区別し、dtype flagとpointer型の矛盾を許さない。Qwen/VAE固有shape・任意batch/Dv・weighted-keyを旧forkが全対応しているとは仮定しない。

Vをhead共通scaleでhalf化する場合、全有効keyのpeak確定まで値を保存する。初期候補はfull FP32 packed QKVを保持してprepare後に解放する。容量改善候補はQKVのM chunk出力からQ/K norm/RoPEを直接halfへ書き、**全行のFP32 Vだけ保持**して最後にpeak/castする。単一passで未確定のV scaleを使わない。K chunk別scaleを採るなら、各PV partialを復元してからonline/LSE mergeする別契約・別oracleが必要。

FP32 h/attn/y、prepared QKV、packed QKV/V、GEMM/MLP scratch、prefixのlive setを既存VRAM plannerで計算する。prepare測定のRoPE有無とoutput precisionをmanifestで区別する。GraphKeyには実行precision/layout、scale buffer、prepared weight versionとaddress/lifetimeも含める。

元forkのSm70 kernel、依存を切ったCUTLASS、peisuke Sm70 FA2を同じ測定境界で比較してから2Cのproduction方式を決める。今回はATen/外部kernelをvendoringしていない。license/notice/header閉包、全mask、LSE/all-masked、GQA/prefix/segments、scale復元、spills/3 sanitizers/graphを承認後に検証する。
