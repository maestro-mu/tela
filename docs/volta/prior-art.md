# Volta Prior Art 台帳

## Phase 3B.2 — native TE/VAE/engine（2026-12-11 JST）

開始時read-only照合: [upstream main](https://github.com/sfumato-ai/tela/commit/2a4c37f6116aa1f9122abae6b385699cd616bc7a)、[PR235](https://github.com/sfumato-ai/tela/pull/235) open/head99b976103656b84790ab405c3598e399ec191043（両BUSL1.1）、tlsneo main c032807c53bf0157a551e53007405aa0be8c554e / feature b61a7fbb425650accaa0a1021a055ed4b0e5dd17（Sfumato Source-Available）、1Cat main d04898a6d08f47b35424c79612845780c9133550。TE/VAEに採用方式を覆す更新なし。production1Cat fixed d02a050666497ba88c9c048f656f46ae544fc170の関連BSD3 subtreeとCUTLASS da5e086dab31d63815acafdac9a9c5893b1c69e2を維持。fork source-available実装の新copy/cherry-pickなし。upstream自動merge/rebaseなし。

固定Comfy9e7bef501473f86a55fa6a2a6b8eb651e0f1ceacのQwen TE/stock `vae.py` / `audio_vae.py` / node/postprocessと、native canonical Tokenizer・Config・RMS/linear/attn・Audio VAE・engine lifecycleを実callerまで追跡した。LMは既存W8/W16 FP32 state leaf、VideoはFP16 TC/cuBLASLt FP32 accumulation、Audioは既存FP32 decoderを再利用する。stock Video overlap64とmodern32を区別し、同一latent oracleで74.13dB/SSIM.9999875を実測した。

Native runtimeへPython/Torch/ATenを入れず、既存allocator/format/tiling/tokenizer探索を共通ownerへ抽出。vision D72/prefix/Video encode/ref/LoRAは未実装のblockerとして残し、Prior Art未確認の独自adapterで迂回しない。詳細は[報告](phase-3b.2-report.md)、[identity](benchmarks/phase-3b.2-identity.json)。3B.1人間品質承認を反映し、初回PR準備をNative統合後へ前倒し。W4/Sparkは別PR、今回投稿なし。


終了前のread-only確認ではmainが [`46952b79fe5d3be242ed2567910352296fda29db`](https://github.com/sfumato-ai/tela/commit/46952b79fe5d3be242ed2567910352296fda29db) へ1commit進んだ（#263）。GitHub compare/commit diffを読み、変更はHouse Builderのmulti-canonical-render・5-frame strip/1:1 detail crop視認gate追加14行のみ。native/TE/VAE/ABI/loader変更は0で、実装方式を変更せずmergeもしない。初回PR前にmultiple canonicalとstrip/crop視認を残す。今回toy boatの5frame/detail素材も用意し、単clipで全canonical合格とはしない。PR235/tlsneo/1CatのSHAは不変。

## Phase 3B.1 — decoder境界のみ（2026-12-11 JST）

既存ComfyUI `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` の実 `nodes.py::VAEDecode/VAELoader`、`nodes_audio.py::vae_decode_audio`、`nodes_video.py::CreateVideo/SaveVideo`、`comfy/sd.py::VAE`、`ldm/minimax/{vae,audio_vae}.py`、`model_base.py::MiniMaxH3.process_latent_in/out`、`latent_formats.py::MiniMaxH3AV`、`samplers.py`、`video_types.py::VideoFromComponents.save_to` を確認した。対象12fileが固定HEADと一致することとSHA256を[identity](benchmarks/phase-3b.1-identity.json)に記録した。

採用は既存production nodeへの限定adapterのみ。AV nested順序、carry除去済みのscale1、VAE内mean/std、stock内部tile/chunk、32kHz stereo、標準音声除数、sRGB→BT709 limitedのH.264/AAC muxを両側共通にする。V100でVideo FP16/Audio FP32を実測し、推測でFP32へ変えない。[boundary](benchmarks/phase-3b.1-boundary.json)は実transformのbit一致を確認した。native移植方式の選定・外部kernel探索や取り込みは今回の対象外であり、新たなupstream方式採用はない。

## Phase 3A — full fixed-input DiT（2026-12-10/11 JST）

開始時の公開metadataをGitHub connectorでread-only確認した。upstream main [`281db8b924423e0029c4c15f5a81ea80ae748857`](https://github.com/sfumato-ai/tela/commit/281db8b924423e0029c4c15f5a81ea80ae748857) は2D終了1210246の次で、差はWindows codec_gazer buildのみ。DiT/sampler/loader方式の再選定を要する差ではない。PR235はopen/head `99b976103656b84790ab405c3598e399ec191043`、tlsneo featureは `b61a7fbb425650accaa0a1021a055ed4b0e5dd17`、1Cat mainは `d04898a6d08f47b35424c79612845780c9133550` で既知revisionを維持。upstream merge/rebaseはしない。

現checkoutの `dit.cpp`、`dit_sampler.cpp`、`dit_weights.cpp`、`dit_graph.h`、`sampler.cu` と、既存ComfyUI `model.py`/`model_sampling.py`/`samplers.py`/LCM sourceを実際に追跡した。採用点は一度だけのrefiner、time×modality mapping、text/audio/video packed order、audio carry/scale、独立video/audio final head、exact step-noise LCM、時系列Slots、Ring consumer fence。model-agnosticなSlotsとAdaLN/checkpoint primitiveを既存ownerから共有し、別engineを移植しない。

終了前の再確認でmainが[`2a4c37f6116aa1f9122abae6b385699cd616bc7a`](https://github.com/sfumato-ai/tela/commit/2a4c37f6116aa1f9122abae6b385699cd616bc7a)へ1commit進んだ。比較24fileと`core/check.cpp`、`core/os/proc.cpp`、`core/parse.h`、`models/h3/pipeline.cpp`を読み、Win32 ACP→UTF8のprocess名、wide env/NVML API、canonical UTF8 path、OOM queryの変更と確認した。DiT/GEMM/Attention/sampler方式の差は無い。自動mergeせず、Windows実機/Unicode pathの検証は残gateとする。PR235はopen/head99b9761、tlsneo b61a7fb、1Cat main d04898aのまま。固定production2rootは再度cleanを確認した。

`hf datasets info sfumato-ai/tela-showcase --format json` はcanonical dataset SHA `fdb8cf7b07ecf2451a39a364c461d5e6b4abc86a` を返した。主fixtureは依頼書が許可する既存CC0 toy boat/Eros8stepと明示する。私的output/workflow/history/chatや認証情報にアクセスしない。固定1Cat d02a050/CUTLASS da5e086のclean root・noticeとnativeのTorch/ATen非依存を維持する。終了前確認・実測はPhase3A manifest/報告へ記録する。

## Phase 2D — caller / residency / graph（2026-12-10 JST）

開始upstream main=`d329cc32bbda3ed6bfe16c08a99b9af927209a80`、採用中再確認=`63b97785cdfe28b7f312f81649cd8a60c03e54ca`、終了前再確認=[`1210246cb48f50a7d24c2b3cb9001fd1392fdbe8`](https://github.com/sfumato-ai/tela/commit/1210246cb48f50a7d24c2b3cb9001fd1392fdbe8)。開始時にはPR252 residency planner/host RAM health経路を読み、既存 `vram::Option/pick`、Ring、PinnedUploader、Ctx/Arenaを再利用した。以降の差はprofile_nsys引数検査、v0.5.19 version、MSVC LoRA testのarray includeで、GEMM/Attentionの再選定を要する変更は無い。upstreamをmerge/rebaseしていない。

[PR235](https://github.com/sfumato-ai/tela/pull/235) はopen、head=`99b976103656b84790ab405c3598e399ec191043`で不変。sm75のMMA/fusionをsm70へそのまま転用しない。[tlsneo feature](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17) は同SHA、[1Cat main](https://github.com/1CatAI/1Cat-vLLM/tree/d04898a6d08f47b35424c79612845780c9133550) も不変。production root d02a050とCUTLASS da5e086のclean/SHA/noticesを保持する。旧source-availableコードのcopy/cherry-pickは0。

[llama.cpp ggml-backend.cpp](https://github.com/ggml-org/llama.cpp/blob/758aae5ae0839f5fffb3aafc3bfa3c1da98269b0/ggml/src/ggml-backend.cpp#L2238) `2238–2281,2293–2347,2351–2436`を読み、prefetch inputのevent待ち、copy完了/consumer完了の区別、split前prefetch、reuse前のeventを参照した。終了前masterは[`7de1119facdc7d8184594929e9182774beaf16c4`](https://github.com/ggml-org/llama.cpp/commit/7de1119facdc7d8184594929e9182774beaf16c4)。差分4commitに当該backend fileの変更なし。新schedulerを移植せず既存Ringのconsumer fenceを維持する。

公開canonical dataset metadata SHA=`fdb8cf7b07ecf2451a39a364c461d5e6b4abc86a`を `hf datasets info sfumato-ai/tela-showcase --format json` で確認。新capture/生成は行わず、既存公開Eros captureとRef2VAをhash固定で利用した。nativeにTorch/ATenなし。Torchは独立FP64 oracleとCUPTI計測harnessだけで用いる。[manifest](benchmarks/phase-2d-manifest.json)と[報告](phase-2d-report.md)参照。以下は過去段階の台帳。

## Phase 2C.1の限定再確認（2026-12-10 JST）

Phase2Cは承認済みで、長L方式の再選定/全面再測定はしない。[2C.1報告](phase-2c.1-report.md)、[確定contract](dense-attention-interface.md)を現在の採用範囲とする。開始/終了のread-only metadata確認では次のrevisionに変更がなかった。

| source | 固定/最新確認 | 残契約への影響 |
|---|---|---|
| upstream main / PR235 | `6e629214acb5a4af14f38e0318350225467aea68` / open・`99b976103656b84790ab405c3598e399ec191043` | modern API/callerを基準にする。GEMM再設計/追加warp scaling比較は今回行わない |
| [1Cat H3](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3) | production `d02a050666497ba88c9c048f656f46ae544fc170`、main `d04898a6d08f47b35424c79612845780c9133550` | 現DirectParamsはfull D128/causal=false。既存K128を保持し、MM0/MM1を使うsemantic K64 adapterを分離した |
| [固定CUTLASS41](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/examples/41_fused_multi_head_attention/kernel_forward.h) | `da5e086dab31d63815acafdac9a9c5893b1c69e2` | top-left/bottom-right、causal offset、bias stride、LSE、empty softmaxを実sourceで確認。元output_t=scalar_tのhalf outputをFP32 state/outputと混同せず、tela契約で独立adapterを作る |
| [tlsneo](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17) | `b61a7fbb425650accaa0a1021a055ed4b0e5dd17` | FP32 Norm/RoPE、GQA、prefix/segment/local causal、LSE、V scaleを参照。極小RMSのepsilonゼロ化を再利用しない。コードcopy/cherry-pick0 |
| [peisuke](https://github.com/peisuke/flash-attention/tree/b12f7a818695b6d94b66a327387533822e76670d) / [xormal](https://github.com/xormal/V100-SM_70-Flash-Attn-2-v1/tree/7df63f63ebf5ef59dadd1924bf3ae224e45010f4) | `b12f7a818695b6d94b66a327387533822e76670d` / `7df63f63ebf5ef59dadd1924bf3ae224e45010f4` | 既知Volta対応を確認。causal default/half output等をtelaへ暗黙採用せず、packageを追加しない |

CMakeの固定2 root・clean checkout検査とBSD noticesを維持した。新たな外部runtime依存、外部source/header/binaryのvendoring、CLA署名や外部連絡、upstream merge/rebaseは0。新header closure/SASS/ldd/hashは今回のbuild manifestに保存した。L≤128の非最適化は承認済みの制約であり、方式を保留へ戻さない。

## Phase 2Cの追加確認（2026-12-10 JST）

Phase 2B.5成果とW8A16＋FP32状態は承認済み。[2C報告](phase-2c-report.md)、[最終比較](benchmarks/phase-2c-native32.json)を現在の根拠とし、以下の2B.5節は履歴として保持する。

- upstream mainは開始時・方式選択前とも`6e629214acb5a4af14f38e0318350225467aea68`。2B.5終了`88fe0a5`との差はCLA署名のみで、Attention/QKV/norm/LoRAの追加差分はない。PR235はopen、head`99b976103656b84790ab405c3598e399ec191043`、正式review/inline commentなし。[maintainerの要求](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7560683729)と[投稿者のSOL回答](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7571001560)を読み、本家ROOFLINE_WARLORDのempirical ceiling、cold-L2、0-spillを評価へ反映した。RTX2060の値をV100へ移さない。
- 最新100 tela forkの公開metadataを再確認した。該当名/説明の追加候補は既知の`loktoto/tela-turing`（HEAD`02fb420`、sm75）。GitHub connectorがfork一覧endpointを拒否したため公開APIをread-onlyで使用した。fork全履歴・非公開実装の網羅とはしない。
- peisuke `v100-sm70-support` の最新HEADは指定どおり`b12f7a818695b6d94b66a327387533822e76670d`、CUTLASS submodule`7127592069c2fe01b041e174ba4345ef9b279671`。sweetのCUDA12.9/GCC14/既存torch headerでforward限定build/runが成功した。Sm70 MMA、非ldmatrix load、P shared bufferを実コードで確認。通常FP32 state→half output、rectangular causalはbottom-right、非split空行LSEは+Inf。全機能同一ではない。18 sm70 entry中8 hot spillがあり、長Lの速度でも優位でないため第一候補にしない。root/CUTLASSはBSD-3-Clause、C0のATen/c10依存をtelaへ導入しない。
- tlsneoの`feature/ac922-sm70`は`b61a7fbb425650accaa0a1021a055ed4b0e5dd17`のまま。別clone/build/adapterを再利用し、同じ値とLSEで追加daily/short測定を実施した。旧source-available codeのcopy/cherry-pickは0。

| 追加候補 | 固定source・実コード | 今回の採否 |
|---|---|---|
| [1Cat H3 FlashAttention-V100](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3) | release v1.6.0 `d02a050666497ba88c9c048f656f46ae544fc170`、現main`d04898a6d08f47b35424c79612845780c9133550`とH3 header差分0。`default_fmha.h/fmha.h/prefetch_mma.h`、Q64/K64またはK128、Sm70 FP32 QK/PV/softmax/output state。元APIはcontiguous MHA D128、half output、LSEなし。`UPSTREAM.md`はCUTLASS v4.4.2 `da5e086dab31d63815acafdac9a9c5893b1c69e2`を固定 | sweetで原版halfとnative FP32＋LSE適応版を比較。長L第一候補。263 external header closureを外部rootから参照し、dropout/Philox/ATen/Torchをnative runtimeへ持ち込まない。全semantic採用ではない |
| [xormal/FA2 Sm70](https://github.com/xormal/V100-SM_70-Flash-Attn-2-v1/tree/7df63f63ebf5ef59dadd1924bf3ae224e45010f4) | MIT、`7df63f63ebf5ef59dadd1924bf3ae224e45010f4`。D<=128はCUTLASS Sm70、長KはQ64/K128。reverse/split-Kの主な改善はcausal専用。D256別kernel | ソース比較。独立速度は未測定、遅いとはしない。1Cat H3の同系有望tileを優先してnative測定。package導入なし |
| [llama.cpp Volta](https://github.com/ggml-org/llama.cpp/tree/0bc838c75ca2daedab8791077f954a0b8eff0c15/ggml/src/ggml-cuda) | 指定`0bc838c`。D128 maskless MHAはQ64/K64、128thread、同期KV、Q register。PVは`m8n8k4...f16.f16.f16.f16`、half2再scale。最終FP32 pointerだけではFP32 output stateではない。D72はMMA外 | scheduling参考。数値契約を変更した独立probeなし。LLM decode・他GPUの時間をH3 fullへ外挿しない |

1Cat H3三headerはNVIDIA BSD-3 notice、project追加分もBSD-3。CUTLASS root BSD-3を確認し、不要なCuTeDSL EULA部分は使わない。外部sourceを公開forkへ転載せず、2つの固定・clean checkoutをCMakeで検査する。ビルドbinary用のnoticeを`build-volta-dense/notices/`へコピーする。CLA署名・外部連絡はしていない。

方式を確定できたのはprepared-half full D128 MHAの狭いleaf。FP32/BF16 prepare、scale、mask/prefix/weighted/GQA/他dimは未完了。速い先行より遅いgeneral backendを承認なしで採用せず、sm70 model/full semantic availabilityをfalseのままにする。

## Phase 2B.5の記録

調査日: **2026-12-10 JST**。Phase 2B.5開始 `3f34517469d18dd4e145662f12e7fb217dd8f3f6`。採用判断は[比較報告](phase-2b.5-report.md)、数値・性能は[比較manifest](benchmarks/phase-2b.5-comparison.json)。ここにある推奨は依頼者の最終承認前であり、production仕様ではない。

## 継続gateと検索範囲

各Phase開始時と方式確定前に、upstream main、関連fork/Issue/PR、関連engine、kernelと論文を再確認する。固定SHA、調査日、実コードの根拠、GPU、dtype、数値参照、計測境界、メモリ、license、採否を本台帳へ追記する。速い方式を見送る場合は同一条件での差と理由を示し、承認を得る。既存実装の工数は採否の理由にしない。

今回の検索はGitHub公開repository/source/Issue/PR、upstreamの最新100 fork、Web検索、Hugging Face論文metadata。検索語は `tela V100 sm70`、`tela sm75 Turing`、`MiniMax H3 V100 engine mmh3 h3.c`、`Volta V100 flash attention CUTLASS xFormers`、`Spark-H3 sm70`、`ggml CUDA Volta MMQ`。fork一覧はGitHub connectorがendpointを扱えなかったため公開APIをread-onlyで取得した。最新100件の名前・説明による絞込みで `loktoto/tela-turing` も発見した。fork全履歴・非公開実装を網羅したという意味ではない。

開始時のupstream最新は **`080be7e550db5153d0600aa87cbd686491402f99`**。共通祖先は `32bdd2494f15a87f9dc4b0f4926055c8b72d3280`、開始branchとの相互差は11/14 commits。新しいLoRA、row modulation、共通MMA/convert/reduce、GQA、SwiGLU opt-out、Sparkの変更があり、古いforkのnn層を丸ごと移すと機能を落とす。

終了前の再確認ではupstreamが **`88fe0a5d284ffb1b165908f72ae4e12779c58545`**へ進み、差は11/17 commitsになった。追加3commitはPlato pre-norm calibrator、RelayVSR/SeedVR2、CLA記録。関連するlinear/int8/input/norm/quantize/nn/DiT loader差分を確認した。ConvRot行列そのものは変更0。`Input::gelu_tanh`、FP16/BF16 weight quantizer、BF16 multiply_add、`quant::verify_convrot_256`/row scaleの共通化、half conversion helperが増えている。後続portはこれらのcanonical ownerを再利用し、旧raw-string metadata検査を新設しない。新modelのkernelをsm70で動作すると仮定しない。今回upstreamのmerge/rebaseは行わない。tlsneo HEADも終了前に再照合し、同じb61a7fbだった。

## 固定ソースと選択

| 対象 / 固定SHA | 実装根拠、条件・数値・制約 | License / 今回の判断 |
|---|---|---|
| [tlsneo/tela-v100](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17) `b61a7fbb425650accaa0a1021a055ed4b0e5dd17` | `feature/ac922-sm70` 最新も同SHA。v0.4.10由来。`native/src/kernels/linear/a16.cu`、`nn/linear_a16.cpp`、`mlp_a16.cpp`、`kernels/norm/f32.cu`、`attn/volta{,_prepare}.cu` を追跡。W8A16、W16A16、低bit software decode、FP32 residual/norm/LoRA、prepared snapshots、WMMA online softmax。報告はPOWER9/V100-SXM2 16GB/CUDA12.4、合成activation＋公開実重み、full engine未完成 | 固定treeのSfumato Source-Available Community License v1.0。今回同一sweetで無変更の別cloneをbuild/run。コード転載なし。**W8A16とFP32状態を第一候補、WMMA Denseを有力候補**。数値制約と現main機能差を埋めてから採否確定 |
| [upstream #71](https://github.com/sfumato-ai/tela/issues/71) / 2026-12-10取得 | maintainerは小さい旧GPU portのPRを検討する意向。投稿者はtlsneoのA16がsm75でも動く一方、SM70固有WMMA fragment座標によるAttention不一致を報告。コメントのRTX2060動画時間は別GPU・Spark/LoRA/量子化/キャッシュ条件 | Issueは設計根拠・第三者報告。性能順位やsm70互換の証明にしない。投稿/連絡は行わない |
| [upstream PR #235](https://github.com/sfumato-ai/tela/pull/235) / [head `99b976103656b84790ab405c3598e399ec191043`](https://github.com/wawo-123/tela/tree/99b976103656b84790ab405c3598e399ec191043) | 終了前の公開API再検索で確認。open、`wawo-123/tela:feat/sm75-turing-backend`。32 filesの差分を列挙し、`common/mma.cuh`、`attn/common/ptx.cuh`、`blas_sm75.cu`の実差分を確認。m8n8k16 INT8、m16n8k8 half、ldmatrix、16384超のwarp/block scaleと部分積復元、64KiB対策が入る。RTX2060のtest結果は投稿者の報告 | upstreamと同じsource-available系の変更候補、未merge。sm75命令をsm70へ直接使えない。汎用`arch<800` guardをVolta適合の証拠にしない。±200000 gateとrange対策は本比較にも反映。報告された他GPUの速度/無劣化をsweet実測として扱わない |
| [wawo-123/tela-rtx20xx-sm75](https://github.com/wawo-123/tela-rtx20xx-sm75/tree/f3f26e3c2919b8416e784eb08f7e6715ac8e87d9) `f3f26e3c2919b8416e784eb08f7e6715ac8e87d9` | `blas_sm75.cu`→`attn/common/ptx.cuh`。INT8 m8n8k16、FP16 m16n8k8、ldmatrix、sync staging。BF16 operandをFP32へ展開しwarpのamaxが16384超ならscaled halfの部分積をFP32で復元。late-block ±200000問題に対応。ただし同tileの微小項保持は別問題 | tree LICENSEを保持するsource-available系。sm75コードはsm70に直結できない。range-aware scalingと隔離方法を参照、native INT8 TC/ldmatrixは不採用。sweetでsm75の速度を代用測定しない |
| [loktoto/tela-turing](https://github.com/loktoto/tela-turing/tree/02fb420aaf37dc1d0f93532f2681fb0f81dc884a) `02fb420aaf37dc1d0f93532f2681fb0f81dc884a` | 今回のfork探索で発見。README、最新commit、Turing validationの範囲を確認。native sm75 MMA、scalar Dense/flash fallback、64KiB W4A8 MLP。README自身が単一renderの条件不足、VAEの律速、現revision未独立検証を明記 | BUSL-1.1表記。アルゴリズム/報告のみ参照。V100用高性能Denseの証拠にはしない。未検証の無劣化を約束しない |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0bc838c75ca2daedab8791077f954a0b8eff0c15) `0bc838c75ca2daedab8791077f954a0b8eff0c15` | `ggml/src/ggml-cuda/{mmq.cuh,mmvq.cu,fattn.cu,fattn-mma-f16.cuh}`。Volta専用FlashAttention tile/configとMMA availability判定を実装。小MのMMVQ/DP4Aと大MのTC経路を区別。低bit GGUF block scaleとConvRot tensorwise INT8は異なるcontract | MIT。sm70対応を実コードで確認。低M dispatch、Volta Attention scheduling、software decodeの今後の比較候補。GGML graph/packingをそのままtelaへ追加することは推奨しない。今回同shape microbench未実施、速度は保留 |
| [FasterTransformer](https://github.com/NVIDIA/FasterTransformer/tree/df4a7534860137e060e18d2ebf019906120ea204) `df4a7534860137e060e18d2ebf019906120ea204` | `kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h` にSm70 dispatchが実在する。INT8/INT4 weightのdecode/scaleをGEMM内へ組み込む方式。標準APIはA/scale/bias/Cが同じTで、half TC経路のCもhalf。T=floatはTCを狙わないとsourceに明記。ConvRotと行別exponent/FP32出力の追加境界が必要 | Apache-2.0。**fused decodeの有力比較候補**。今回同shape実測はしておらず、materialized A16より遅いとは判断しない。FP32出力対応と広値域barを満たす限定leafを次の方式確定gateに置く。現A16のweight準備単独costも公開し、除外による有利さを隠さない |
| [vllm-fp8-w8a16-sm70](https://github.com/KumphanartDansiri/vllm-fp8-w8a16-sm70/tree/9e1aa6bc3398c5ea823a80027963709d20ee1974) `9e1aa6bc3398c5ea823a80027963709d20ee1974` | 実Volta向けsoftware FP8 decode。READMEと同梱TurboMindの方式説明を確認。LMDeploy v0.14.0由来のblock128 FP8をregisterで展開しsm70 HMMAへ供給する経路と、CUDA-core fallbackを区別。MoE decode、TP、LLM concurrencyが主な評価条件 | 同梱TurboMindはApache-2.0表記。root/各fileの再利用権利確認は未完了、転載なし。tensorwise ConvRot INT8ではないため、その速度やtoken一致率をH3大Mへ換算しない。fused decodeとload時の明示backend選択を参考にする。sweet未測定 |
| [vLLM](https://github.com/vllm-project/vllm/tree/6886c6a90947e96cc31fcfd68ad7c9e03e534612) `6886c6a90947e96cc31fcfd68ad7c9e03e534612` | [現行quantization表](https://docs.vllm.ai/en/stable/features/quantization/)はVoltaにGPTQ/bitsandbytes/GGUF等を区別し、AWQ/Marlin/INT8 W8A8をVolta対応としない。サポート表自体は変更されるのでpackage/commit/実operatorを確認する | Apache-2.0。format別dispatchとunsupported拒否を参照。CUDA対応をnative INT8 TCの証拠にしない。stock vLLM全体をtelaの依存へ追加しない |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/1f843098c1f25f432846aa7e4fc11011b53ff51c) `1f843098c1f25f432846aa7e4fc11011b53ff51c` | GGML submodule `5db9ef67837ac4595b7d1470ef8070bf6c69b0f3`。H3/GGUF/offloadとFP32 graph stateは有用な全体設計。独自 `src/core/cuda/bf16_gemm.cu` は **Sm80 BF16 TC**、`i8_gemm.cu` の専用高速箇所はsm89。CUDA対応表記だけでこれらをV100用と分類しない | MIT。既存engineを使う代替案として維持。GGUF化と異なるquant/step/品質を伴う公開V100 renderを同条件tela速度へ換算しない。今回は重み変換・full renderを行わない |
| [mmh3](https://github.com/mmh3-org/mmh3/tree/63594b5070ac7a83403418362c759aab006e207f) `63594b5070ac7a83403418362c759aab006e207f` | Rust engine、CUDA/Metal。`crates/mmh3-cuda/build.rs` 既定sm120f/sm89。`kernels/attention.cu` と `tensor_core.cuh` はTMAまたはcp.async、ldmatrix、m16n8k16。strided QKV/GQAとworkspace設計は参考になるが、そのままsm70では動かない | MIT。ホスト/stride/streaming設計を参照。V100実績または今回の速度候補とはしない |
| [h3.c](https://github.com/antirez/h3.c/tree/8974cc055ea9c02fcd14cc27dfda3e1027c05153) `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | Apple Silicon/Metal、H3 block parityとstreaming、native INT8 MLP/FP32 accumulation。READMEとtreeを確認。CUDA forksの存在と本体のsm70対応は別 | MIT。parityの段階分けとbounded streamingを参照。Metal時間をV100比較に流用しない |
| PyTorch Sm70 CUTLASS FMHA [`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`](https://github.com/pytorch/pytorch/tree/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention) | sweetの既存PyTorch2.10.0+cu126。FP16 QK/PV、FP32 accumulation/online softmax、strided operands、FP16 output。FP32入力候補もPhase2A測定済。CUTLASS submodule `f88806b1e31dfa579842638740216dd41fc6c588`。全head・同一QKVで今回再比較 | PyTorch BSD-style、CUTLASS BSD-3-Clause。**依存を切ったDense leafの第一比較基準**。ATen/Philox/curand/exception header閉包は[設計](dense-attention-interface.md)。tela runtimeへPython/ATenを追加しない |
| CUTLASS/CuTe Sm70 / latest [`53cf432ba9159479f80a175964ba06265c1e41a7`](https://github.com/NVIDIA/cutlass/tree/53cf432ba9159479f80a175964ba06265c1e41a7) | repo vendoredの `cute/arch/mma_sm70.hpp`、`cute/atom/mma_traits_sm70.hpp`、`cutlass/arch/mma_sm70.h`、Sm70 iteratorsを確認。Sm70 8x8x4 FP16/FP32が使える。新しいCuTe/SM80+ FMHAを名前だけで互換と見なさない | BSD-3-Clause。materialized A16間ではcuBLASLtが先行相当。fused decodeとの優劣は未測定で、今回custom GEMM本実装はしない。W prepare単独の小さい時間だけで、GEMM内のweight traffic削減余地を否定しない。Attention用header閉包/tile比較も承認後のgate |
| xFormers旧CUTLASS FMHA / PyTorchに取り込まれた系列 | `memory_efficient_attention`のsm70系はFlashAttention-2 modern backendとは別。今回PyTorch固定copyで実機比較し、旧xFormersの別package導入は重複を避けて行わない | BSD系のnoticeを個別確認してから再利用。最新packageのCUDA対応だけでVolta operatorの存在を仮定しない |
| [peisuke/flash-attention, v100-sm70-support](https://github.com/peisuke/flash-attention/tree/b12f7a818695b6d94b66a327387533822e76670d) `b12f7a818695b6d94b66a327387533822e76670d` | `setup.py`のsm70-only、`kernel_traits.h`のSM70_8x8x4と非ldmatrix copy、PV shared-memory P buffer、`flash_fwd_launch_template.h`のregister/SMEM制約とtile縮小を確認。README表記だけの対応ではない | BSD-3-Clause。**有望な追加候補として保留**。今回sweetでビルド/実測していないため「遅い」「動かない」とはしない。主要比較は実行可能なtlsneoと既存CUTLASSを優先。2C方式確定前にhead128 forwardだけの隔離buildと同一shape測定を行う |
| [AlexWortega/flash-attn-volta](https://github.com/AlexWortega/flash-attn-volta/tree/50328e4de51084347400a98e1c6d9b05e01e792f) `50328e4de51084347400a98e1c6d9b05e01e792f` | Triton2.3向け独自forward。検索で発見。現在sweetのPyTorch/Triton環境を置き換える必要性とkernel/source/licenseの全確認が残る | 探索候補。コード再利用権利の確認未完了、転載・install・性能主張なし。native zero-Python候補とは分ける |
| [rwashy/H3-V100](https://github.com/rwashy/H3-V100/tree/d379befa5d1699a238af582976fece2627620379) `d379befa5d1699a238af582976fece2627620379` | ComfyUI V100 mixed precision、prepared-weight reuse、audio FP32 ranges、SOL/Flash。`qk_native.py`はFP32 weighted QK norm＋split-half RoPE、`flash_attention.py`と`sol_attention.py`は既存Comfy MODELへの局所patch。treeにはWindows cp312 `.pyd` がある一方、主要native operatorの再build可能source閉包を確認できない | root GPLv3。Python側設計と不具合報告を参照。主要binaryはLinux sweetへ直接loadできず、当該binary実測は欠測。外部code/binaryを本repoへ転載しない |
| [Spark-H3](https://github.com/zechengtang/Spark-H3/tree/ca1c187bd2954564a6da55ac19b841820b4b3db9) `ca1c187bd2954564a6da55ac19b841820b4b3db9` | `h3_sparse_attention/README.md`はSM80/86/89/90/100/120 dispatch、未対応archをreblock前に拒否。BF16 B,L,H,128。route/reblock/global-anchor summary/LSE merge、exact context、dense warmupを確認。標準公開系列にsm70 production pathを今回確認できない | Apache-2.0、同梱kernelの別noticeも確認が必要。**未測定の将来候補**。GPU CUDA対応とVolta対応を混同しない。仕事率とrouting/summary/reblock費を含む感度だけを更新する |

## W8A16の数学とソース比較

現在のConvRotは標準Walsh-Hadamardとは異なる符号規約を持つ。4×4行列 `B[i,j] = (i+j==3 ? -1 : +1)` の4重tensor productを `R=B⊗B⊗B⊗B /16` とする。`R=Rᵀ`、`R²=I`。256幅tileごとに適用しKは256の倍数。canonical `native/src/kernels/linear/convrot.cuh::rotate_group16`を独立prototypeも再利用し、FP64 referenceは符号行列から別に構成する。

row-majorの数式は `W_hat = diag(s_w) q_w R`、`x_rot=xR`、`y=x_rot q_wᵀ diag(s_w)+b`。W8A16は `a=half((xR)2^-e_x)`、`q=half(q_w)`、FP32 dotを `s_w 2^e_x` で復元する。INT8 codeは-128もhalfに正確に表現できる。先行方式の `e_x=max(frexp(amax(x)).exp-11,0)` は回転前にmaxを2048未満へ抑え、正規化H256の絶対値bound32768を得る。scaleはfrexpのmantissa/exponentへ分解してepilogueで復元し、先に大きいscale同士を掛けて不要なoverflowを起こさない。

W8A8は別途activationを127段階へ量子化し、整数dot、FP32 row/column scale、bias、BF16 RNEを行う。**weight-only referenceへの誤差**と**そのW8A8実出力との差**を別々に記録する。整数dotの非一致だけでW8A16を棄却しない。一括FP16 code-dotのPhase2A誤差11216を、元activationを保持するW8A16の誤差として引用しない。

先行 `prepare_weight` は1行列/必要LoRAのimmutable snapshotであり、モデル全体のhalf展開ではない。M4096 chunk、tailを処理し、FP32出力へscale/biasを適用する。warmはsnapshot準備を除き、cold projectionはsnapshotを含むがdisk/H2D/allocatorは別。snapshotのarena、device、stream、weight-versionをcallerが所有する。今回の比較もこの境界を使う。

## FP32状態・正規化・Attentionの採用条件

- FP32 hidden/residual/norm/gate/bias/LoRAを使い、checkpointとprefixのBF16 storageは維持できる。`Tensor<T>`と`Ctx::alloc<T>`は既にfloatを扱う。core allocatorやpublic C ABIを作り直す必要はない。
- 先行normはpeak-scaled二乗和と `epsilon/peak²` で1e30のoverflowを避けるが、`variance==0 ? 0 : rsqrt(...)` は極小RMS入力まで0にする。独立prototypeは**epsilon込みの分母**で判定する。subnormal lossを大きいrowのrelative L2へ埋めない。
- Q/Kはweighted RMSNorm→RoPE→halfで、normalization後にhalfで表現できることが条件。norm weight/RoPEで再びhalf範囲を超える場合はguardが必要。scaleのあるQKはsoftmax前に復元する。先行Vは全有効keyのKV headごとにpeakを取り、共通scaleをPV出力へ復元する。key shardごとにscaleが異なればLSE merge前の各partialへ戻す。
- tlsneo WMMAはBM128/BN64、8warps、16×16×16 WMMA、FP32 logits/online max/sum/output、half P/V。SM70固有fragment座標に依存する。D64/72/128、strides、GQA、causal/valid/ranges/prefix/LSEを扱うが、任意batch・別Dv・weighted-key biasまで現main契約を覆うわけではない。
- full FP32 QKVを保持する方法と、chunk QK prepare＋full FP32 V保持の方法を区別する。全keyのV peakは最終chunk前に確定しない。単一passで全Vをhalfへ確定できるという仮定は置かない。[契約案](dense-attention-interface.md)と[容量モデル](performance-model.md)へ反映する。
- old forkのFP32 nnは現mainの`row_mod`、LoRA row offset/Kronecker/swapなどの契約を満たさない。Qwen visionのFAST_TF32、LM prefix/GQA、VAEの各dtypeも個別gateとする。旧nn層の一括移植は推奨しない。

## 低bitとSparseの補足

tlsneo A16はConvRot W4、group INT4、FP8 E4M3/E5M2、NVFP4 software decode、Walsh16/64/128/256、SVD/smoothと低rank correctionを同じsnapshot境界へ寄せている。Voltaのnative INT4/FP8/NVFP4 TCを使っているわけではない。decode後のhalf再量子化、group-scale配置、元基底LoRA/SVD順序、scratchが方式ごとに違う。今回実装を増やさず、将来も`Encoding + Rotation + typed input/output + prepared weight`の境界を共有する方針を推奨する。

[FlashAttention論文](https://arxiv.org/abs/2205.14135)のHBM/SRAMを意識したtile化・online softmaxを基準に、N² score materializationは避ける。論文のA100等の速度をsweetへ換算しない。Sparkはexact枝、summary、routing、reblock、dense warmupを含む別の品質/性能問題である。今回の探索範囲で公開sm70実装を確認できないことは、存在しない証明ではない。

## Phase 2B改の固定sourceと方式判断（2026-12-10 JST）

開始時・方式判断時にGitHub connector/gitで再確認した。upstream mainは`6e629214acb5a4af14f38e0318350225467aea68`、[PR235](https://github.com/wawo-123/tela/blob/99b976103656b84790ab405c3598e399ec191043/native/src/kernels/linear/blas_sm75.cu)はopen/head`99b976103656b84790ab405c3598e399ec191043`。当該blobは`021e471373adef137d90cdb208be7a605e6e01f3`、BUSL-1.1。CTA K32 stagingとoverflow判定、16384/amax、K tileごとのFP32 partial復元、common MMAのwarp scalingを確認した。`ldmatrix/m16n8k8`をSm70へ直接使わない。row versus K32の限定独立probeを行い、同一tileのwide rangeは別問題とする。source copy/cherry-pickなし。

[tlsneo](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17)の対象branchは既知SHAから更新なし（mainは`c032807c53bf0157a551e53007405aa0be8c554e`）。旧source-available licenseを再確認し、既存別cloneを無変更で比較した。[1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d04898a6d08f47b35424c79612845780c9133550) mainは`d04898a6d08f47b35424c79612845780c9133550`、使用固定版は`d02a050666497ba88c9c048f656f46ae544fc170`。`default_fmha.h`は同一blob`3036058d46bfe309e0ecd4e472a35878e824d141`、使用subtreeはBSD-3-Clause。承認済みleafを更新しない。

[FasterTransformer](https://github.com/NVIDIA/FasterTransformer/blob/df4a7534860137e060e18d2ebf019906120ea204/src/fastertransformer/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h)は`df4a7534860137e060e18d2ebf019906120ea204`、当該blob`625536344c6a37510c97f6d477bae7dbb5c488e5`、Apache-2.0。CUTLASS submoduleは`cc85b64cf676c45f98a17e3a47c0aafcf817f088`、BSD-3-Clause。Sm70 fpA_intBはLDG後STS前のdecode、row-major K×N、+128と4byte内1/2交換、half scale適用、元half outputを確認した。外部headerを変更せず独立FP32 epilogueをinstantiateし、half scale1＋外部FP32 scale/bias境界で実機probeを行う。**compile成功だけをFP32出力の精度合格としない。** 未合格probeの時間は方式選択に使わない。確定結果は[比較報告](phase-2b-rework-report.md)。外部kernel/header/binaryは本repoへ転載せず、benchmark adapterだけを保存する。

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3) current masterは`40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3`、MIT。以前の固定版と比較して今回関連する`mmq.cuh`（blob`009ac67907a1006dd389ef044d14f38c826171a8`）、`mmvq.cu`（`b5ad3f5bbabcc7ab193cd75b772e3ac861ff37bf`）、`ggml-cuda.cu`（`eeb6d076f7d92dda6aa60681a3d28c1bb372ea22`）は変化なし。Volta half compute→FP32直接出力を参照した。MMVQのQ8_1 activation量子化/GGUF block quantはW8A16/ConvRot同等置換にしない。Stream-Kの条件付きscratchと同一stream順序、OOM時cache/graph invalidationはlifetime設計の参考とし、global device syncをhot pathへ持ち込まない。

採用した共通原則は、immutable compressed sourceと1行列snapshotの分離、同一streamでのdead buffer再利用、直接FP32 output、事前capacity候補比較である。旧forkの狭いAPIへrow_mod/LoRA/CFG/window契約を戻さない。外部依存のproduction配布、notice/CLA、upstreamへの投稿は今回実施していない。

### 権利と再現性の継続

コードの参照、アルゴリズムの独立prototype、コードの再配布は分ける。今回の外部forkは変更せず別cloneで実行し、repo内adapterはその公開関数を呼ぶだけである。外部kernel/source/binary/重みを本branchへcopy/cherry-pickしていない。依存をproductionへ入れる段階では該当固定treeのLICENSE/noticeと追加部分の権利を再確認する。疑義のあるコードを転載できないことを、アルゴリズムを比較から外す理由にしない。

## Phase 2C.2 — 数値契約の再照合（2026-12-10 JST）

upstream main `6e629214acb5a4af14f38e0318350225467aea68`、PR235 head `99b976103656b84790ab405c3598e399ec191043`、tlsneo feature `b61a7fbb425650accaa0a1021a055ed4b0e5dd17`、1Cat固定版・mainは前回から変更なし。開始時の公開metadataと実コード・テスト・maintainer発言を再照合した。[数値契約台帳](numeric-contract.md)にrepo/SHA/file:line、適用演算、上流必須／先行例／独自guard、runtime／oracle／診断の対応表を保存する。

upstream DenseのSage誤差＋BF16 floor、Flashのdtype別FP64 bar、GEMMの量子化floor、graph bit-exact、canonical PSNR/SSIM gateを一律のabsolute runtime guardと混同しない。旧Phase2C.1のV変換`.001`、relative narrow、QK/PV conservative boundはfork独自であり、strictに保存して通常policyから分離する。実測結果・未実施gateは[2C.2報告](phase-2c.2-report.md)を参照。先行実装の速度・品質を未実測のtela trajectoryへ転用しない。

## Phase 2C.3 — scale と kernel 選択の分離

開始時のupstreamは`6e629214acb5a4af14f38e0318350225467aea68`。採用判断時にはmainが`4de9be3007b843b547341c800af728b5ae0afe4a`へ進んだためfetchして差分を確認した。追加はCLI/docs/Houseであり、Dense kernel・golden capture・数値oracle・CODING_STYLEには差分がない。ブランチへmerge/rebaseしていない。tlsneo main=`c032807c53bf0157a551e53007405aa0be8c554e`、1Cat main=`d04898a6d08f47b35424c79612845780c9133550`、Sage mainは以下の固定版と一致した。

| 固定source・該当箇所 | 数値契約とHW | 採否・今回の実証 |
|---|---|---|
| [tlsneo b61a7fb](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/src/kernels/attn/volta_prepare.cu#L27) `volta_prepare.cu:27–28,31–42,82–97,137–156`、`volta.cu:112–229` | 全valid keyのV head peak、`max(peak/32768,FLT_MIN)`、half V、FP32復元。Q/KはNorm/RoPE後に直接half。WMMA16×16×16、FP32 QK/online softmax/output。V scaleはleaf選択と独立 | 旧source-available tree、無断copyなし。既存別cloneのnative WMMAを**同じ9件**で実行。postNorm captureに再Normを掛けず、公開prepareのV式で独立packしleaf＋restoreを測定。native prepare込みの時間とは称さない |
| [1Cat d02a050](https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L443) `fmha.h:443–478,846–880,908–940`、`default_fmha.h:78`、`prefetch_mma.h` | Sm70 Q64/K128、head index、FP32 score/softmax/output accumulator、P half。softmax前にscale×log2(e)、output iteratorをFP32へできる。rowごとに異なるK scaleの復元は元full leafにない | BSD-3-Clause subtree＋CUTLASS固定`da5e086dab31d63815acafdac9a9c5893b1c69e2`。外部headerは無変更。Vは既存出力検査で戻し、Q/K flagでleafを選ぶ方式を採用。root HEAD/clean・notices検査を維持 |
| [PyTorch 449b176](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L98) `kernel_forward.h:98`ほか、CUTLASS`f88806b1e31dfa579842638740216dd41fc6c588` | Sm70 half/float efficient SDPA、FP32 online state、half inputではhalf output。functional APIはLSEを公開しない。standalone CUTLASS FMHAも同じ系列の比較候補 | BSD-style/BSD-3-Clause。同9件のhalfとFP32をEFFICIENT_ATTENTIONに固定して実行。Torch/ATenをnativeへ追加しない。別standalone製品版の移植は重複するため見送る |
| [peisuke FA2 b12f7a8](https://github.com/peisuke/flash-attention/tree/b12f7a818695b6d94b66a327387533822e76670d) `kernel_traits.h`、`flash_fwd_launch_template.h` | Sm70 MMAと同期load、shared P、FP32 state、half output/LSE。modern FA2のsm80命令をVolta対応と混同しない | BSD-3-Clause。既存隔離buildで同実QKVを追加比較。過去の8 hot spillと性能上の不採用判断は履歴として残し、今回は実入力の比較値を別保存 |
| [llama.cpp 758aae5](https://github.com/ggml-org/llama.cpp/blob/758aae5ae0839f5fffb3aafc3bfa3c1da98269b0/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L1151) `fattn.cu:829–836`、`fattn-mma-f16.cuh:895–918,984–996,1151–1158,1252–1291,1799–1817` | Volta QK FP32、PV/再scale state half2、P half2、最終FP32。FP32 outputだけでFP32精度を意味しない | MIT。採用判断時のmasterを再確認。`fattn.cu`、MMA/common/tileの4fileは旧固定`40bf3642...`とbyte-identical。LLM用GGML graph/half PVを本実装へ持ち込まず、scheduling/precision比較として参照 |
| [Sage eed55af](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L39) `quant_per_block.py:39–49,81–98`、`attn_qk_int8_per_block.py:45–68,118–123`、`core.py:250,285` | Q128/K64、Q温度×log2(e)をamax前に適用、127 scale、sign×.5後truncate。INT32 QK、FP32 softmax、P half、tile PV half→FP32加算。API入力half/BF16。sm70にnative INT8 TCなし | Apache-2.0。数学的独立比較を二つの事前固定tierで実施。実Sage kernelと公式fixtureはNot run/Volta HW制約。量子化方式を無視したBF16入力floorだけをSage基準と呼ばない |
| [cuMpSGEMM 42dd92e](https://github.com/enp1s0/cuMpSGEMM/tree/42dd92ea1c0e3d603bbb3f8f354f53e0967a9f4b) `CMakeLists.txt:17`、[wmma_extension 03772a7](https://github.com/wmmae/wmma_extension/blob/03772a7ff08220185fae81487513e885e6962759/include/wmma_extension/tcec/tcec.hpp#L413) `tcec/detail/scale.hpp:8–16`、`tcec/tcec.hpp:413–433` | residual×2048、hi×hi＋lo×hi＋hi×loの3 product。Volta WMMA16×16×16は利用可能だが、cuMpSGEMM本体の既定sm80やMMA16×8×16はそのまま使えない | MIT。全headに3 productを課す既定案は見送る。実測で必要ならK側/例外headに限定する候補。既存Sm70 MMAでの独立probeを優先し、外部sm80 libraryを移植したとは称さない |

[Markidisら](https://arxiv.org/abs/1803.04014)のprecision refinementと、[Ootomo/Yokota](https://journals.sagepub.com/doi/abs/10.1177/10943420221090256)のrounding/error correctionは、値域scaleと仮数補正が別問題であることを検討する基準にした。[Tensor Core数値挙動の研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7959640/)も参照するが、論文だけから今回のHMMA誤差を断定しない。実packed operandのQK probeとFP64参照で原因を調べる。

上流Denseの実際のbarは`native/tests/l0/kernels_attn_dense.cpp:136–151`の**per-head** `Sage error + BF16 output floor`。`native/tools/capture/attn_goldens.py:192–204`は既にcenteredなBF16 Kに`smooth_k=False`を使う。独自のrow `.004` やprepared LSEを、この公式barに含まれる条件として扱わない。詳細は[数値契約](numeric-contract.md)へ分離した。

全候補の実9件比較は[peer実測](benchmarks/phase-2c.3-peers.json)、native A/Bは[Attention](benchmarks/phase-2c.3-attention.json)、数学・誤差分解は[precision](benchmarks/phase-2c.3-precision.json)と[raw tier](benchmarks/phase-2c.3-raw-tier.json)。peerのleaf＋cast/restoreと、nativeのtransform/range/dispatch/check/finish全invocationを区別する。LSE非公開のSDPAにLSE合格を加算しない。

外部kernel/source/binary/モデル/生tensorはcommitしない。tlsneo cloneの未追跡build/configure logは既存物でsource変更ではない。1Cat/CUTLASS/FA2 rootはclean。固定root、model/capture/binary/log hashを[manifest](benchmarks/phase-2c.3-manifest.json)へ保存する。
