# Phase 3B.2 — Native TE/VAE / CLI・C API統合報告

2026-12-11 JST。対象 `feature/volta-sm70`。依頼branchを `591cc57` から `0242d9a` へfast-forward同期して開始した。実行環境はsweet V100-PCIE-32GB、CUDA12.9/GCC14、専用 `/home/mune/tela-phase3b2`。既存dirty checkout、モデル、ComfyUI、venv、driver、常設serviceは変更しない。

1. **通常native動作:** raw promptから通常`tela render`とABI v5 `libh3.so`で、640×1152・141frame・24fps・seed702026、Eros INT8、Dense CFG1/LCM8、generated stereo audioを実生成した。TE・DiT・Video/Audio VAEはすべてC++/CUDA、runtime Python/Torch/ATen/ComfyUI依存なし。
2. **同一入力品質:** native TE vs確定positive `[91,5120]` はrelL2 `1.25483436e-4`、cosine `0.99999999257`。同一3A native latentのVideo decoderは全141frame PSNR **74.1300 dB**、平均SSIM **0.999987512**、AudioはrelL2 **1.1310e-6**。新nativeの人間による視聴承認は未取得。[mandarin視聴入口](../../work/volta/phase-3b.2/review/index.html)、[full-native CLI](../../work/volta/phase-3b.2/review/full-native-cli-final.mp4)、[同一latent比較](../../work/volta/phase-3b.2/review/same-latent-side-by-side.mp4)。
3. **実性能:** 最終CLI process wall **450.6637秒**、TE **2.699秒**、DiT **413.815秒**、Video/Audio decode合計 **31.975秒**（clip wall450.103821秒（render＋mux）、OS cache warm）。初回CLIは451.50秒。C API初回451.072秒・warm447.952秒は検査/mux込み。観測CUDA total-used peak **27.455 GiB**、NVML process peak **27456 MiB**。500～600秒目標を下回る実時間を確認した。同品質2倍の最終認定は新native視聴/canonicalと同条件Comfy再測定を残す。
4. **回帰・安全性:** modern Release build/CPU54/54、SM70 Release/ASan各10/10、Python92/92・品質5/5、mutation85/85。WSLのCPU LSanは後述のdriver起因10件Failを残す。W8/W16・Volta Attentionの現行数学を維持し、ABI structと20export一致。modern既存hot spill4はFailのまま、追加kernelによる新規spillなし。連続2本・queued cancel→retry・cache・bit exact output・warm free復帰を実共有libraryで確認。新sanitizer/mutation最終結果は[検証manifest](benchmarks/phase-3b.2-verification.json)。
5. **初回PR判断:** raw T2VAのnative coreは成立した。Phase3B.2全機能/全gate完了やmerge-readyとはしない。ref/vision/prefix/Video encode/LoRA/CFG2、公式canonical/golden、dual modern GPU・Windows等を残す。追加高速化を必須条件にせず、このcoreを保存し、初回PRの対応範囲を確定する準備へ進める状態を提示する。W4A16とSparkは別PR、今回の開発・upstream PR投稿は行わない。

## 実装とPrior Art

通常engineのownership/error/cancel/media/C APIを再利用し、SM70 source closureだけを別family実装へ接続した。旧限定fixture runnerをtyped span入力へ分離し、fixture file保存は診断overloadに残す。device0固定と必須file出力をproduction境界へ持ち込まない。[native-pipeline.md](native-pipeline.md)にstage・support matrix・build/CLI/C API再現手順を記載した。

`RmsNorm/LayerNorm`、Qwen Config/KeyPrefix、checkpoint format検査、prompt encoder依存部、modern precision選択、plan option parser、tokenizer探索、video tiling/blendをcanonical ownerへ抽出した。modernの関数本体・既定overlap32・実L2 tuningを維持する。新FP16の保守的shape boundsをmodernへ適用しない。native FP16指定はmodern側でload前に明示拒否する。

- **TE:** 既存INT8 ConvRot storageを直接融合uploadし、F32 activation/state・A16線形とcausal GQA D128を使用する。Q/K weighted RMS・MRoPE・gate/up順を保持。LMだけをGPUへ載せ、encode後にweights/scratch/pinsを解放する。全prompt host cacheを使い、未実装のprefix reuseを称さない。
- **Video:** fixed FP16 checkpointをFP16 storage/activation・cuBLASLt FP32 accumulationでdecode。D64 interleaved QKV、partial24-pair RoPE、36 transformer blocks、SwiGLU/residual/mean/std/temporal tiling/blendを保持する。halfへ狭める実overflowと、clamp前のNaN/Infをfatal statusで検知する。
- **Audio:** 既存FP32 DAC/BigVGAN decoderをsource closureへ含めた。新D256代替kernelは不要だった。video/audio encode・ref packは今回通常pipelineへ接続していない。

[Prior Art](prior-art.md)はupstream main `2a4c37f6116aa1f9122abae6b385699cd616bc7a`、PR235 head `99b9761`、tlsneo `b61a7fb`、1Cat main `d04898a`、production fixed1Cat `d02a050`/CUTLASS `da5e086`を再確認した。終了前mainは`46952b79fe5d3be242ed2567910352296fda29db`へ1commit進み、Houseのmulti-render/5frame+1:1 crop gate追加だけとdiff確認した（native変更0、mergeなし）。Comfy固定`9e7bef5`の実stock TE/VAE/tiling/audio境界を読み、既存nativeのnorm/linear/attn/allocatorを再利用した。source-available forkからの新規copy/cherry-pickは0、既存BSD3/CUTLASS noticesを維持し、upstream merge/rebaseをしていない。

## 品質の分離

| 比較 | 実測 | 意味・制約 |
|---|---|---|
| real uncached TE91×5120 | relL2 .0001254834、cosine .99999999257、maxabs .544921875、native RMS25.605151/reference25.605914 | 確定positive `inputs.safetensors::text_states`。negativeのzero captureで比較しない |
| real tokenization | stock MiniMaxH3Tokenizerと91 IDs全一致、native positionsはstock pure-text arange契約に全一致 | stockはCPU-only、model/CUDAをloadしない。新downloadなし |
| tiny2-layer TE | W16/W8、GQA、3-axis positions、all-output FP64、release/reload | 融合Q/K/V・gate/up・norm・RoPEの局所oracle。実32B層別activation比較の代替ではない |
| same-latent FP16 video | global74.130016dB、frame最低73.024241dB、SSIM平均.999987512/最低.999984512 | `[141,1152,640,3]` 全画素・全frame、first/last/temporal差分/finiteを保存 |
| same-latent FP32 audio | relL2 1.1310015e-6、maxabs約5.22e-8 | `[1,2,188000]`、32kHz、5.875秒、stereo。RMS .006539425、peak .036748704、clipping0、波形/STFT比較 |
| full-native CLI/C API | 141frame・非blank/非frozen、finite latent/PCM、非zero/非clipping音声 | 通常tela noiseはComfyとbit一致を仮定しない。全pipeline差をVAE許容差へ転用しない |

Videoの初回診断はmodern既定overlap32を使いPSNR43.3187dBだった。stock実constructor既定64を確認して修正し、同じlatent・重み・resolutionの再decodeで74.13dBとなった。43.3dBを最終合格値として扱わない。modern既定32は変更しない。Audio latentは3Aでcarry/scale処理済みなので追加/4をしない。通常DiT exportでは/4を一回だけ適用する。

公式 `tests/l1/vae_decode.cpp` はINT8 `44dB/.995`、INT8:BF16 `54dB/.999`、INT4 `38dB/.98`等の固有fixture/RGB8比較を要求する。新FP16 pathをそれらの既存mode合格と読み替えない。今回はstock float decoderとの同一latent oracleで、公式VAE fixtureは**Not run**。bar変更なし。

依頼者の3B.1視聴・試聴承認は、既存reference/native-DiT+stock-VAE toy boatのQ6へ反映する。新TE/VAEの人間評価、人物同一性・リップシンク・明瞭speechは未承認/未実施。agentは5frame stripと等倍detail cropを静止画像として確認したが、動画全編再生・聴取による品質判定はしていない。WAV/MP4は元音量を保持し、AACから抽出したfull-native WAVとraw same-latent WAVを区別する。小音量確認用にreference/3B.1/nativeへ同じ×10 gainを掛けた別WAVも保存した（評価値には使わない）。

## 時間・メモリ

| Run / 範囲 | 実測 |
|---|---:|
| CLI全process（最終source、OS cache warm） | 450.6637 s |
| 最終CLI clip（render＋mux） / TE / DiT / Video+Audio decode | 450.103821 / 2.699182 / 413.815436 / 31.974964 s |
| CLI全process（初回process、OS cache warm） | 451.50 s |
| 初回CLI clip wall（render＋mux） | 450.978726 s |
| CLI TE / DiT / Video+Audio decode | 3.904321 / 413.192071 / 32.257357 s |
| C API初回 / 同一handle warm（検査・mux込みの旧計測） | 451.072 / 447.952 s |
| C API uncached / cached TE | 3.48301 / .00051469 s |
| C API pack初回 / warm | .434107 / .461465 s |
| C API DiT初回 / warm | 413.724 / 414.493 s |
| C API decode初回 / warm | 32.2875 / 31.8497 s |
| 単体TE初回（weight upload込み） | 4.415732 s |
| 単体stock-overlap Video / Audio（load+decode） | 31.965302 / .757324 s |
| CLI max RSS | 20,472,788 KiB |
| C API profile初回process max RSS / PSS | 20685.37 / 20675.44 MiB |
| C API profile process NVML peak / CUDA total-used peak | 27456 MiB / 29,479,534,592 bytes |
| C API warm free delta / 終了VRAM leak / swap / orphans | 0 / 0 / 0 / 0 |

上記API2本は1process906.8406秒で、queued cancel・検査・muxを含む。最終harnessはAPI return時刻とmux/writeを分離した。外側repeat2（各process全長2本）のAPI render wallは449.099/446.806秒、449.838/447.292秒、mux各1.08～1.32秒。process全体は907.4035/908.3328秒、RSS peak20694.80/20694.85MiB、swap/VRAM leak/orphansは0。[performance manifest](benchmarks/phase-3b.2-performance.json)を最終runの値とする。

CLIはload/configure・file I/O・mux・cleanupを含むprocess wallで、cold diskの保証はない。hash取得・過去runによりOS cacheはwarm。stage単体のNVML/RSSは後述のprofileで測定。GPU eventのkernel-only内訳、H2D転送実byte・非隠蔽wait、pin高水位、cold load分解、今回full-nativeのrefiner/各block/fast-head率は未実測。未測定を0で補間しない。

3A DiT409.707816秒との差は初回CLIで約+0.85%、最終CLIで約+1.00%、最終API warmで約+1.13～1.27%。同じcheckpoint/shape/8step/数学で大きな後退は観測しないが、conditioning/noiseとrun順が異なるため厳密A/B非劣化保証ではない。3B.1参考473.227962秒はproxyを含むstage和であり、今回最終450.6637秒（初回451.50秒）は実一続きのnative生成である。

旧Comfy1569.344秒との算術比は約3.48倍。Eros/サイズ/frame/seed/scheduleは同fixtureだが、過去別run、activation精度・tela乱数・timing範囲・品質承認状態が違う。同条件・同等品質2倍を確定したとはしない。W4/Sparkの仮想gainを足さない。

32GiBの全stage順次実行は成立した。24GiB capではTE全常駐planを事前拒否する設計で、全pipeline24GiB対応を称さない。旧DiT単体35resident/24GiBの成功とは別gate。0.5/1/2GiB margin sweep、TE部分常駐、複数候補の実測最適選択、158frame/text512/highの全体性能は未完である。

追加のstage単体profile（各2 process、GPU lock、OS cache warm）ではTE NVML PID peak24142MiB/RSS約437MiB、Video6096MiB/RSS約1954MiB、Audio672MiB/RSS約694MiB。背景NVML931.8MiBと区別する。Video process wall33.76/33.93秒には1.16GiBの診断F32 tensor保存を含み、通常pipeline decode時間と同じ範囲ではない。各stageの終了VRAM leak/swap/orphansは0。metadata共有化後のVideo/Audio診断safetensors全file SHAは初回出力と完全一致した。stage peakを足し算しない。

追加のCPU ASan/UBSan/LSan全54件は、mandarin WSL `libcuda.so.1` startupの300byte/2allocations leakで10件Fail、44件Pass、skip0。CUDAのdevice countを呼ぶだけの最小programでも同一driver stackを再現し、repo native code由来のleakとは区別したが、**LSan gateはFailのまま**で抑制しない。初回には既存 `core_arena` fault-testのnothrow newに対応するoverload欠落も検出し、通常newと同じallocatorへ揃えてASan通過・Slots mutation再検出を確認した。sweet Linuxの新SM70 ASan/UBSan/LSanは10/10 Pass、TSanは既存16thread suite5/5、CUDA memcheck6件とsynccheck/racecheck14件は0errors/0hazards。full50×8をsanitizerへ掛けた結果ではない。

検証のSM70 strict spillはfresh buildで**0hot / 1cold allowlisted / 186 kernel-arch entries**。以前のincremental build278件には移動前のnorm CUDA object2件が残っていたため、最終186件を採用する。modern sm86は既存4hot/6cold/1033件をFailのまま保存した。新規hot spill0を既存Fail解消へ読み替えない。

production実装commitは `5ec5caa1c8668c66ba39adb1bbbdae6afabdb367`、collector確定commitは `b5fbd1f`。source/binary/model/fixture/media hashesはidentity/media manifestに保存。最終CLI/C API repeatと初回native動画は、全141 decoded frameおよびdecoded audio hashが完全一致した。codec metadata共有化後の同一latent raw decoder出力も全file SHA一致。新native視聴承認を代替する主張ではない。

## Gateと具体的な残作業

| Gate | 判定 | 根拠 / 残作業 |
|---|---|---|
| B1 Native TE | 部分Pass / Blocked | 実raw text・tinyFP64は成立。vision D72・prefix writer/prepare_only/KV generation、32B層別oracle未完 |
| B2 Native VAE | decode Pass / encode Blocked | 同一latent Video/Audio全長oracle。Video encoderのSM70 conv/encodeとref latent roundtrip未実装 |
| B3 Full engine | raw T2VA Pass | 通常CLI/共有C API・ABI5・runtime非Torch。support matrixを限定 |
| B4 Lifecycle | 32GiB core Pass / 部分Blocked | 連続生成・cancel/set失敗・cache/free確認。TE streaming/統合partial・競合engine/shape変更の全行列は未完 |
| B5 Quality | oracle Pass / 視聴Pending / canonical Blocked | 新nativeの視聴を3B.1承認へ転用しない。scene1–4はref/vision/encode/LoRA未対応 |
| B6 Performance | 実時間目標Pass / 同品質2倍Not run | 最終実450.6637秒。新同条件Comfy比較・新native視聴・cold/高負荷測定未完 |
| B7 PR readiness | 準備資料保存 / merge Blocked | modern実機/公式gate/Windows/必要scopeの判断を残す。PR未投稿 |

canonical scene1/2はimage+video guide・forced audio・Pika LoRA、scene3はimage encode/vision、scene4はCara ref+vision・Realism/Pika等の固定条件が必要。現行nativeがこれらを正しく扱うadapterを持たず、T2VAのboatへ置換してもgateを閉じられない。標準Spark onも別開発であり、将来Dense比較は**両側Spark off**のvariantと記録する。期待root `/home/mune/ComfyUI/models/loras/` の `pika_h3_flex_ref2va_v1_bf16.safetensors`、`MMH3-RealismSlider-V1.safetensors`、`minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` は存在しなかった。全filesystemの不存在を主張せず、新規大容量取得はしない。LoRA/公開refの欠落を無断download/省略で回避しない。参照assetsの取得より先に、未実装の意味論接続を閉じる必要がある。

初回PRの必須残作業:

- 限定T2VAで最初のPRを切るか、ref対応を含めるかの範囲確定。後者はVideo encode/conv、Qwen vision/token placement、prefix/KV lifetime、ref geometry/pack、必要LoRA/CFG/audio modesと回帰試験が必要。
- 本家Sage/modern golden、sm86+sm89同seed multiple canonical PSNR/SSIMと性能・5-frame strip/1:1 detail crop視認、full-model CFG1/2 graph、公式dtype/quant VAE oracleを指定hardware/assetsで実行。CPU/build成功で代用しない。
- Windows CUDA12.9/MSVC build・C ABI consumer・UTF8 path・unsupported hardware/assetエラー、配布install確認。実機未保有につきNot run。
- memory planner候補/24GiB成立性・32B層別activation・multimodal/ref token/position正本比較・対応featureの故障注入とthread/engine isolationを閉じ、残gateをCI/再現commandへ固定。
- upstreamとの差をsource ownership抽出・SM70 leaves・model adapters・build/testsへ整理。upstream Windows修正等は自動mergeしない。外部1Cat BSD3/CUTLASS revision/notice、BUSL/元checkpoint条件、BUILDとCLAの人間確認を保持する。

次の承認単位は初回Volta PR準備で、W4A16/Sparkやupstream投稿へ自動続行しない。今回の成果物はbranchへ通常commit/pushし、動画/音声/raw tensor/model/binary/外部source/巨大logはGitへ入れない。

最終push後の完全SHAとremote照合結果は、mandarinの[git-result.json](../../work/volta/phase-3b.2/git-result.json)およびGit logで保存する。公開repoへ視聴媒体やraw tensorは含めない。
