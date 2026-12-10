# Phase 3B.1 — 同一ComfyUI VAEによる映像・音声比較

2026-12-11 JST追記: 依頼者がreference/telaの映像・音声を実際に視聴・試聴し、今回toy boatの品質に問題がないと承認した。Q6は承認済み。以下の数値・当時の保留記載は履歴として保持し、新native TE/VAEや公式canonical全件への承認には転用しない。

2026-12-11 JST。対象 `feature/volta-sm70`、[依頼書](phase-3b.1-task.md)。

1. **生成成功:** Phase 3Aの既存全8step最終Video/Audio Latentを同一の既存ComfyUI VAEで復元した。参照・telaの元解像度MP4、比較動画2種、代表5フレームの比較画像、float32 WAVを用意した。DiTの再実行は0回。
2. **mandarinで直接視聴:** `/home/mune/tela/work/volta/phase-3b.1/review/index.html`。同じディレクトリの `reference.mp4`、`tela.mp4`、`side-by-side.mp4` を開ける。比較は左ComfyUI・右tela、音声は混合せず、既定は参照。`side-by-side-tela-audio.mp4` はtela音声を再生する。
3. **差と観察:** 全141frameの平均PSNR **25.4245dB**、SSIM **0.912076**。音声波形relL2 **25.7426%**、相関 **0.979823**、clipping0。代表静止画では青い船・水盤・背景の構成を双方が保持し、輪郭位置・オール・水面細部に差がある。**Codexは動画再生・音声試聴をしていない。** 動作・明滅・水音の自然さ・聴感同期は依頼者の視聴待ち。latent/pixel/sample差を品質劣化率と解釈しない。
4. **性能・メモリ:** reference/telaのVideo decode **28.1166/28.0642s**、Audio decode **0.3830/0.2829s**、encode/mux/save **2.7480/2.7627s**。観測device使用peakは双方 **6.8456GiB**、host RSS peak **4.2192/4.2377GiB**。tela入力の外部VAE/output実測を旧proxyへ代入した参考全生成予算 **473.2280s**。完全nativeの時間・容量保証ではない。
5. **推奨:** 今回の数値だけを理由としたDiT再設計は勧めない。依頼者が動画・音声の品質を十分と判断した場合、現在のW8A16/Attentionを保持して次段のnative TE/VAEを検討する。今回は比較素材の作成で区切り、移植・精度改善には着手していない。

## IdentityとVAE入口

開始local `bb159d7`からoriginをfetchし、`a97420c`（完全SHAは[manifest](benchmarks/phase-3b.1-manifest.json)）へ通常fast-forwardした。main/upstreamの変更・merge/rebase・force-pushはない。終了配送SHAは本報告を含むcommitの `git log -1 --format=%H -- docs/volta/phase-3b.1-report.md` と完了応答を参照。

sweetの既存dirty worktreeを変更せず、新規 `/home/mune/tela-phase3b1/` にharness/outputを隔離した。入力は `/home/mune/tela-phase3a/build-phase3a/` の承認済みfixtureのみ。元artifactは読み取り専用で扱い、開始・終了のcheckpoint/input/reference/native/全identity tensor hashが一致した。公開されたPhase3A入力manifestのtensor hash一覧とも一致した。

| 対象 | 実path（sweet）・key・意味 | SHA256 |
|---|---|---|
| checkpoint | `/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors` | `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2` |
| fixed input | `/home/mune/tela-phase3a/build-phase3a/reference/tensors/inputs.safetensors` | `66a656b6d9bfc394c8929aef4e382464295f9e121eef18ab368d8abf8fe4cbed` |
| reference final | `/home/mune/tela-phase3a/build-phase3a/reference/tensors/final-latent.safetensors`、`video`/`audio` | `87e90ea2ca42a873d8fec6011971d9c0fe90c249866f2195564104c00137eabe` |
| tela video | `/home/mune/tela-phase3a/build-phase3a/final-normal/video.safetensors::latent` | `e19ea84dd8509f1bb4eca708760735146a5d5b64645e28c859edc502d2211e91` |
| tela audio | `/home/mune/tela-phase3a/build-phase3a/final-normal/audio.safetensors::latent` | `6b0f95ef30f637248b25e4b8dcdac6247ba6ce1c5b98d5c26f3b09ccd3dbc784` |

両側F32、video `[1,24,42,72,40]`、audio `[1,32,2,235]`。同一conditioning/initial latent/7個のnoise/9個のsigmas、50block×8step、seed702026、640×1152/141frames、LCM/simple/CFG1、shift12/3、LoRAなしというPhase3A identityを照合した。promptは既存 `comfy_baseline.py::PROMPT` のtoy boatを変更していない。元DiT参照はW8A8相当、nativeはW8A16であり、片方を品質の真値とは置かない。

ComfyUI固定SHA `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` の `nodes.py`、`comfy/sd.py`、`model_base.py`、`samplers.py`、`latent_formats.py`、実VAE/media sourceを読んだ。対象12fileはそのHEADとの `git diff --quiet` も成功した。[identity](benchmarks/phase-3b.1-identity.json)にhashを保持する。

`NestedTensor([video,audio])` のLATENTを構築し、実 `VAEDecode` が先頭stream、実 `VAEDecodeAudio` が末尾streamを選ぶ。shift0/scale1。native audioのcarryは既に除去済みで追加 `/4` を行わない。独立CPU [boundary検証](benchmarks/phase-3b.1-boundary.json)では、weightを持たない実 `MiniMaxH3.process_latent_out/in` と `MiniMaxH3AV` を使い、保存済み `final-carried` → `final-latent`、逆roundtripがvideo/audioともbit一致した。capture hookの `SavePhase3ALatent` はKSamplerの直接出力である。数値合わせのrescale/cropはない。

## 同一decoderと出力format

| VAE（既存sweetファイル） | bytes | SHA256 | storage / 実VAE dtype |
|---|---:|---|---|
| `/home/mune/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` | 全562tensor F16 / `torch.float16` |
| `/home/mune/ComfyUI/models/vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` | 全917tensor F32 / `torch.float32` |

Videoはstock `MiniMaxH3VideoVAE`、36decoder layer、noncausal=false、内部空間tile256px/overlap64px、clip17frame、token_drop3、frame_pre_padding3、tokens_chunk_size5/token_overlap2/frame_overlap5、空間比16/時間比4。標準 `VAEDecode` を使い、外からtile設定を変更していない。VAE内でlatent mean/std復元とImageNet pixel mean/std、[0,1]へのfinalizeを一度だけ行う。Videoはこの環境ではFP32へcastされずFP16で動作した。これは全内部reductionがFP16という主張ではない。

Audioは既存DAC/BigVGAN、hop800、32kHz stereo。`[B,32,stereo,T]` → decoderの`[B,stereo,samples]`を実nodeが扱う。標準nodeの `max(5*std,1)` による除数は両側 **1.0**。処理前後PCMはfile hashまで同じで、独自gain/normalization/alignment/置換はない。

両VAEはcuda:0、offload=CPU、decoded output=CPU。既存comfy-aimdo動的VRAMとstock内部tile/chunkを用いた。新規モデル/packageの取得は0。既存venvはPython3.14.4、Torch2.10.0+cu126、Torch CUDA12.6、cuDNN91002。nativeの既存CUDA12.9/GCC14 buildは変更していない。

新規隔離ComfyUI port8291/base-dir `.../tela-phase3b1/comfy`、専用custom nodeのみ。harnessは実 `VAELoader` → `VAEDecode` / `VAEDecodeAudio` → `CreateVideo` → `SaveVideo` を直接呼ぶ。graphにUNETLoader/KSampler/CLIPTextEncodeを入れず、DiTをloadしない。GPU lock `/tmp/tela-volta-phase2a.lock` をserver lifetimeで保持して順次実行し、各入力後に `unload_all_models/soft_empty_cache` を行った。

decoder実出力は全141frame、RGB F32 `[141,1152,640,3]`、sRGB相当[0,1]。各側 `frames.npy` に全精度保存し、解析では1frameずつF64へ変換する。PCMはF32 `[1,2,188000]`、188,000sample/channel、5.875秒。WAVは32bit floatのまま保存した。全フレームfinite、画素std最小>0.216、隣接frame差RMS最小>0.038で非blank/非frozen。全PCM finite、非zero、clipping0。

元動画は双方640×1152、24/1fps、141frame、5.875秒、H.264/CRF18、yuv420p、limited(tv)、BT.709 matrix/primaries、sRGB transfer。audioは同じ実 `SaveVideo` のAAC、32kHz stereo、container duration5.875秒、start0。標準muxが行う映像長でのPCM sliceは両側188,000sampleとなり、今回は実切捨てなし。AACのpacket paddingと元PCM長を混同しない。`ffprobe -count_frames -show_streams -show_format` で全4動画を確認した。A/Vの数値上の始点・長さは一致、知覚的同期は未試聴。

## 数値比較と静止画の観察

[全frame/PCM比較](benchmarks/phase-3b.1-comparison.json)。compressed MP4ではなくdecode直後のF32 frames/PCMを比較した。

| 映像指標 | 全量結果 |
|---|---:|
| pixel MAE（range1） | 0.02161401 |
| pixel RMS | 0.05421024 |
| 全pixel MSEからのPSNR | 25.31837dB |
| frame PSNR平均 / min / max | 25.42453 / 23.37838 / 26.80783dB |
| frame SSIM平均 / min / max | 0.912076 / 0.884386 / 0.929341 |
| 時間1階差分RMS平均 reference / tela | 0.04948815 / 0.04938220 |
| 時間2階差分RMS平均 reference / tela | 0.06933102 / 0.06844757 |

SSIMはRGB各channel、11×11 Gaussian sigma1.5、population covariance、C1=.01²/C2=.03²、5px valid cropの画素/channel/frame平均。frame0〜140を全て集計した。時系列差分はraw RGBの有限差分で、optical flow補償はない。船の回転や波紋も含むため、値の小ささをそのまま低flicker・高品質と呼ばない。

| 音声指標（未alignment・未gain調整） | reference | tela |
|---|---:|---:|
| RMS | 0.00572600 | 0.00653943 |
| peak | 0.03243190 | 0.03674867 |
| clipping fraction（abs≥1） | 0 | 0 |
| sample silent fraction（abs<1e-4） | 3.61223% | 3.55399% |
| 10ms window silent fraction（RMS<1e-4、末尾5ms含む） | 0.42517% | 0.42517% |
| 左右channel相関 | 0.954484 | 0.958820 |

両波形relL2 0.257426、correlation0.979823。STFT magnitude relL2はL/R **0.195162/0.225776**（Hann1024/hop256、zero padding、全sample、F64集計）。tela側のRMSはやや高いが、どちらも小さい水音を想定したpromptと矛盾する無音ではない。水音の聴感、異音、会話/歌/音楽の有無を数値から断定していない。

代表frame0/35/70/105/140を目視した。双方で青い船体、木のオール、白い円形水盤、屋外の石・草の背景が保たれている。5点を順に見ると同方向の船の回転が見える。船体・オール輪郭の位置、塗装/木目、水面反射に局所差があり、4倍表示した絶対RGB差分では輪郭に差が集中する。これら5点で船の消失、全体色崩れ、blankは見当たらない。一方、船が画面端に掛かる構図や水盤底の汚れなども両側に共通し、promptを完全に満たしたという判定はしない。連続した動き、細かな形状変化、ちらつきは動画視聴で評価する必要がある。

元latentのrelL2 Video15.754896%/Audio12.158109%と、今回のpixel/PCM差は別の表現空間の差である。同一latentのVAE実装間比較に使うupstream PSNR/SSIM barを、異なるDiT latentの今回へ直接適用しない。LPIPS等の追加package/modelは取得していない。

## 実測時間・メモリ・回復

[stage wall/GPU event/peak/free/RSS](benchmarks/phase-3b.1-decoding.json)、[参考予算](benchmarks/phase-3b.1-performance.json)。

| stage wall秒 | reference（第1process初回） | tela（同process、VAE object cacheあり） | reference再実行（第2process、失敗注入後） |
|---|---:|---:|---:|
| Video VAE file load | 0.174444 | 0（cache） | 0（cache） |
| Audio VAE file load | 0.083134 | 0（cache） | 0（cache） |
| Video decode（GPU weight staging含む） | 28.116568 | 28.064156 | 27.832184 |
| Audio decode（標準node処理含む） | 0.383022 | 0.282865 | 0.366996 |
| raw frame/PCM/WAV保存・finite検査 | 2.389292 | 2.145515 | 2.045279 |
| CreateVideo | 0.000150 | 0.000065 | 0.000113 |
| encode/mux/save | 2.747984 | 2.762670 | 3.080555 |
| cleanup | 0.029044 | 0.029034 | 0.029067 |
| harness wall（hash等含む） | 34.379843 | 33.751452 | 33.785324 |

最初のloadも事前hashでfilesystem cacheが温まっており、cold disk測定ではない。各入力の前にはGPU weightsをunloadし、CPUのVAE object cacheは保持した。参照先行のfirst-call費用とtela後続のcache差を品質/速度優劣の根拠にしない。Video GPU event 28,119.297/27,806.131ms、Audio383.049/280.815ms。stage両端の同期とcurrent-stream eventはhost gap/stream waitも含む経過であり、純kernel時間ではない。新規Nsight/kernel profilingは行っていない。

100ms間隔のCUDA driver free/host `/proc/self/statm` samplingでは、両側device使用peak7,350,386,688bytes（6.845581GiB）、free最小26,722,172,928bytes（24.886962GiB）、host RSS peak4,530,282,496/4,550,189,056bytes。Video stage単独のdevice peakは6.4393/6.7401GiBだった。device使用は既存他process分を含み、sampling間の瞬間peakを保証しない。comfy-aimdoのweightsはTorch allocator外のため、Torchのmax_allocatedだけで全VRAMを評価しない。専用Comfyのraw-saveを除くRSS peakは約3.33GiB以下。

各成功後のTorch live9,895,936bytes、reserved67,108,864bytes、CUDA free32,896,188,416bytesは一致した。別processで全Video decode後にharness例外を1回注入し、cleanup成功→参照全decode再実行に成功。再出力 `frames.npy`/両PCMは初回とfile bit一致、回復後live/reserved/freeはtela成功後と同じだった。実driver OOM、cancel、他service競合は未試験。専用serverと待機launcherのみ終了し、port8291閉鎖、lock解放、NVML使用658MiB/free31837MiB/util0%へ復帰した。既存serviceは操作していない。

全frame/PCMの数値解析35.2301秒、review素材作成8.8859秒。別 `/usr/bin/time -v` のprocess wall46.43秒/RSS peak3,245,188KiB/swap0/major fault189は、解析・比較動画作成・import費用を含む。これらの分析・視聴素材作成費用を生成予算へ加算していない。

旧参考予算488.070148秒から未実測Video41.737338＋Audio0.431767＋output3.782838＝45.951942秒を外し、tela入力の今回Video＋Audio＋CreateVideo＋mux **31.109756秒** を入れると **473.227962秒**。旧load26.639926秒、TE5.728865秒のproxyとnative refiner0.041599秒を別項として保持する。VAE file loadは上表に分け、旧load proxyを実測に置き換えたとはしない。native DiT409.707816秒＋外部VAE/output31.109756秒＝**440.817572秒** は異なるprocessのstage実測の和であり、一続きの全pipeline wallではない。24/32GiB full-native fit、同品質高速化、W4/Spark効果は主張しない。

## 視聴ファイルと転送確認

**mandarin実ディレクトリ:** `/home/mune/tela/work/volta/phase-3b.1/review/`。以下の各ファイル名をこの絶対pathへ連結する。sweet原本は `/home/mune/tela-phase3b1/review/`。SCP後、全12fileのsize/SHA256を照合して一致した。[media manifest](benchmarks/phase-3b.1-media.json)と[配送manifest](benchmarks/phase-3b.1-manifest.json)に個別の絶対pathも記録する。

| ファイル | bytes | SHA256 |
|---|---:|---|
| `reference.mp4` | 2,319,306 | `34a9d9e024c5f8ca724e6edf262f5cef02e115237b7b0e5ca2f61cbb2cf0d32c` |
| `tela.mp4` | 2,363,357 | `e717b50f68b7ad0238f30d16c4bf91e0181baf79ed3ed0eaf367f1a875cc11b5` |
| `side-by-side.mp4` | 4,154,802 | `555873e15ef40b187df73df2e0f590af578b520779c72096495b7395cd824dd1` |
| `side-by-side-tela-audio.mp4` | 4,058,971 | `050da25523df319eaaf8fa2c7a701796d6633b7c483f09f5e1b17cbd28590626` |
| `reference.wav` | 1,504,088 | `a84f166b929cc09cea3d9165eeb5f17f96bc21a9cceeb72528bf99588e079e7c` |
| `tela.wav` | 1,504,088 | `d88f58a57a3361e46325914ea4d266e0d2214b2e13579f9c8596cf77090f7051` |
| `frame-000.png` | 3,156,860 | `5c38d372df13b86d6aee73e05448bf01737a8c4491bc11cddaae18b09901a492` |
| `frame-035.png` | 2,968,800 | `e0dc9fa7d73fb620cd1c459495db89fcbf95328d31adb02d10f99831691e66f8` |
| `frame-070.png` | 2,953,811 | `648b0a792f3d87e5000536e082b10f01bbe4ad053f1480dd097dc5bbe1826d3d` |
| `frame-105.png` | 3,074,311 | `d59c94e34db065568d844fdbe1224ed40c9822c4fee43bf55f4cb9e9c16a8b65` |
| `frame-140.png` | 3,087,069 | `a5ce2126cf54b4cf775f4eec1cfc8a922ebc5a58d868d1665ab4a03b8e5153b7` |
| `index.html` | 1,300 | `ef9aac56a9484fcbdfbaf558997d0ec332aa60218ca4b1173f295af88db0fa6e` |

mandarinのfile browser/ブラウザでindexを開くか、次のように視聴する。比較動画の追加音声trackを選べないplayerでは `side-by-side-tela-audio.mp4` を開く。元の2本にも各々の音声が付いている。画像は左reference・中央tela・右absolute RGB差×4、元各panel640×1152。

```bash
xdg-open /home/mune/tela/work/volta/phase-3b.1/review/index.html
mpv /home/mune/tela/work/volta/phase-3b.1/review/side-by-side.mp4
```

sweetのrawは `/home/mune/tela-phase3b1/media/{reference,tela,reference-repeat}/frames.npy`、`pcm.npy`、`pcm-before-node.npy` に保持する。元Phase3Aのtensor、動画、WAV、比較PNG、raw log、重み、外部sourceをGitへ追加していない。mandarinの視聴ディレクトリは既存 `work/` ignore配下で、公開upload/URLの作成もない。

## 再現・検証・残gate

`scripts/volta/benchmarks/quality/` を専用sweet領域へコピーし、未使用の新規 `TELA_QUALITY_ROOT` を使う。下記はsweetで既存venvを使う手順。startのport8291が空であることを確認し、同時に複数の専用serverを起動しない。submitは専用nodeの起動を最大60秒待つ。途中では対象serviceだけを終了し、既存service/source/venvに変更しない。

```bash
export TELA_QUALITY_ROOT=/home/mune/tela-phase3b1-reproduce
mkdir -p "$TELA_QUALITY_ROOT/results"
quality=/home/mune/tela-phase3b1/scripts/quality
python_vae=/home/mune/venvs/comfy-v100/bin/python
"$python_vae" "$quality/identity.py" "$TELA_QUALITY_ROOT/results/identity.json"
"$python_vae" "$quality/boundary.py" "$TELA_QUALITY_ROOT/results/boundary.json"
bash "$quality/start.sh" > "$TELA_QUALITY_ROOT/results/server.log" 2>&1 &
"$python_vae" "$quality/submit.py" reference reference "$TELA_QUALITY_ROOT/results/request-reference.json"
"$python_vae" "$quality/submit.py" tela tela "$TELA_QUALITY_ROOT/results/request-tela.json"
"$python_vae" "$quality/submit.py" tela failure-recovery "$TELA_QUALITY_ROOT/results/request-failure.json" --expect-failure
"$python_vae" "$quality/submit.py" reference reference-repeat "$TELA_QUALITY_ROOT/results/request-repeat.json"
"$python_vae" "$quality/compare.py" "$TELA_QUALITY_ROOT"
"$python_vae" "$quality/test_quality.py"
mkdir -p "$TELA_QUALITY_ROOT/results/executed-initial"
cp "$quality/"*.py "$quality/start.sh" "$TELA_QUALITY_ROOT/results/executed-initial/"
"$python_vae" "$quality/collect.py" "$TELA_QUALITY_ROOT" /home/mune/tela-phase3b1/phase-3a-model.json
```

今回の実行はreference/telaを第1process、failure/repeatを第2processで行った。第1版からのharness変更は例外注入・finallyでの参照解放・provenance追加だけで、成功時のdecoder/settingsは同じ。双方の実行source hashを[検証manifest](benchmarks/phase-3b.1-verification.json)へ分けて保持し、最終sourceへ遡及的に付け替えていない。

| Gate/試験 | 判定 | 根拠・範囲 |
|---|---|---|
| Q1 identity | Pass | 既存checkpoint/input/全tensor hash、全8step、実process_in/out roundtrip |
| Q2 decode | Pass | 両側全141frame/全PCM、同一decoder config、正常性、実stream |
| Q3 comparison | Pass | 全量pixel/PCM、時間差分、代表5静止画。動画/聴覚判断は未実施 |
| Q4 review media | Pass | mandarin全12file、size/hash一致 |
| Q5 memory/performance | Pass | stage別wall/event/free/RSS、再decode bit一致、例外cleanup→成功、終了時GPU復帰 |
| Q6 最終品質/次段承認 | Pending | 依頼者の動画・音声視聴待ち |
| metric/identity CPU unittest | Pass | 5 tests、0 failure/skip。SSIM/gain/STFT oracle、partial-tail、shape/nonfinite、破損fixture拒否、専用service起動retry。別の一時copyで6 mutation全て検出 |
| 既存 `ctest -L cpu` | Pass | 専用既存build-phase3aの `volta_contract` 1/1、0skip。Phase3Aの別54CPU suiteを再実施したとはしない |
| style_scan / perf_lint | Pass | strict成功。新規native変更0 |
| actual OOM / cancel / concurrent writers | Not run | 意図的なharness例外のみ、driver OOM回復の証明ではない |
| 新規native spills/racecheck/ASan/TSan | Not run（対象変更なし） | C++/CUDA/kernel/memory plannerを変更していない。Phase3Aの残結果を更新しない |
| 公式fixture / dual sm86+sm89 canonical / Windows / full-model CFG1/2 | Not run | native移植/PR前の残gate。旧modern spill Failも保留のまま |

追加の精度調査は依頼者の視聴結果に基づく。問題が確認された場合も、まず今回bit一致を確認したVAE入口とdecode再現性を再点検し、その後に同一inputでW8A8/W8A16・K half・RoPE・refiner・後段blockを限定分離する提案とする。guardを緩めたり、latent差だけを目的に全DiT FP32化したりしない。単一toy boatの結果を全prompt/LoRA/Ref2VA/FL2VAの合格へ一般化しない。
