# Phase 3B.2 作業依頼書 — Native TE/VAE・Volta全パイプライン統合

承認日: 2026-12-11 JST
対象: maestro-mu/tela / feature/volta-sm70
前提: [Phase 3B.1報告](phase-3b.1-report.md)、[Phase 3A報告](phase-3a-report.md)、[DiT trajectory](dit-trajectory.md)、[backend integration](backend-integration.md)、[数値契約](numeric-contract.md)、[メモリ性能管理](memory-performance.md)、[実装計画](implementation-plan.md)、[Prior Art](prior-art.md)。

## 1. 承認と新しいPR方針

依頼者はPhase 3B.1のreference/tela動画を実際に視聴し、映像は問題なしと判断した。音声は両側とも小音量だったため増幅して確認し、音声もまったく問題なしと判断した。Q6は今回のtoy boat fixtureについて承認済みとする。これは依頼者の視聴評価であり、公式canonical全件や全promptの品質保証ではない。

- 現在のW8A16/W16A16＋FP32 state、head別full/semantic Attentionを維持する。旧独自raw/row/LSE基準の未達は履歴のまま保留し、Block49精度改造を当面行わない。ComfyUIとの数値的一致を目的にDiTを再設計しない。本家必須oracle・semantic・nonfinite/実overflow・安全性のgateは厳守。
- Phase 3AのDiT実測409.707816秒、同一checkpoint Comfy参考1537.297396秒（hook費用・演算精度差あり）。Phase 3B.1の外部VAEを含む参考予算473.227962秒。今回の目標は640×1152/141frames/8stepの**native全生成500～600秒、同等品質Comfy比2倍以上**。目標達成は実際のend-to-end時間と品質で判断する。
- **PR順序を変更する。** Native TE/VAEと通常engineへの統合が完了したら、Phase 4を待たず最初のVolta SM70対応PRの準備に進む。W4A16/INT4は別PR、Sparkは別PRとする。追加高速化を初回PRの必須条件にしない。PR投稿そのもの、外部連絡、CLA作業、upstream変更は別承認。
- Prior Art First、Memory–Performance Co-optimizationを継続する。既存modern pathの品質・性能・ABI/使い勝手を維持し、レビュー可能な最小変更を選ぶ。

今回の目的: **通常のtela CLI/C APIを用い、raw prompt（対応するref画像/動画/音声入力を含む）からVideo/Audio出力まで、ComfyUI・PyTorch・ATenに依存しないnative H3 pipelineをSM70で実行する。** 最初は既に品質承認済みのtoy boatのnative text-to-video/audioを完成させ、その後Ref2VA/I2V/FL2VA等の必要adapterとcanonical検証を段階的に進める。H3-Image、特殊window/inpaint/facefix、全量子化形式やSpark/DWD/reuseを一律必須にしない。未対応機能は明示拒否し、full model capabilityは実装済み範囲に限定する。

## 2. Prior Art / 既存engine接続の棚卸し

開始時・方式決定時にupstream main、PR235、tlsneo、1Catその他関連実装の更新SHAと権利条件を確認。焦点はTE/vision/KV cache、VAE/conv/audio、engine lifecycle/CLI、LoRA/CFG/ref pack。採用済みDiT kernelsの再競争や無断upstream merge/rebaseは不要。

現行 native/include/h3/engine.h の ABI v5、h3_open/h3_set/h3_render/h3_close/h3_free_vram/h3_cancel/h3_get_output_spec/progress を基準とし、通常 src/engine/registry.cpp、c_api.cpp、h3_h3_pipeline、h3_qwen3vl、h3_video_vae、h3_audio_vae、h3_dit、CMake allowlistのsource closureを調査する。現在のh3_volta_dit / model::dense::denoiseは固定fixtureとファイル出力の限定entryであり、これだけで通常engine対応とはしない。

- caller到達表を更新: source:line、storage/compute/output dtype、shape/layout、device/stream、対応機能、fail-fast、modern-only TU。通常dispatchを迂回するdirect callerも含める。
- 既存loader/metadata/packing/tokenizer/position/sampler/media/lifetimeを共有し、fixture runnerの入出力を最小限のtyped memory APIへ分離する。全pipelineの複製や巨大backend抽象化を避ける。診断CLI/harnessは試験用途のまま。
- sm70専用TU/allowlistとmodern専用ISAを分離し、通常engine/CLI/shared libraryを実際にbuild/linkする。未対応kernelを空stubで通さない。CUDA12.9/GCC14の既存toolchain、固定1Cat/CUTLASS root/clean/notice、native Torch/ATenなしを維持する。
- 中央capability policyでモデルfamily、保存形式、計算方式、sampler、CFG、ref/LoRA、VAE/TE形式、graph等の合法な組合せを判定し、未対応なら大規模model load/plan前に理由付き拒否。旧modern既定値や既定Spark presetを全GPUで変更しない。Volta向けの明示的なDense設定を用意する（Sparkを無言でoffにしない）。
- C ABIは既存struct/layout/lifetimeを維持。progress quantは事実通りW8A16等を表示できるよう文字列の既存契約を確認。ABI変更が不可避なら理由を示して別判断。C APIのframes RGB24、audio interleaved stereo、sample rate、latent、stage timing、peak、owner lifetimeを検証する。

## 3. 内部作業順序（P1〜P5）

### P1 Native Text Encoder（Qwen3-VL）

既存model assets/read-only、Phase2A使用済み qwen3vl_32b_minimax_h3_int8_convrot.safetensors を基本に、実schemaとnative loaderの対応を確認。別量子化形式への変更や新規大容量モデル取得で回避しない。

- qwen3vl.cpp/weights、既存tokenizer/chat template、special token/attention mask/position/MRoPE、LM norms/linear/MLP/GQAを接続。W8A16/W16A16とFP32状態を使用。BF16 storage、head shape、QwenとDiTの別precision policyを保つ。
- LM causal/GQA D128、prefix segments、cache writer/kv_out/prepare_onlyを実callerへ接続する。K/V cacheの保存型・layout・prefix valid length・RoPE・lease/generationを維持し、cache hit/miss・same-address hotswapを比較。prefix無しの試験だけでprefix対応とはしない。short Lは性能専用最適化不要だが正しさ必須。
- Qwen vision D72、patch/merge、image/video token placement、timestamps、正しいFP32/FP16 TC経路（FAST_TF32はsm70へ持ち込まない）をref対応に必要な範囲で実装。actual ref inputと画像・動画の複数segmentで検証。
- 同一prompt/同一checkpoint/同じtokenizationとpositionsで、3Aで確定したpositive text [91,5120] を参照としてuncached native TEの出力を比較。negative conditioningがpositiveを上書きしない。完全同一入力の局所FP64/FP32 oracle、層別sample、全出力finite/shape/scaleを検証。Comfy activation quantizationとの違いを区別し、tokenization/意味論バグを精度差で正当化しない。
- 既存TEのprefix reuse、GPU/host memory plan、cache invalidation、load/offload時間を実測。32B重みとDiTを全量同時常駐させることを要求しない。TE→DiTで必要conditionを保持してTE資源を解放/退避し、warm cacheの正しさと速度を別評価。既存plannerの実測最速の合法候補を選ぶ。

### P2 Native Video/Audio VAE

3B.1の同一latent/同一VAEをoracleとし、**まず3Aで保存済みnative最終latentを入力にしてdecoderのみを検証**する。DiTを繰り返してVAE差を混ぜない。

固定VAE:
- minimax_h3_video_vae_fp16.safetensors SHA256 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
- minimax_h3_audio_vae_fp32.safetensors SHA256 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48
- 既存F32 native video [1,24,42,72,40]、audio [1,32,2,235]（carry除去済み）、hashは3A/3B.1 manifest。audio /4を二重適用しない。

Video:
- video_vae.cpp、video_vae_encode.cpp、conv/convolve.cu、実direct Attention caller、FP16 storage/activation境界を調査。SM70 FP16 TC convolution、FP32 accumulation、必要norm/residual/activation/resize/upsampleを既存意味論どおり実装。SM80+専用MMA/ldmatrix/cp.asyncを直接使用しない。
- D64 interleaved QKV、weighted/register keys、window/segments、mask、FP16 raw/output adapterを正しいshapeで接続。既存Componentを使用できる箇所は再利用し、direct window kernelの意味をfull unmasked Attentionに変えない。
- stock temporal tiling/overlap、padding、tile blend、mean/std、pixel range、時間・空間配置を維持。3B.1 stock decode 141frame/640×1152。全frame比較、first/last、tile seam、temporal join、partial/tail、finite。FP16 storageと内部reduction精度を区別。
- ref画像・guide/FL2VAに必要なvideo/image encodeを既存VAE形式で接続し、同一raw inputのlatent oracle、roundtrip、time/grid alignmentを検査。H3-Image専用VAE/画像生成を今回対象外とする場合は早期拒否、対応済みと称さない。

Audio:
- audio_vae.cpp、codecs.cpp、audio_vae_kernels.cu、DAC/BigVGAN、causal D256、FP32 math、conv/upsampling/overlapを実configに合わせて移植する。D128 Attentionを誤って代用しない。必要なら小規模bounded-memory D256互換leafを実装し、causal/stride/tail/mask/FP64 oracle/safetyを検証。最初から大規模最適化しない。
- 32kHz stereo、hop800、carry/scale/channel orderを保持。実141frameのPCM188000samples/channel・5.875秒を比較。decoderと標準postprocess（Comfy nodeのmax(5*std,1)など）・muxの差を区別。force/reuse audioと新規生成音声は別の機能gate。ref audioに必要なencoder/resampleは意味論を守る。
- 全PCM finite、RMS/peak/clipping、波形/STFT、channels、同期、無音検査を行う。小音量toy boatは合格済み。明瞭な会話の生成品質は後続canonical/別の許可済み公開fixtureで検証。

P2 oracle: **同じlatentに対するnative decoder vs stock decoder**を比較し、3B.1の異なるDiT latent間PSNR25.42/SSIM0.912をVAE許容差として用いない。本家の該当dtype/量子化VAE公式PSNR/SSIM gateとoracleを確認し、適用条件・実行可否を明記。参考Comfy decoderとの比較値も全量/各stageで示す。公式fixtureが実行できなければNot runとして残す。必要な高精度経路は実証された品質問題と容量・時間費用に基づいて選択する。

### P3 Native pipeline / 通常engine integration

P1/P2の局所gate後、raw prompt → native TE → native refiner/embedding/DiT/LCM → native Video/Audio VAE → 通常media出力を接続する。Phase3Aのcaptureファイルを実行時の必須入力にしない。既存 h3_inputs.request は診断・比較用の既存契約を保持する。

- canonical Slots/Workspace/Ringを再利用し、samplerをfixture依存から分離する。実prompt/noise/sigma/schedule/modality positions/ref pack/masksを既存engineの実機能から生成する。3AのEros LCM/simple 8step exact scheduleと通常tela設定の違いを明示し、同条件比較のための正式なoptionsを用いる。base modelへEros設定を勝手に適用しない。
- GPU device/stream/engine contextを正しく受け渡す。既存限定runnerの固定device0やファイル専用境界を通常APIへ無批判に持ち込まない。出力bufferの所有権、エラー、thread/engine isolation、progress/cancelを保つ。
- 第一目標: 承認済みtoy boatを通常tela CLIとC APIからnative全経路で生成する。同じconditioning/initial latent/noise/sigmasのdiagnostic経路も保存し、旧3A DiT/3B.1 decoderとの差をTE/DiT/VAEごとに分離する。通常のseed生成がComfyとbit一致するとは仮定しない。
- 次に実ref入力を要するRef2VA/I2V/FL2VAのencode/pack、ref token/position、audio modes、CFG2、必要LoRAを初回PRの対応範囲として評価・接続する。LoRAはfold/branch、元基底、row offset/Kronecker、scale/順序、streamed weights、cache invalidationを保持し、canonicalで必須のLoRAを勝手に外さない。未実装featureは早期拒否。対応外のモードを表で明記し、残作業/PR範囲の判断を求める。
- 最初の通常pipeline完成を優先し、H3-Image/特殊window/DWD/Spark/INT4の全面移植を同時に始めない。実装量や品質問題で全ref機能が閉じられない場合は完成済み通常経路を保存し、具体的なblockerと残gateを提示。無断で対応範囲を拡大・縮小しない。
- native runtimeはComfyUI/Python/Torch/ATenを使わない。既存telaのmedia依存（FFmpeg等）は通常契約通り。外部VAEを呼び出すhybridをnative完成として扱わない。

### P4 Memory–Performance Co-optimization / lifecycle

全stageを統合して初めてTE/DiT/VAEの実live setが確定する。最大stageと非同期overlapを区別し、各stage peakの単純加算をしない。

- 既存vram::Option/pick、Slots、Arena、Ring、PinnedUploader、engine cache/evictionの共通経路を使う。TE完了→DiT、DiT完了→VAEのconsumer drain/graph破棄/weight退避/arena再利用を明示し、次stageが必要なlatent/conditionだけを保持。全重みをFP16へ常駐展開しない。
- 既存cudaMemGetInfo/NVML/actual allocation、library/context/graph/host RSS/pinを含めstage別のpeak、全体peakを記録。free起点/total起点の二重控除なし。margin 0.5/1/2GiB、full/partial residency、bounded staging 128MiB、必要VAE tile/chunkを合法planとして評価し、最速の実用案を選ぶ。
- 3Aの全50常駐27.453GiB/min free4.280GiB、47staged409.318秒、24GiB cap35resident単step51.056秒は実績だが全pipeline fit保証ではない。まず32GiBで全生成を通し、24GiB capは同じ入力/精度で合法な場合に試す。未測定や不成立を明記。解像度/frames/steps/品質を勝手に変更しない。
- 3B.1外部VAE peak6.8456GiB、video28.0642秒/audio0.2829秒/output2.7627秒を参考値としてnative実時間と比較。TE5.728865秒/load26.639926秒は旧推定なので実測へ置換。
- h3_open/set/render/free_vram/cancel/close、連続生成、prompt/ref/shape/weight/LoRA/precision/residency変更、失敗後replan、cache hit/miss、graph/eager、streamingの実APIを検証。caller-owned pointerとgraph/lease、sticky fatal、非同期の合法境界のstatus、partial output/失敗時の公開防止を保持。
- GPU lockと専用process。予算cap/故障注入を優先し実driver OOMを誘発しない。context破損と通常allocation失敗を区別。warm後のGPU/host/pinned free/リーク・orphansを計測。実際の動画を連続2本以上生成し、再実行結果・解放・時間を検証する（必要なnative pipeline成立後）。

### P5 End-to-end品質・性能・初回PR用の残gate

#### 品質と試験fixture

1. toy boat: 既存公開CC0 fixtureのprompt/seed702026、640×1152、141frame、LCM/simple/CFG1/8step、shift12/3、Eros INT8、追加LoRAなし。これは既に承認された内部smoke/regressionであり、本家canonicalの代替ではない。reference、3B.1 tela+stock VAE、native full pipelineの3本を比較する。同一latentのdecoder比較と全native pipeline比較を分ける。
2. 本家 docs/calibration/canonical_scenes.md のTask→Locked Scene Routingを遵守。必要な公開小fixtureは既存資産を優先し、欠ける場合は同文書の公式公開URLから必要なref/guide/promptのみ取得可（hash/出所を記録。新規大容量model/LoRAの取得は禁止、欠ける場合はblockerとして報告）。Ref2VAはscene1/2、I2Vはscene3、明瞭な新規生成speechはscene4等、実対応modeの正しいscene/seed/ref/model/LoRA/knots/音声modeを維持する。forced/reused audioを新規音声生成の成功とは称さない。
3. canonicalの標準Spark onは今回未対応。**Volta Denseとの比較では両側を明示的にSpark offへ揃え、canonical asset/prompt/seedを維持する。** これはDense variantであって標準Spark preset完全一致ではない。標準fixtureに必要な他設定を勝手に削らない。本家指定の完全canonical testは別gateとして残す。利用可能な条件で少なくとも対応するref/人物・明瞭音声の検証を優先し、欠測の理由を具体化。
4. 全frame/PCM finite・非blank・非frozen・音声/時間/同期、VAE oracle、PSNR/SSIM、TE/DiT層別/latent/出力誤差を分ける。人物同一性、動き、リップシンク、音質を依頼者が直接確認できる媒体を作る。Codexが視聴/試聴できない場合は明記。元音量を保持し、小音量時のみ同じgainの診断用コピーを別途作る。単一fixture合格を全モデル品質に一般化しない。
5. 公式Sage/modern golden、dual sm86/89 canonical PSNR/SSIM、full-model CFG1/2 graph、Windows、既存modern実機性能無劣化はPR前の必須gate。手元に実機がなければNot runとし、再現command・必要環境・残gateを具体的に記録。RunPod課金や外部連絡はしない。CPU/modern buildだけでGPU非劣化合格とはしない。

#### 性能と完了目標

- native全生成のprocess wall、h3_open/load/configure、TE/vision/encode/pack、refiner、DiT（各step/block/fast head率）、video/audio decode、restore、mux/write、cleanupを実測。初回disk loadとwarm、cache hit/miss、CLI/engine時間、GPU eventとhost wallを区別。計測hook/比較媒体作成を通常生成時間に混ぜない。
- Phase3Aの409.708秒、3B.1の参考473.228秒と比較。旧Comfy実測1569.344秒は同fixtureだが別runである。可能なら同じnative通常条件に合わせたComfy参照全生成を既存隔離環境で計測し、同等品質の条件・違いを明記。異なるsampler/steps/model/conditioningなら速度比を単純主張しない。
- 500～600秒目標に対する実績と不足、stage別ボトルネック、VRAM peak/min free、host pin/RSS、転送量・非隠蔽waitを示す。未実測項目を0扱いしない。W4A16/Sparkの仮想gainを加えない。通常158frames/text512/highは実用性に応じ代表測定し、実測できない全体時間を保証しない。
- 依頼者承認済みDiTの大きな性能退行を起こさない。差が出たら入力/shape、kernel/weight/cache、allocator/stream競合の原因を特定する。必要性のないmicrobench追加や精度fallbackの常用は行わない。

## 4. 回帰・異常系・受入

基準: 3A CPU54/54、Volta7/7、Python92/92、mutation73/73、negative11/11、memcheck0、racecheck/synccheck10/10、TSan5/5、sm70 spill0/64。3B.1はdecoder harnessの追加5 tests/6mutationでnative変更なし。既存試験は保持し、変更範囲と実行環境に応じ再実行する。件数増減・Fail/skip/Not runは理由付き。modern旧spill Fail4 hot（narrow sm86）は成功に変更せず新規退行0を確認する。

追加実API/CPU/L0/L1: tokenizer/positions、GQA/prefix writer/prepare_only、vision ref pack、VAE FP16/FP32・D64/D256・conv/tile/temporal/audio、loader/unsupported feature、CFG/LoRA（対応時）、h3 lifecycle/progress/cancel/output ownership、sampler/lease、全pipeline failure→retry。mutationでscale/axis/mask/cache generation/conv padding/tile seam/audio carry/graph stale/early feature rejection等の意味論を検出する。sm70 SASS/spill、3 CUDA sanitizer、ASan/UBSan/LSan/TSan、style/perf lint、modern buildを適切な代表shapeで検証。全長動画をsanitizerに掛けたとは実施なしに称さない。

| Gate | 判定条件 |
|---|---|
| B1 Native TE | uncached実prompt、token/position/conditioning、対応ref vision/prefix、oracle/finite |
| B2 Native VAE | 同一latentのVideo/Audio decode、適用oracle/品質、必要encode/ref境界 |
| B3 Full engine | 通常CLI/C APIからraw prompt→native動画音声、実機build/link、明示support matrix |
| B4 Lifecycle | 全stage plan/peak、合法offload/cache、連続render・cancel/failure/retry、リーク |
| B5 Quality | toy boat全native＋対応canonical Dense variant、同一latent比較、依頼者用視聴素材 |
| B6 Performance | 全生成実wall・stage時間・容量、500～600秒/2倍目標の実条件付き評価 |
| B7 PR readiness | 最小差分・本家基準・残feature/modern/Windows/公式gate、PR準備への推奨 |

P1/P2は独立に進めてよい。最初の正常なfull renderが出た時点で保存して報告材料にする。B1〜B7はPass/Fail/Blocked/Not run/承認済み保留を区別。3B.1の視聴承認を新native TE/VAEの合格に転用しない。初回PRの対応範囲・必須残gateを明確にする。重大な新設計・品質不合格は原因と最小残作業を提示。追加高速化やupstream投稿に自動続行しない。

## 5. 成果物

- docs/volta/phase-3b.2-report.md（対応範囲、全native動作、TE/VAE oracle、実画質音質、実時間/peak、残gate、初回PR準備推奨）
- docs/volta/native-pipeline.md（通常engine/CLI/C API、stage contract、typed dispatch/feature matrix、allocator/lease/cancel/cache、再現手順）
- native/の最小production source、CMake、実API tests、scripts/volta/の再現harness、docs/volta/benchmarks/phase-3b.2-*.json のbounded manifests。
- backend-integration.md、memory-performance.md、numeric-contract.md、implementation-plan.md、test-plan.md、performance-model.md、README.md、prior-art.mdを更新。3B.1依頼者視聴承認と旧独自barの保留、PR順序変更を追記し、旧報告・実測は上書きしない。
- 依頼者がmandarinで視聴できるfull-native/reference/同一latent VAE比較動画・WAV・代表frame、実path/size/SHA256。専用ignored work領域へ既存許可済みSSH/SCPでコピー、元artifactはread-only。公開GitHubには動画・音声・生tensor・model・binary・巨大raw log・外部sourceをpushしない。
- 初回Volta PRの対象/対象外、upstreamとの最小差分の整理方針、ライセンス/notice/依存/BUILD・CLA・modern/Windows/canonical gateのチェックリスト。今回はPR作成・投稿を行わない。

## 6. 環境とGit

mandarin編集、sweet V100-PCIE-32GB、CUDA12.9/GCC14、既存 /tmp/tela-volta-phase2a.lock、専用worktree/build/process。既存dirty worktree、ComfyUI/llama.cpp/venv/OS/driver/Toolkit/モデル/常設serviceを無断変更・停止しない。モデルはread-only。新規大容量重み/LoRA/packageの取得、RunPod課金、外部連絡、私的output/workflow/history/chat/認証情報閲覧は禁止。公開fixtureと今回の専用出力だけを閲覧・コピー可。既存ツールで不可能ならblockerとして報告。

開始/終了SHA、upstream固定SHA、実行command、source/binary/model/fixture/output hash、試験件数/失敗/skipを保存。feature/volta-sm70へ通常commit/push、並行commitを保持、main/upstream変更・force-push禁止。

完了報告冒頭に (1)通常native CLI/C APIで実際に生成できたmode/条件、(2)TE/VAE同一入力oracleと最終品質・視聴path、(3)全生成wall・stage時間・VRAM、(4)回帰/安全性・未対応feature、(5)初回PRに残る必須gateと推奨判断を記載する。

**次の承認単位は初回Volta PR準備（従来Phase5を前倒し）。W4A16、Sparkは別PRの後続開発とし、今回もPR投稿も自動開始しない。**

以上。
