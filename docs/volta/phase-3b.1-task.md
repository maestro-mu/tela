# Phase 3B.1 作業依頼書 — 同一VAEによるDiT生成品質の比較

承認日: 2026-12-11 JST
対象: maestro-mu/tela / feature/volta-sm70
前提: [Phase 3A報告](phase-3a-report.md)、[DiT trajectory契約](dit-trajectory.md)、[Phase 3A provenance](phase-3a-provenance.md)、[数値契約](numeric-contract.md)、[メモリ・性能管理](memory-performance.md)。

## 1. 目的・今回の承認範囲

Phase 3Aの全50block×8stepの実行、性能・メモリ・安定性の成果を承認する。数値品質の最終判定は保留する。

Phase 3Bは段階的に進める。今回3B.1では、Phase 3Aで既に生成したnative telaとComfyUI参照の最終Video/Audio latentを**まったく同じ既存ComfyUI VAE**で復元し、実際の動画・音声を比較できる状態にする。

native TE/VAEの移植を先に始めない。DiTの違いとVAEの違いが混ざる前に、依頼者が動画を視聴・評価できるようにする。今回の報告・比較動画を得てから、3B後半の実装またはDiT精度改善を承認する。W4A16/Spark/INT4、通常full engineのcapability解除、upstream PRは対象外。

Phase 3Aの正常実行結果:
- Eros INT8 ConvRot、640×1152、141frames、LCM/simple/CFG1、8steps、shift video12/audio3、seed702026、追加LoRAなし。
- native DiT wall409.707816秒、同一checkpointのComfy参考DiT1537.297396秒（hook費用・演算precision差あり）。
- 全生成条件付き予算488.070148秒（TE/VAE/load/output未実測proxyを含む）。
- native通常実行の観測VRAM27.453GiB、最小free4.280GiB、全50block共有Arena7.010664GiB。
- 最終latentのComfy参照に対するrelative L2: Video15.754896%、Audio12.158109%。cosine0.987629/0.992599。これらを動画画質の劣化率と解釈しない。

独自Block49 raw/row/LSE基準の未達は承認済み保留。上流必須基準、実overflow/NaN/Inf、semantic、異常系は維持。Comfy参照はW8A8相当、nativeはW8A16であり、参照との差は必ずしもnativeの品質低下ではない。実品質を先に確認し、根拠なしに誤差を小さくすることを目的にしない。

## 2. 固定fixtureとデータの完全性

Phase 3Aの実source/manifestを再確認して、両側の同一checkpoint、同一conditioning・initial latent・noise・sigmas・全8stepであることを確認する。既存成功出力を再利用し、必要なく400blockを再実行しない。

| 対象 | 固定内容 |
|---|---|
| checkpoint | 10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors |
| checkpoint SHA256 | 267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2 |
| input fixture SHA256 | 66a656b6d9bfc394c8929aef4e382464295f9e121eef18ab368d8abf8fe4cbed |
| native Video | final-normal/video.safetensors::latent、F32 [1,24,42,72,40]、export scale1 |
| native Video SHA256 | e19ea84dd8509f1bb4eca708760735146a5d5b64645e28c859edc502d2211e91 |
| native Audio | final-normal/audio.safetensors::latent、F32 [1,32,2,235]、carry除去済み |
| native Audio SHA256 | 6b0f95ef30f637248b25e4b8dcdac6247ba6ce1c5b98d5c26f3b09ccd3dbc784 |
| reference | Phase3A identityで検証済みのfinal-latent.safetensorsのvideo/audio（final-carriedではない） |

実pathはphase-3a-input.json/reference.json/trajectory.json、ローカルidentity/run.jsonを参照して確認。専用 sweet tela-phase3a/build-phase3a/ の既存fixtureだけにアクセスする。全8stepと部分stepの出力を取り違えない。すべての元artifactをread-onlyで保持し、hash不一致なら停止して原因を調査する。

Audio native exportは既にcarry scale4を除去している。再度/4しない。ComfyのLATENT dict/AV nested tensor、VAE process_in/process_out、latent formatのshift/scale、audio stereo/channel ordering、video temporal/spatial orderingを実sourceで確認し、両側同じVAE入口へ渡す。final-latentのcapture境界がKSamplerの実出力と一致していることを確認。必要なら既存referenceの保存tensorとKSampler出力の対応を独立roundtripで確認する。手元のtensorに根拠のないrescaleやcropを適用しない。

## 3. 同一VAE復元（最優先）

既存ComfyUI SHA 9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac のsourceを調査する。Phase2Aのcomfy_baseline.pyのgraphと、H3のactual VAEDecode/VAEDecodeAudio/CreateVideo/SaveVideo実装を使う。

既存モデル:
- minimax_h3_video_vae_fp16.safetensors
- minimax_h3_audio_vae_fp32.safetensors

VAEファイルの実path・byte size・SHA256・dtype/実compute dtype、tiling、device/offload、decoder config、audio sample rate、fpsを記録。両入力に同じモデル/設定/コード/量子化/精度を使用する。V100上でFP16 storageが実際にFP32へcastされる等の挙動を明記する。VAEの新規ダウンロード禁止。

新しい隔離ComfyUI port/base-dirと専用custom node/harnessを作り、指定した2組のsafetensorsからLATENTを構築してVAE decodeする。既存service/source/venv/custom_nodes/output directoryを変更しない。UNETLoader/KSampler/CLIPTextEncodeを今回の復元graphへ入れず、DiTをGPU常駐させない。GPU lockを使用。nativeと参照を順次decodeし、同時に大きいVAE workspaceを二重確保しない。既存の合法なtiling/offloadが必要なら両者同じ設定で行う。

- reference video/audio latent → reference decoded frames/PCM。
- tela video/audio latent → tela decoded frames/PCM。
- デコード後のraw frames/PCMを、同一設定での可逆または十分な精度のローカル保存・比較に使用する。大きな動画tensorは必要に応じchunk/逐次集計とし、全フレームのFP64複製を常時保持しない。
- 生成動画は640×1152、141frames、24fpsを想定（実decoder出力で照合）。実duration、audio sample rate/channels/length、A/V同期、色範囲・画素形式、必要な既存mux処理を記録する。音声を無断で正規化・置換・トリミングしない。元Comfy pipelineが行う処理は両者同じにする。
- reference/telaを同一codec設定でMP4(H.264＋対応audio)へmux。元解像度の2本を必須成果物にする。比較用side-by-side動画・代表フレーム比較画像は追加成果物。比較動画の音声は切替/別ファイル等の明確な方式を採り、両音源を無断で混ぜない。

正常性: 全141frames/PCMのfinite、非blank、非frozen、audio clipping/無音、expected shape/duration、ffprobeで実streamを確認。音声が静かなこと自体を不合格にせずpromptのGentle water ripplesと照合する。実出力が異常なら、まずlatent format/scale/channel/temporal mappingの誤りとdecode自体の問題を排除する。

## 4. 品質比較・依頼者による視聴

今回の主目的は**数値差が実際の生成品質にどう現れるかを確認すること**である。単一のPSNR/SSIMやlatent誤差だけで合否を決定しない。

公開toy boat prompt:
既存 comfy_baseline.py::PROMPT を変更しない。青い木製の玩具の船、白い水盤、透明な水、固定カメラ、緩やかな船の移動と水の波紋、同一船の維持、音声は水の音（会話・歌・音楽なし）。

比較:
- 画像同士: 同一frame indexのPSNR/SSIM、pixel MAE/RMS、代表frameの差分。可能なら既存環境だけでtemporal difference、frame間の変化・flicker、時間方向の一貫性を測る。実装・data range・色空間・frame集計範囲を明記。追加LPIPS等のモデル・packageを無断取得しない。
- 音声同士: 同一sample rate/channels・実lengthのwaveform relL2、RMS/peak、clipping、silent fraction、相関、必要ならSTFT magnitude差。比較のためにgain/time alignmentを調整する場合は未調整結果も残す。サンプル差を聴感品質の劣化と同一視しない。
- 視覚比較: 船の形・色・一貫性、水盤・背景・水面、自然な動き、輪郭や破綻、明滅、promptへの適合。
- 聴覚比較: 水音の自然さ、異音・割れ・無音・同期等。
- PSNR/SSIMのupstream VAE基準は同一latentのdecoder比較等の対象条件を確認する。異なるDiT latentを同じVAEでdecodeする今回に、その閾値をそのまま強制しない。適用できる本家必須条件は守る。最終PR前の公式fixture/dual modern GPU gateは残す。

Codex自身が動画再生・音声試聴できない場合はその旨を明記し、frame/数値解析を実視聴と称さない。依頼者が視聴するための2本のMP4、比較画像/動画を**必ず**提供する。画質・音質を判断するための素材を揃えることが先決。

## 5. 性能・メモリ

DiTは前回の409.707816秒実測を使う。今回VAEのload、Video decode、Audio decode、output encode/mux/save、host wall/GPU event、peak/free、host RSSを各入力で別計測する。cold/warmとVAE model cache、first callの費用、raw frame分析や比較用動画作成の費用を分離する。

Memory–Performance Co-optimizationを維持。既存VAEの実測と合法なplan/tilingを記録し、OOMで途中失敗する場合は解像度/フレーム数を変えず、既存の同品質の省メモリ経路を検討する。失敗時cleanup、GPU/host memory release、別入力decodeを検証する。24/32GiBの全native pipeline fitを今回の結果で保証しない。

全生成予算は旧488.070148秒のうち未実測VAE/output proxy（Video41.737338秒、Audio0.431767秒、output3.782838秒）を、実際に比較可能な既存decoderの値で置換する参考計算を作る。TE/loadのproxyは区別し、native TE/VAEの時間と称さない。DiT+外部VAEの部分パイプラインの実測と、完全nativeの将来予算を混同しない。W4/Spark効果は加えない。

## 6. 次の判断・追加調査の条件

3B.1では比較出力の生成と品質判断材料の整備に集中する。依頼者による視聴を経て次に進む。

- 十分な生成品質であれば、現在のW8A16/Attentionを保持してnative TE/VAEとpipeline統合へ進むことを推奨。latent差の最小化だけを目的とする大規模再設計は不要。
- 画質・音質に問題がある場合は、同一latentのVAE入口検証を先に行い、そのうえでW8A8/W8A16差、Attention K half誤差、RoPE、refiner、後段block等を同一inputの限定実験で分離する次作業を提案する。いきなり全DiT FP32化や全stepの巨大captureを行わない。
- 判定が曖昧なら追加公開fixtureの提案をする。今回の単一toy boatから全prompt/LoRA/Ref2VA/FL2VAの品質合格を主張しない。

今回の作業中に品質問題が見つかっても、根拠なしにguard/数値基準を変更しない。native kernelの変更は原則なし。必要なdecoder adapter・テストharness・報告のみ。Prior Art Firstはdecoder境界、native移植の接続点の調査に限定し、今回未承認のnative実装は開始しない。

## 7. 成果物と受入条件

| Gate | 条件 |
|---|---|
| Q1 identity | 同一checkpoint/input、全8step最終latent、hash・VAE入口の確認 |
| Q2 decode | 同一Video/Audio VAEで両方を全量復元、正常性・A/V format確認 |
| Q3 comparison | 両者の数値比較、代表frame、品質の観察/未視聴範囲 |
| Q4 review media | 依頼者が直接視聴可能なローカル動画2本と比較素材 |
| Q5 memory/performance | decode各stage実測、VRAM/host peak、cleanup、参考予算 |
| Q6 decision | 3B後半か精度調査かの推奨、未判定事項、依頼者の視聴待ち |

- docs/volta/phase-3b.1-report.md（結果、identity、decoder条件、比較数値、観察、実行時間・VRAM、視聴方法、次の推奨判断）
- scripts/volta/benchmarks/quality/ 等の再現可能な限定decode・比較・検証script、docs/volta/benchmarks/phase-3b.1-*.json のbounded manifest。
- native/sourceの変更は必要がない限り行わない。既存report/manifestを保持。README/implementation-plan/test-plan/performance-model/numeric-contract/prior-artへ必要な追記。
- ローカル視聴成果物（推奨命名 reference.mp4、tela.mp4、side-by-side.mp4、比較frame画像、必要に応じreference.wav/tela.wav）。新規専用ディレクトリで管理する。sweetとmandarinの間で既存の許可済み接続を使ってmandarinから視聴できる場所へコピーし、**実際の絶対path、file size、SHA256、視聴方法**を完了報告に記載する。コピーできなければsweetの実pathと既存SSH/SCPによる具体的な取得コマンドを提示。公開GitHubに動画・音声・raw tensor・重み・巨大raw logをpushしない。新規外部uploadや公開URL作成はしない。

Gate Q1〜Q5のPass/Fail/Blocked/Not runを区別する。Q6の最終品質は依頼者の視聴まで保留。VAE復元成功だけで同品質高速化や本家公式gateの合格を宣言しない。native移植/PR前の残品質gateは明記する。

## 8. 作業環境・Git

mandarin編集、sweet V100-PCIE-32GB、既存CUDA12.9/GCC14、既存 /tmp/tela-volta-phase2a.lock、専用build/process。Phase3Aの成功artifactと既存dirty worktreeを保護する。既存ComfyUI/llama.cpp/venv/OS/driver/Toolkit/モデル/サービスを変更・停止しない。新規モデル取得、RunPod課金、私的output/workflow/history/chat/認証情報閲覧、外部連絡は禁止。今回の公開toy boat fixtureと専用出力のみ閲覧・コピーを許可する。既存ユーザー生成物にはアクセスしない。

開始/終了SHA、固定source、model/fixture/output hash、実行command、試験数・失敗・skipを記録。feature/volta-sm70へ通常commit/push、main/upstream変更・force-push禁止。旧結果は上書きしない。

完了報告冒頭に、(1)2本の比較動画を正常に生成できたか、(2)依頼者が視聴する実ファイルの場所、(3)映像・音声の比較結果と未視聴範囲、(4)decode時間・メモリ・参考全生成予算、(5)native移植/精度調査への推奨判断を記載する。

**今回は3B.1の比較動画を作成したところで一度区切る。依頼者の品質判断を得てから3B後半のnative TE/VAE・全pipeline統合へ進む。**

以上。
