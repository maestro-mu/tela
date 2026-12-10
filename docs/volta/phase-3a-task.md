# Phase 3A 作業依頼書 — 実DiT全50ブロック・全デノイズステップ実行

承認日: 2026-12-10 JST
対象: maestro-mu/tela / feature/volta-sm70
前提: [Phase 2D報告](phase-2d-report.md)、[backend integration](backend-integration.md)、[Phase 2C.3報告](phase-2c.3-report.md)、[メモリ・性能管理](memory-performance.md)、[数値契約](numeric-contract.md)、[実装計画](implementation-plan.md)、[性能モデル](performance-model.md)、[Prior Art](prior-art.md)。

## 1. 承認・目標・範囲

Phase 2Dの限定DiT統合を承認し、Phase 3Aへ進む。これまでの個別component・代表block・実weight scheduleの実測を、実モデルの全DiT trajectoryの検証へ進める。

- W8A16＋FP32内部状態、W16A16、1Cat full/semanticのhead別選択、V共通scale復元、normal/strict/diagnosticを維持する。短L専用最適化不要。
- 独自raw/row/LSE barの未達は既に承認された保留事項。履歴をPassへ書き換えず、実trajectoryと下流への影響を計測し、最終動画・音声品質は3Bで判定する。上流必須基準、実overflow/nonfinite・意味論・異常系は保留しない。
- Memory–Performance Co-optimizationを継続。容量・安全性・数値品質を必須制約とし、合法な計画の中で実行時間を最小化する。
- 日常0.7MP/約6秒、全生成500～600秒、同品質ComfyUI比2倍以上が最終目標。今回測るのは固定conditioning/latentからの**DiTデノイジング時間**であり、全生成時間ではない。

今回の完了目標は、同一公開checkpointの正しい入力・conditioning・position・modulation・schedulerを使い、全50の異なるDiT blockを各stepで順序通り実行し、全denoise stepを通して有限なvideo/audio latentを得ること。既存loader/refiner/embed/final head/固定投影とshared arena/Slots/Ring/graphへ必要範囲を接続する。TEやVAEをnativeで全面移植すること、最終動画・音声生成とcanonical品質の合格、W4A16、Spark、upstream PRは3B以降の別承認。固定入力を取得するための隔離reference runner/既存ComfyUIは使用可。

## 2. Prior Art First / 実モデル意味論の確認

開始時にupstream main、PR #235、tlsneo、1Cat等の更新SHAを確認し、prior-art.mdへ今回の関連点を記録する。焦点はmodel loader、embed/refiner、time/modality modulation、positions/RoPE、final projection、sampler/schedule、Slots/graph/streaming。採用済み演算方式を全面再比較しない。

- upstreamのdit.cpp、dit_sampler.cpp、dit_weights.cpp、dit_graph.h、model/weight views、nn/f32とdense::Block、samplerの実call graphを追跡する。保存dtype/計算dtype/shape、各stageのinput/output、forward回数、CFG、audio/video/text ordering、位置・軸、mask、ref conditioningを表にする。
- 公開canonical sceneの定義と現チェックポイントの正しい構成を確認。telaとComfyUIのsampler/shift/noise parameterization・step順序・scheduleの差は実コードで照合し、同条件に揃えたときのみ比較する。
- 外部sourceの権利と固定1Cat/CUTLASS root、clean検査、notice、nativeへのTorch/ATen依存禁止を保持する。upstream無断merge/rebase禁止。

## 3. 実入力・同一checkpoint reference（最優先）

Phase 2DはRef2VA重みにErosの正規化済み入力をresidualとして再解釈していた。これは今回のgoldenに使用しない。

- 既存公開Ref2VA INT8 checkpoint SHA256 9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779（20,970,379,616 bytes）を基本とする。公開fixtureは docs/calibration/canonical_scenes.md と既存CC0 toy boat fixtureから選択し、checkpoint/LoRA/condition/seed/resolutionの整合性を実sourceで確認する。既存モデルread-only。
- 同一checkpoint・同じ必要LoRA（該当する場合）・同じconditioning/latent/noise/sigma/位置で、既存合法reference経路からinputと期待出力を取得する。必要LoRAを無断で外さない。初期Dense CFG1、LoRAなしで成立する公開fixtureを明示選択してよいが、別canonical fixtureの成功とは称さない。
- 主試験は640×1152・141frames・8step（実際のrefiner/sampler forward数、L、text/audio/video tokensを記録）を目安とする。8step LCM/simple/CFG1等はcheckpointと対応する既存設定で正当化する。base Ref2VAとEros distilled 8stepを同一scheduleと仮定しない。正しい8step fixtureがErosのみなら既存公開Eros INT8 ConvRotのschema/loader適合性を確認し、同一checkpointを比較両側に使う。base用scheduleの違いがある場合は正規の構成と8step性能試験を明確に分ける。品質gateを誤ったscheduleで判定しない。
- seedだけでlatentのbit同一性を仮定しない。実際のinitial video/audio latent、noise、text/ref features、sigmas/timesteps、position IDs、modality/ranges/row_mod、modulation table、refiner outputs等の必要tensorを固定する。shape/dtype/layout/hash/単位/scale/生成元/順序を記録し、loaderの整合性を検証する。
- referenceは同一checkpointで実行可能な隔離ComfyUI、既存数学参照、上流合法runner等を採る。異なる量子化・precision・conditioning・samplerならその差を明示。公式golden未実施を勝手にPassへしない。
- 可能なら同じ入力でblock0/24/49の各step、全stepのDiT prediction、更新latent、final video/audio latentを取得する。巨大な全block tensorを全step保存せず、層別row・統計/hashと必要な少数fixtureに限定する。必要な場合は専用隔離processで再取得する。
- 上記実入力を得られない場合は具体的なblockerと取得手順を報告し、syntheticの完走を実モデルtrajectoryの合格へ置換しない。公開fixture以外の私的output/workflow/history/chatにはアクセスしない。

## 4. Production DiT runnerの接続

### A1: build・loader・capability

h3_volta_ditを基礎に、既存H3 weight loader/metadataと必要なembed/refiner/final/samplerのsource closureを最小限接続する。full engine/CLIに無理にTE/VAEを混ぜない。固定conditioning/latentを受ける明示的なnative DiT entry/harnessを用意する。

- gpu::pick_block/中央policyでSM70合法な保存形式/compute/featureを選び、unsupportedなINT4/NVFP4/FP8、Spark/reuse/DWD/window、CFG2、LoRA等は実装が成立するまで早期拒否。C ABI/checkpoint/modern既定pathを壊さない。
- 限定DiT capabilityとfull model/render capabilityを区別。未対応TE/VAEをstubで成功扱いしない。通常full model load/renderの拒否は維持する。
- 全50blockの正しい実weight view、norm/scale/bias、非block重み・fixed BF16 projection、refiner、embedding、final headを接続。W16 final-head実入力を独立oracleで検証する。元モデルの意味論と数値境界を確認し、音声と動画の最終予測を取り違えない。

### A2: shared arena / Slots / Ring

Phase 2Dで最も重要な残gateはBlock ownerごとのarenaを共有すること。L30801では1 owner約7.010664GiB、2 owner試験は約14.021327GiBであった。50 owner分を確保しない。

- dit_sampler.cpp::layout_dit_slots / prepare_dit_plan と既存Ctx/Bump/Arena/Ringを再利用し、FP32 H、latent/history、modulation、refiner/embedding/final head、全50blockの共通scratchを時系列live setから設計する。共通measure/execute carveを維持。必要なら限定DiT用のtyped slot adapterとowner分離を最小追加。
- block bindingは重みsource/version/generation、shape/precision/device/stream、arena lease、全pointerを正しく管理。各blockのimmutable descriptorと共有scratchを分け、借用中のarenaを解放/再利用しない。同一stream順序、Ring copy→compute wait→consumer完了event→reuseの依存を保持。
- 50 residentとstreamingで同一重み・同一順序の結果を検証。1行列snapshot、Q再利用、A16直接FP32 output、chunked MLP、V全有効key peakを保持。今回の実測で容量不足の場合のみQKV chunk/direct prepare等の追加容量策を必要最小限で比較する。
- 実行前planはCUDA free/total、external/allocator/context/graph/weight/reserve/host pinnedを実測。free起点とtotal起点の二重控除禁止。全sampler live set・実確保で0.5/1/2GiB marginを比較する。固定マージンを過剰に強制しない。fitしなければ合法なchunk/常駐/streamingへ切り替え、解像度/frames/step/精度を勝手に落とさない。

### A3: 全DiT・Sampler

段階的に進める。最初にeagerで同一checkpointの1 block→短列→全50block単step→全step。失敗時にどのstage/block/stepかを特定できるtrace/診断を設ける。

- latent/noise→embed/refiner→time/condition/modality table/positions→各block→final video/audio head→scheduler更新を既存意味論どおり実行する。FP32 state/latentの必要範囲、BF16丸め境界を明記。正規化/scale/RoPEを二重適用しない。
- 全50blockの順序、各stepのsigma/timestep、actual forward_count、CFG1の正確な分岐、残差・gate・row_mod、video/audio latentのshape/scaleを検証する。各stepのpredictionを実際に次latentへ反映する。block0の50回反復や独立block resetを全DiTと称さない。
- 同一checkpoint/同一inputのreferenceとのstep別・modality別誤差、finite、max abs/relL2/p99、cosine/RMS等を比較し、誤差の増幅・bias driftを記録。音声と動画を一つのglobal平均に混ぜて問題を隠さない。
- 同じ入力でisolated component、実caller、全step trajectoryを区別。旧Block49の独自raw/LSE未達、今回のnative実head dispatch/値域、下流残差/最終予測/latentの影響を計測する。旧保留の範囲を超えた重大破綻や新しい必須基準不合格は原因を特定し報告。必要性未確認の常時FP32/FP16高低分割を追加しない。
- normalを主要実行とする。strict/diagnosticは代表step/blockおよび既知fixtureで再現し、正常モードと警告/拒否を混同しない。全trajectoryのstrict完走を必須にしない。診断による費用はproductionと分離する。
- fatal statusは列/step/trajectoryのsticky errorとして失われない設計。非同期の合法境界で確認し、失敗latentを成功出力へ渡さない。各block無条件host sync禁止。

### A4: graph / cache / failure recovery

eager成立後にresident graphを接続して同一precision/入力の出力bit-exactを確認する。全stepを巨大な単一graphへcaptureすること自体を目的にしない。graph scope/サイズ/メモリとeager速度の実測で採否判断する。

- graph key/bindingにbackend、shape、precision、policy、chunk/workspace、全固定address、source/version/generation、residency plan、stream/Slotsを含める。同一addressのweight hotswap、shape変更、residency変更、policy変更時はdrain→invalidate→replan→warm→recapture。
- streamingのhost feederを無理にgraph captureしない。実行前host/graph境界とRing leaseを明確化し、必要ならstreaming eagerを合法経路として使う。CFG2未対応のfull-model graph gateは残す。
- 同一入力/seed再実行、poison、status reset、cancel、allocation/metadata failure、途中failure→cleanup→再実行、shape往復、plan切替を検証。budget cap/故障注入を優先し共有GPUを危険な実OOMに追い込まない。CUDA context破壊は通常OOMと区別。
- 実全step runnerを繰り返してVRAM/host/pinned/graph leak、stale binding、arena alias、orphanを検査。最終動画連続生成は3Bの残gate。

## 5. 実測性能とメモリ

Phase 2D標準の全生成推定は508.844秒（感度500.759/526.428秒）、Comfy141実測1569.344秒に対する条件付き比3.084倍。代表blockのL30801時間は約0.999/1.015/1.416秒、non-Attention中央値389.633ms。全50重み＋限定live setは27.157654GiB実確保済み。これらは今回の実full samplerとは異なる。

今回、最初の正しい全DiTの実測を取得し、次の事項を必ず明記する。

- cold load/configure/weight transfer、固定conditioning読込、refiner/embed、各step・全block・fixed projection/final head、scheduler、graph capture/warm、steady、最後のsync/latent出力。GPU eventsとhost wallを分ける。TE/VAEを実行していない時間は0実測とせず未実測別項。
- 全trajectoryで実Q/K/V scale、fast/semantic head数、全head fast invocation数、guard/fatal/warning、block/step/modality別時間を記録。Comfy由来の376/400、163/22400をそのままtela頻度としない。計測hookの費用と通常実行の時間を区別する。
- 50 resident（fit時）と47程度の2-slot streaming、capacity-limited plan。まず通常marginで完走し、追加候補は同じ初期latentで比較する。実full runnerの安全marginと実carve/peak/free/host pinned/graph reserveを記録。2-slot bounded staging 128MiBとpinned tailは候補として評価。全候補の長時間完走が不必要なら同一step実測と限定全step回帰を区別して費用を推定する。
- 2DのCUPTI overlapは47residentでpinned2slot95.655%、staging2slot97.790%。実full runnerのtransfer/kernel overlap、非隠蔽wait、compute contention、initial upload/drainを測る。重複率を直接latency短縮率にしない。既存環境内CUPTI等を使い、未導入profilerを無断インストールしない。
- 基本の実験は日常141frames。158framesやtext512/highは容量・時間の優先度に応じ代表step/planを検証し、未測定の全stepへ無条件外挿しない。高負荷実行を強制してOOMを誘発しない。
- 500～600秒の全生成目標に対し、実DiT時間＋未測定TE/VAE等の別項から予算を更新する。同一checkpoint・同一scheduleのComfy DiT実測と比較できれば優先し、旧Eros baseline1569.344/1939.469秒との違いを明示する。品質が未判定なので同品質3倍を主張しない。実trajectoryが仮定から遅い場合、最も影響するstage/原因を特定し、別承認の最適化候補を報告。退役した1.2/1.3係数・未実装fallback/Spark/W4A16のgainを加算しない。
- Memory–Performance Co-optimization: 合法planごとのresident数、chunk/workspace、ring、実peak/残余、host pin、時間、品質/異常系、実測/推定をPareto表へ。容量最小化そのものを目標にしない。

## 6. 数値・品質判定の境界

Phase 3Aは最終生成品質判定ではないが、実trajectoryの正常性とreferenceへの近さを評価する段階である。既存数値契約と上流oracleを保持。

- 同一checkpointのreferenceがBF16/INT8 activation quant等の場合、weight-only/演算precisionの差と意味論バグを区別。独立FP64/FP32局所oracle、native trace、reference trajectoryを組み合わせ、単一global誤差で合格としない。
- 全stepでvideo/audio latent finite、更新が実際に行われたこと、no unintended zero/stale outputs、scheduler step/scale、modality/gate、final-headの独立参照を確認。step別/最終誤差を報告する。
- 上流公式fixture、Sage実kernel、dual sm86/89 canonical PSNR/SSIM、full model CFG1/2 graph、Windows等の未実施gateを列挙する。独自数学tier504/504を公式合格と称さない。
- Block49独自barの承認済み保留を維持。明らかな計算破綻や新しい重大な誤差伝播があれば、3B移行可否を判断するため原因と改善候補を提示。実video/audio decode・視聴・PSNR/SSIM・品質判断は3Bへ。今回native VAEを追加して動画生成したことにしない。

## 7. 検証と完了判定

既存CPU54、Volta CTest6、Python91、mutation62を回帰基準とする。実runner/Slots/lease/status/graph/schedulerの追加tests、sm70 SASS/strict spill、memcheck/racecheck/synccheck、ASan/UBSan/LSan、memory profile、modern build。sanitizerは小shape/代表integration等の実施範囲と長L/full trajectoryを区別。既存modern spill4件と新規退行を区別する。未実施/skipをPassへ偽装しない。

追加mutation候補: block順序/skip、sigma/timestep、latent更新、audio/video head混同、row_mod/位置、固定projection、arena alias、ring premature reuse、graph stale binding、fatal消失。実caller/runnerで検出する。

| Gate | 完了条件 |
|---|---|
| A1 fixture/build | 同一checkpoint・正規conditioning/latent/schedule、合法sm70 runnerと明示feature gate |
| A2 shared memory | 全50blockで共有arena/Slots、実確保、plan拒否/切替、容量と速度比較 |
| A3 full DiT | 実50block×全step、native video/audio latent、finite/status、reference比較 |
| A4 numerical | stage/step/modality誤差、fixed projection/final head、保留事項の下流影響、上流必須gateを保持 |
| A5 scheduler/safety | resident/streamingの実依存、graph/eager、failure recovery・リーク・回帰 |
| A6 performance | 実DiT wall/event、実head頻度、転送・peak、更新全生成予算 |
| A7 decision | 3Bへの推奨判断とTE/VAE/LoRA/CFG等の残gate |

Pass/Fail/Blocked/Not run/承認済み保留を明示する。実全step完走できない場合はその理由と最小残作業を提示し、synthetic/harnessのみで合格としない。今回の範囲内で解決可能な問題を修正・再測定し、重大な新設計/追加大規模最適化は別判断を求める。

## 8. 成果物

- docs/volta/phase-3a-report.md
- docs/volta/dit-trajectory.md（fixture/hash/shape/schedule、loader/embedding/refiner/modulation/position/head、全step実行契約・referenceと誤差）
- backend-integration.md、memory-performance.md、numeric-contract.md、implementation-plan.md、test-plan.md、performance-model.md、README.md、prior-art.md の必要な追記。旧報告/不合格/manifestを改変しない。
- native/の最小production runner、shared Slots/owner/graph、実API tests、scripts/volta/の再現script、docs/volta/benchmarks/のbounded実測manifest・phase-3a-input.json等のモデル入力/出力。
- 3Bで同一fixtureのvideo/audio latentをdecode・比較するための形式/shape/scale/hash/再生成手順。生tensorは専用ローカル領域のみ、公開repoへ転載しない。

## 9. 作業環境・Git

mandarin編集、sweet V100-PCIE-32GB、CUDA12.9/GCC14、既存GPU lock /tmp/tela-volta-phase2a.lock、専用build/process。公開fixture・モデルread-only。既存ComfyUI/llama.cpp/venv/OS/driver/Toolkit/モデルの無断変更、service停止、clock固定、RunPod課金、新規大容量モデル取得、私的output/workflow/history/chat/認証情報閲覧、外部連絡、upstream PRは禁止。必要な未取得重みがあれば取得せず報告する。公開repoへ生tensor/モデル/外部source/binary/巨大raw logを追加しない。

開始・終了SHA、固定source、実行command、source/binary/model/fixture hash、試験件数/失敗/skipを保存する。並行commitを保持しfeature/volta-sm70へ通常commit/push。main/upstream変更・force-push禁止。

完了報告冒頭に (1)実際に動いたcheckpoint/入力/scheduleと全block/step数、(2)同一referenceとの誤差・video/audio latent、(3)実DiT時間と旧モデルとの差、(4)共有arena/常駐/転送/peak/安全余裕、(5)実head選択頻度、(6)回帰・failure recovery・未検証、(7)3B移行推奨判断を記載する。

**Phase 3B（TE/VAE、動画・音声生成、最終品質評価）およびW4A16/Spark等のPhase 4は別途承認を得る。**

以上。
