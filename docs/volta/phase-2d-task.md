# Phase 2D (P2-05) 作業依頼書 — Volta演算バックエンドとメモリ管理の統合

承認日: 2026-12-10 JST
対象: maestro-mu/tela / feature/volta-sm70
前提: [Phase 2C.3報告](phase-2c.3-report.md)、[Phase 2B改報告](phase-2b-rework-report.md)、[Attention契約](dense-attention-interface.md)、[スケーリング](attention-scaling.md)、[数値契約](numeric-contract.md)、[メモリ性能管理](memory-performance.md)、[実装計画](implementation-plan.md)、[性能モデル](performance-model.md)、[Prior Art](prior-art.md)。

## 1. 承認と今回の目標

依頼者はPhase 2C.3のレビュー後、Phase 2Dへの移行を承認した。

- W8A16 materialized/cuBLASLt＋FP32内部状態を主方式として維持。W16A16、既存FP32/整数参照、normal/strict/diagnosticを保持。
- 1CatベースQ64/K128 full＋Q64/K64 semanticのGPU head単位選択、Vのhead共通scaleと出力復元を採用。短L（L≤128）専用最適化不要。A2 direct-half、A3共通QK scale、常時high/low分割・全FP32 fallbackは採用しない。
- 独自raw/row/LSE barの未達（Block49の3/9 capture、最大head 3.304%、最大row 12.880%、prepared LSE最大絶対差約0.011804）を記録したまま、下流影響とPhase3生成品質の判定まで**保留して統合を進める**。未達をPassに変更しない。上流必須oracle、数値破綻・実overflow検出、既存semantic、strict/diagnostic回帰は厳守。新たな重大異常は放置しない。
- 実入力に基づくpractical141標準予算の代表値は522.429秒（未測定18回に実測mixed最大costを仮定）。515.015/522.429/539.045秒は同じ実装の費用感度であって、3種類のbackendではない。tela全trajectoryの実測値ではない。
- 容量制約・数値品質・安全性を必須条件とし、その中で性能を最大化するMemory–Performance Co-optimizationを維持。目標は日常0.7MP/約6秒の500～600秒、同等品質のComfyUI比2倍以上。安全marginは実測で決める。過剰offload・再計算で安全だけを追求しない。

今回の目的は、独立componentをtelaのproduction caller、Ctx/Arena/Ring、weight streaming、graph/cache、中央capability policyへ接続し、**実モデルの重みと入力で代表DiT blockおよび短いblock列が正しく実行されるところまで**検証すること。実重みの全50blockを格納/streamするメモリ計画・転送harnessは対象に含める。全50blockの実DiT・全denoise stepのtrajectoryと固定conditioning/latentでの生成速度判定は3A、TE/VAE/encode/decodeを含む動画音声生成・品質判定は3Bの承認後。Spark/INT4など新しい最適化、upstream PRは今回の範囲外。

## 2. Prior Art First と現行コードの棚卸し

開始時・採用判断時にupstream main/PR235、tlsneo、1Cat、関連先行engineの更新を固定SHAで確認する。今回の焦点はcaller integration、typed precision/fusion policy、lifetime・weight residency・prefetch・graph。既に決着したGEMM/Attention方式の全面再選定や短L競争を繰り返さない。

- 上流のnn::Linear/Mlp/Norm/Flash、attn::Source、flash::Args、models/h3/dit、dit_sampler、graph/warm cache、Ctx/Scope/Bump/Arena/Ring、vram::Option/pick、gpu::Facts、build target・CLI/doctorの実際の接続点を確認する。
- fused gate/SwiGLU/AdaNorm、row_mod、LoRA (row offset/Kronecker/元基底)、prefix/cache、CFG1/2、window、reuse/Spark等の通常dispatchを迂回するdirect callerも含めた到達表を作成する。各箇所の保存dtype、compute dtype、shape、source file:line、sm70合法経路、未対応時の拒否点を示す。
- 既存modern kernelのsm80+専用ISA（ldmatrix、cp.async、未対応mma、BF16/INT8/FP8等）とVolta対応TUを分離する。未対応TUがlink/dispatchで必要になる理由を特定する。compile stubで成功偽装しない。
- 先行fork/研究は既存の権利条件を維持。外部sourceを転載しない。固定1Cat/CUTLASS root/notice/clean検査、nativeのTorch/ATenなしを維持。upstream無断merge/rebase禁止。

## 3. Backend integration

### D1: sm70 build・capability・feature gating

CMakeのallowlist foundationを実際のcaller integration targetへ広げる。可能ならsm70 engine/CLIをbuild/linkしてdoctorと明示的なfeature制約を確認する。全model portを無理に完成させることを今回のgateにはしない。残TUは具体的なlink/compile blockerと3A/3Bの対応計画を示す。

- 中央のgpu facts/capability/precision policyから、保存形式・計算backend・Attention・fusionを選ぶ。GPU判定を各callerへ散在させない。compile-time ISA guardとruntime選択を別々に検証する。modern 86/89/120の既定path/ABI/checkpointは維持。
- 内部固定conditioning/latent試験用の限定DiT実行経路と一般model load/CLIの公開サポート範囲を区別。未実装の全model inferenceをcapability=trueにしない。対応していない機能はmodel load/plan前に明確な理由で拒否する。既定Spark preset等を無言でdenseや別設定に変えない。明示されたVolta向け設定を使用する。
- BF16 storageとFP32 hidden/residualを区別。INT8 ConvRot storageをcheckpoint全体FP16/FP32へ展開しない。FP8/NVFP4/INT4等未承認形式、Spark/DWD/reuse、特殊window、LoRA未対応構成等はfeature matrixで個別に扱う。

### D2: Linear/Mlp/NormとAttentionのproduction caller接続

主経路はPhase2B改A16 API、Phase2C.3 Attention Component。既存referenceは比較用に保持し、通常dispatchからsm70非合法kernelへ到達しないことをテストする。

- typed FP32/BF16 Linear、W8A16、W16A16、必要固定投影、prepared snapshot/FP32 scale/bias/output、canonical ConvRotを既存nn/DiT callerへ接続。W16 final-head実入力の未検証を残すか、代表実入力で前倒し検証。
- FP32 hidden/residual、RMSNorm/AdaNorm、row_mod、modulation/gate、SwiGLU、out projection、residual addの順序・bias・scaleを既存model意味論に合わせる。融合不可なら最小のunfused実装を採り、数値・性能・容量の費用を測る。既存modern融合を壊さない。
- H3 QKV packed layout、Q/K weighted norm→RoPE→range-aware half prepare、V共通scale、full/semantic選択、FP32 outputを実DiT callerから使用。norm/RoPEの二重適用禁止。QKV stride/軸/位置・音声/動画/テキストtoken区分、mask/weight/prefix/segmentsを維持。
- CFG/window/reuse/LoRA等について、今回の標準Dense DiTに必要なものを実装し、不要/未対応のものを明示する。LoRA対応を称する場合は元基底、offset、Kronecker、row_mod、branch順序を検証。canonical fixtureに必要なLoRAを無断で取り除かない。
- Qwen LM GQA/prefix/cache writer/prepare_only、vision D72、Video/Image VAE D64、FP16 raw/output adapter、Audio D256等は3Bへの具体的なadapter境界・feature matrixを作る。DiT統合に直接必要でない全TE/VAE移植を今回の完了条件にしない。
- 旧strict fixture、正常policy、警告、hard failure契約を保持する。hostがdevice statusを確認できるのは既存の合法な同期境界とする。各blockで無条件host同期を追加しない。連続演算ではfatal statusを上書き消失させず、失敗した結果を成功として返さない。graph/replay時のreset/propagationも含める。

### D3: 代表blockおよびblock列の正しさ

公開Ref2VA実重みと既存Eros/Comfy公開toy boat captureのhash・dtype・モデル境界を確認。異なる重みとactivationを同一checkpointのgoldenと称さない。可能なら同一checkpointの実block input/conditioning/position/modulationを使用し、独立FP32/FP64 referenceまたは同精度の既存合法経路と比較する。

- 小shapeと実L30801を中心にblock0/24/49等の代表block。実M/N/K、全出力finite、層別row/head/column×全K/全key、stageごとのnorm/QKV/Attention/out/MLP/gate/residual誤差を測る。blockを跨いだ誤差伝播を短い連続block列で確認。
- CFG1を最初の対象とし、CFG2は既存model graph/testの同意味論を保持して対応範囲内で試験する。CFG2未対応ならfeature gatingと後続gateに残す。syntheticと実入力の結果を区別。
- upstream必須oracleの該当fixtureを実行可能な範囲で実行。上流のSage実kernel/modern GPU golden等をV100で実行できない場合はNot runとする。数学比較504/504を公式fixture合格に読み替えない。
- 旧独自Block49 raw/LSE不合格の下流影響（out投影、gate、残差、LSE consumer有無）を記録。追加精度経路は実際の破綻/本家必須gate/下流影響から必要性を示す。独自barだけのために全Attentionを高精度化しない。新しい重大不合格は報告して判断を求める。

## 4. メモリ管理と転送 — P0/P1共通の統合要件

### D4: 実live setと安全なplan

既存allocator、Ctx::measure/execute、Arena、Ring、vram::Option/pick、dit_sampler::layout_dit_slotsを再利用する。新規汎用memory frameworkを目的にしない。現実の容量・time制約を同時に扱う。

- stageごとの最大live bytesをmeasure/execute共通carveで計算。FP32 state、raw/staged/half QKV、Q再利用、GEMM/MLP scratch、FC1/SwiGLU/FC2、1行列prepared snapshot、LSE/status、KV/LoRA必要分、ring/transfer buffer、library context/workspace/heuristic、graph reserve、allocator丸め/断片化を含める。TE/VAEは未接続stageの推定として別管理。非同期overlapは同時liveに加算し、時系列で死んだbufferを重複計上しない。
- 不要buffer再利用を優先。既存Q/output overlay、A16直接FP32 outputを保持。Q/K chunkからhalfへ直接prepare＋full FP32 Vだけを保持する案、MLP中間bufferのchunk/融合を必要に応じ限定比較。Vの全有効key peak確定前に共通scaleを決めない。全chunkでcanonical結果・tail・lifetime・時間を検証する。現在の方式で十分なら複雑な改造は延期する。
- CUDA認識total 32494MiB、既存常駐658MiBは過去値。開始時と各planのcudaMemGetInfo/NVML/process/allocator実測を取得し、reserved/externalを二重控除しない。安全余裕0.5/1/2GiBを比較点とし、実測に基づき推奨。総VRAM最小化ではなく合法候補で最短時間を選ぶ。
- chunk、workspace、常駐block数、streaming window、graph/eager、必要な予備領域を列挙。既存vram::pickのfull-fit優先が最速の証明ではない。適切な候補をwarmして実確保し、実行開始前に合法planを確定する。失敗時は旧graph無効化、consumer drain、local arena cleanup、別合法planへの切替。Arena::try_resize失敗時empty等の現仕様に従う。
- どの候補も収まらなければ必要bytes、available、制約、理由を明示して開始前に拒否。解像度/frames/steps/量子化/品質を勝手に落とさない。外部processの後発確保等も考慮し、事前見積もりだけでOOM回避を保証しない。

### D5: 実weight streaming / DMA overlap

これまでの全体性能モデルの重要な未検証仮定はPCIe転送隠蔽である。1/2GiB安全余裕や少数block offloadの時間差が0.2秒前後という推定を無条件に信じない。

- 実圧縮重み、全50block相当のresidency計画と実Ring windowを使い、resident50/50またはfitする最大数、47/50程度、より少ない常駐、memory-limited planを比較する。fitしないcaseは事前拒否。全50block実forwardは3Aへ残す。今回の全weight schedule harnessでは実block相当computeまたは実代表blockの反復など、実際のデータ依存と転送順序を保つ方法を使い、full DiT実測とは区別する。
- pageable/pinned host source、H2D、必要なD2H、snapshot decode、prefetch、event wait、consumer完了→reuseのタイムラインを測定する。既存実測H2D約13.09GB/s/D2H13.56GB/sは参考。PCIe3×16理論値を実効値としない。
- 隠蔽できた転送と隠蔽できないstall、初回upload/prepare、steady state、最後のdrainを分ける。全体compute時間がtransferを上回るだけで隠蔽可能とは判断しない。block/tile間の依存、同時copy/compute帯域競合、ring slot制約を実測する。
- host RAM/pinned budget、RSS、page faults、GPU allocation peak/driver-used、cache lifetimeを測る。bufferの二重化による容量と時間のPareto比較を行う。過剰pinned memoryで他serviceを圧迫しない。
- 日常実shapeで安全marginと常駐数の候補の時間差を測り、旧overlap係数を実測ベースへ修正。全50block/8stepの生成時間をharnessから直接実測したとは称さない。

### D6: 非同期lifetime・Graph/cache・failure recovery

- prepared snapshotはsource version、generation、device/stream、address/layout、dtype、chunk/workspace、policyを固定。Ring producer/consumerの完了event前にreuse/offloadしない。Ctx::scopeのoffset巻戻しはCUDA fenceではない。same-stream順序とcross-stream eventを明示。
- WarmShapeKey/GraphKeyへbackend/revision、dtype、全shape/stride/alignment、chunk、workspace、mask/topology、prefix/slot、policy/warning/status、weight source/version/generation、全binding address、stream、residency planを必要な範囲で含める。値の更新可能なbufferはaddress/lifetimeを固定しcapture順序で更新。graph replayでhost版binding検証が再実行されないことを前提に設計。
- eager/captured/replayの同契約bit-exact、poison、同shape重みhot swap、shape変更、residency/precision/policy変更で無効化→warm→recapture、graph生存中の誤reuse防止を実callerで検証。CFG1/2の既存full model graph gateは未実施なら明記。
- device budget cap、insufficient scratch、allocation失敗注入、fragmentation、cancel/例外unwind、別planへの切替、shape往復、連続代表block列を実行し、失敗後cleanupと次の実行を検証。GPU全体を危険なOOMに追い込まない。注入試験と実driver OOMを区別。CUDA context破壊・device assert等で無条件retryしない。
- 長L/異shape反復でVRAM/host/pinned/graph leak、orphans、stale cache、race、use-after-freeを確認。full動画連続生成の安定性は3A/3Bで閉じる。

## 5. 性能評価と予算更新

Phase2C.3で実QKV同一入力の全invocation中央値1938.494→608.116ms、全400回のComfy由来候補統計で376回全head fast、163/22400 head semantic候補を得た。これはtela統合後のdispatch頻度ではない。

| workload | Phase2C.3 synthetic標準秒 | peak GiB | resident/50 |
|---|---:|---:|---:|
| practical-141 | 512.652 | 30.391497 | 50 |
| practical-158 | 601.242 | 30.588490 | 47 |
| daily-141 | 572.995 | 30.504334 | 50 |
| daily-158 | 667.539 | 30.701328 | 47 |
| high | 2155.170 | 30.569615 | 16 |

標準margin1GiB。practical141実候補頻度overlayは515.015/522.429/539.045秒の費用感度。2GiB marginで47resident、29.602159GiB、512.846秒はsyntheticモデル。今回、これらに実callerのstage時間、fusion/変換、lifetime、allocator、resident/streaming、graph/eager、status伝播費用を反映し、仮定の実効性を検証する。

- 同一shape/precisionでisolated leafと実callerを比較。既存実日常4Lとhighはfit/安全な範囲、少なくとも実L30801でGEMM・norm/modulation・QKV・Attention・out・MLP・residual・転送/同期・launchを測る。
- 単独componentの中央値の和と連続blockのend-to-end event/wallを分ける。実weight準備・cache/initial upload、steady、graph capture/replayを分離。反復、中央値/ばらつき、clock/power/ECC、allocator/peakを記録。上流ROOFLINE_WARLORDとPERF_ENGINEERINGの形式を守る。HBM counter未測定なら利用率を断定しない。
- 既存1Cat長L性能とW8A16を必要以上に退行させない。メモリ余裕を増やす費用と削減GiBをセットで示す。Pareto表に実測値/推定値、legal/failed、chunk、常駐数、ring、safe reserveを記載する。
- practical141の代表値522.429秒を出発点に、実caller/transferで更新した楽観/標準/悲観と未知bucket感度、600/500秒との差、Comfy実測1569.344/1939.469秒への条件付き比率を示す。TE/VAE、実tela trajectory、fallback頻度、実品質の未検証を残す。旧1.2/1.3倍gainやSpark効果を復活させない。
- 目標未達の場合は事実を報告し、最も影響の大きい改善策を特定。数字を合わせるために容量/品質を暗黙変更しない。

## 6. テスト・完了判定

既存CPU54、Volta CTest5、Python85、Mutation46を回帰基準とし、integration testを追加する。sm70 SASS/strict spill、memcheck/racecheck/synccheck、host ASan/UBSan/LSan、memory profile、mutation、modern build。既存modern spill不合格と新規退行を区別し、modern GPU実機/Windows/official canonicalは未実施ならNot runを記録。上流必須テストを消さない。

追加必須mutation: 誤backend、row_mod/gate/LoRA offset（対応時）、norm/RoPE二重適用、scale復元、arena alias/不足、ring premature reuse、graph stale binding、fatal status上書き、cache version不一致。実callerを通す試験で検出する。

| Gate | 判定条件 |
|---|---|
| D1 | sm70 integration build/link、中央policy、到達表・feature matrix、早期拒否 |
| D2 | Linear/Mlp/Norm/Attention実caller、FP32 state、必要semantic/epilogue |
| D3 | 実重み代表block・短いblock列のoracle/finite、数値誤差・下流影響 |
| D4 | 共通carve/actual peak、合法plan、容量失敗時の早期拒否、Pareto |
| D5 | 実重みDMA/streaming/隠蔽・host容量、実測ベース予算 |
| D6 | lifetime/event、graph/cache、failure/replan、リークと回帰・sanitizer |
| D7 | 更新モデル、次3Aでの全DiT実行に必要な残gate、推奨判断 |

D1は今回のDiT統合に必要なlinkが必須。未接続TE/VAE等がfull CLI buildを阻む場合、限定integration targetと具体的な残gateを明記し、全engine完成とは称さない。D3の独自旧raw/LSE未達は承認済み保留として扱うが、hard failure/本家必須不合格/新たな意味論破綻を合格にしない。全gateのPass/Fail/Blocked/Not run/承認済み保留を分ける。実測不能な項目は理由・最小の残作業を示す。重大な問題を隠してPhase3Aへ自動着手しない。

## 7. 成果物

- docs/volta/phase-2d-report.md（各gate、実装、実測、容量、数値、未完了、3A推奨判断）
- docs/volta/backend-integration.md（caller到達表、型、feature matrix、ABI、build、graph/status/lease契約）
- docs/volta/memory-performance.md（実測live set、allocation、resident/streaming、overlap、Pareto、OOM/recovery）
- numeric-contract.md、dense-attention-interface.md、bf16-bridge.md、prior-art.md、implementation-plan.md、test-plan.md、performance-model.md、README.mdの追記。独自barの承認済み保留と本家必須gateを区別。旧報告・旧manifestを改変しない。
- native/の最小production integration、実API tests、scripts/volta/の再現harness、docs/volta/benchmarks/のmanifest、phase-2d-input.json等の再計算モデル。
- 3A向け固定conditioning/latent・実weight・全50block/全stepの最小実行手順と未接続TU/機能一覧。

## 8. 作業環境とGit

mandarin編集、sweet V100-PCIE-32GB、CUDA12.9/GCC14、既存GPU lock、専用build/process。公開固定fixtureと専用生成物のみ、model/weight read-only、source/model/capture hash照合。既存ComfyUI/llama.cpp/venv/OS/driver/Toolkit/モデルの無断変更、service停止、clock固定、RunPod課金、新規大容量モデル取得、私的output/workflow/history/chat/認証情報閲覧、外部連絡、upstream PRは禁止。公開repoへ生tensor/外部source/binary/巨大raw logを転載しない。

開始/終了SHA、upstream固定SHA、実行command、source/binary hash、試験件数/失敗/skipを記録。並行commitを保持しfeature/volta-sm70へ通常commit/push、main/upstream変更・force-push禁止。

完了報告冒頭に(1)production caller接続とbuild/feature範囲、(2)代表block列の数値結果、(3)実メモリ計画とOOM/graph安全性、(4)実転送隠蔽と性能コスト、(5)更新性能予算と目標への差、(6)独自bar保留/本家必須/未検証gate、(7)3A移行の推奨判断を記載する。

**Phase 3A以降の実全DiT/全step・動画音声生成・最終品質判定は別途承認を得る。**

以上。
