# Phase 2C.1 作業依頼書 — Volta Dense Attentionの機能完成

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 2C報告](phase-2c-report.md)、[Phase 2B.5報告](phase-2b.5-report.md)、[Attention契約](dense-attention-interface.md)、[Prior Art台帳](prior-art.md)、[性能モデル](performance-model.md)、[Phase 2C依頼書](phase-2c-task.md)。

## 1. 依頼者の承認と今回の目的

Phase 2Cの成果を承認する。1Cat H3由来のQ64/K128、Sm70 FP16 Tensor Core・FP32 accumulator/output/LSEを用いる長L Dense Attentionを主方式として採用する。

**短Lに関する性能上の保留を解除する。L≤128の専用最適化は行わない。** L128でtlsneo 0.087ms、今回0.114msという差は許容済みである。短Lの性能が先行方式より遅いこと自体を理由に作業を止めたり、新規short-L backendを追加したりしない。512などで観測された僅差も本フェーズで個別最適化する必要はない。短いsequenceの正しい動作・数値精度・安全性は必須。LはAttentionのtoken数であり動画の秒数そのものではない。

将来のPR/README/性能表に、例えば以下の制約を明記する（今回はupstreamへ投稿しない）。

> The Volta dense-attention backend targets long-sequence video workloads. Sequences of 128 tokens or fewer have not been specifically optimized. Short-sequence correctness is tested; performance may be lower than other implementations.

これは小Lを非対応とする宣言ではなく、性能最適化対象から外す判断である。128以下の全shapeで特定倍率を保証する意味でもない。L128の既測値と計測条件を併記する。他の機能を実現するため別leafが技術的に必要な場合は理由を明記し、short-L高速化だけを目的に増設しない。

今回の目的は**Phase 2Cで未完了だったAttentionの意味論・Prepare・数値契約を閉じ、Phase 2D/3の接続に使えるproduction componentを完成させること**。W8A16/W16A16 GEMM再設計、FasterTransformer fused decode、PR #235のwarp scaling追加比較、全DiT/TE/VAE統合、Spark、upstream PRは別承認とする。

## 2. Prior Art First（範囲を限定）

開始時にupstream main、PR #235、tlsneo、1Cat、関連Volta Attentionの更新を確認し、固定SHA・影響をprior-art.mdへ記録する。今回は長L方式の選定をやり直すことを目的にしない。既知の有力候補の全面再計測は不要。残契約（causal/GQA/segments/prefix/weighted key/D64/72等）に直接役立つ実装・数値対策を優先して調査する。重要な新発見がある場合は根拠と採否を示す。

- 現production 1Cat header: d02a050666497ba88c9c048f656f46ae544fc170、CUTLASS da5e086dab31d63815acafdac9a9c5893b1c69e2。現在の長L leafを回帰基準にする。
- tlsneo b61a7fbb425650accaa0a1021a055ed4b0e5dd17のFP32 Norm/RoPE/scale、GQA、LSE merge、mask契約を参照する。権利未確認のコードcopy/cherry-pickはしない。
- 同じ固定CUTLASSの examples/41_fused_multi_head_attention/kernel_forward.h、1Cat/xormal等の関連kernelについて、必要なcausal offset、bias、stride、LSE、D64/72/GQAへの適応可否を確認する。standalone C++/CUDAで実装可能な最小方式を選ぶ。PyTorch/ATen/Tritonをtela本体の必須依存にしない。
- 外部header closure、BSD notice、再配布/CLA条件を維持する。新たな依存を増やすときは必要性を示す。既存CMakeの固定checkout検査を迂回しない。upstream更新の無断merge/rebaseは禁止。

## 3. C1残作業 — 機能とインターフェース

### 3.1 typed Attention plan / shape / dtype

既存 native/src/kernels/attn/compat.{h,cpp,cu} と compat/layout.h を基礎にする。現long-L fast pathは保持し、必要なsemanticを追加する。既存sm86/89/120のhot path/既定値を変えない。

- prepared FP16 Q/K/V、FP32 accumulator/output/LSEを基本とする。FP32 raw inputを第一級にし、BF16 inputおよびBF16 output adapterを型で区別する。
- batch、矩形Lq/Lk、Hq/Hkv、D/Dv、int64 element strides、tail、非contiguous input/output、packed/interleaved QKV、prefixを明示的に表現する。pointer型とdtype flagが矛盾しない設計とする。
- Hq%Hkv=0のGQA、D64/72/128を実装する。D72のpaddingを用いる場合は元のDに対するlogit scale、zero padding、output truncationを検証する。現DiT/Qwen LM/vision/Video・Image VAE callerの必須shapeを実ソースで再確認し、別D/Dv・Audio VAE D256等の追加必須範囲がある場合は対応可否・必要な次作業を記録する。未対応を暗黙にD128へ変換しない。
- full noncausal、causal（rectangular offsetの意味を現tela callerに合わせる）、GQA、segments/prefix、weighted key、valid lengths/padding、empty/all-maskedを追加する。
- 単一typed planから合法経路を選ぶ。maskやshapeで異なるleafを使用する場合は理由、oracle、workspace、性能を明記する。短Lの最適化を必須にしない。
- Ctx/allocator/graphへ渡す契約を整理する。caller-owned stream/scratch、measureとexecuteの共通carve、no hot device allocation/host sync/download、cache/graph keyの要件を守る。GPU/stream/shape/alias不正を検出する。C ABI/checkpointを不用意に変更しない。

### 3.2 Prepare / Norm / RoPE / range-aware scaling

Phase 2B.5で実証したFP32状態とpeak-scaled normを基礎に、raw FP32/BF16 QKVからprepared halfを作るproduction APIを用意する。

- FP32 Q/K weighted RMSNorm、必要なnorm modulation、RoPE（現モデルのsplit-half、軸、回転順序、partial dims、position semantics）を確認。Qwen/VAEで異なる場合は型付きadapterを用意し、全model統合とは区別する。
- 正規化のepsilonを保持する。先行forkの極小RMS入力のゼロ化を再発させない。Phase 2B.5修正版のoracleを再利用し、ゼロ・定数・subnormal・wide-range（±200000、1e30）・相殺を検証する。
- Q/Kをhalfに入れる前の値域判定を実装する。Q/Kにscaleが必要なら各tileのlogitをsoftmax前に復元する。key bias ln(weight)は復元後に加算する。単一scaleで全BF16/FP32値域を保持できると仮定しない。
- VのKV head単位scaleと復元を実装し、全有効keyのpeakが確定してからhalf化する。別key shardのscaleが異なるならPV partial/LSE merge前に復元する。GQAのKV mapping、prefixとsegmentの可視性、paddingのpeak除外を検査する。
- FP32 reference/高精度fallback/明示失敗の契約を決める。非有限値・有意なunderflow・相殺・FP32自体のoverflowを区別する。無言clamp、異常なhalf化、ゼロ出力による成功偽装は禁止。fallbackが必要ならbounded-memoryでN² score allocationを禁止する。デバイス上のadmission/エラー通知とstream/graph契約を明示し、hot pathの無条件host syncを導入しない。実activationのfallback頻度はPhase 3Aで評価する。
- full FP32 packed QKV保持＋half prepareを初期lifetimeとする。Q/Kをchunkでprepareしfull FP32 Vだけ保持する容量改善は任意。実peak/同一結果が検証できない改善案は2Dに残す。必要なscratchの寿命と最大live setを明示する。

### 3.3 Mask / Prefix / Weighted key

- 現telaのattn::Source、flash::Args、Qwen attend_lm、VAE callerを参照して、mask/position意味論をテストとして先に固定する。causal rectangularのtop-left/bottom-rightを他実装の既定値に任せない。
- prefix全体が可視、current KVはsegment内のみ可視、causalのcurrent local offset、複数segment/prefix slotを検証する。既存prefix KV保存型（BF16等）とstrideを維持できるよう設計する。
- key weight=0はmask、負/NaN等は入力エラー、正値はln(weight)をlogitへ加える。非有限・極端weightの扱いを固定する。padded/invalid keyがsoftmaxやV peakに寄与しない。
- all-masked/emptyの定義をoutput=0、LSE=-Inf、NaNなしとする。APIで拒否するshapeは明示し、計算可能なall-masked queryと混同しない。LSEは自然対数、FP32。merge時のscale/mask/空行を検証する。
- online softmaxのmax/sum/output accumulatorはFP32。half probability等の誤差は独立参照で評価する。N² score allocation禁止。
- 対応できない既存model固有機能は明示的な拒否と残gateを記録する。全モデルを一律対応と称さない。

## 4. 数値・安全性・性能gate

### 4.1 数値

Phase 2Cの実C++ API oracleを拡張する。小shapeは全出力FP64参照、長Lは全出力finite scan＋層別query×全K×全headの独立FP64参照。LSEとoutputを両方検査する。

- L=1/小tail/128/512/1024、矩形、batch、GQA、D64/72/128、各layout、nondefault scale、causal、prefix、segments、weighted key、empty/all-maskedを含む。
- raw FP32/BF16 Prepare→Norm/RoPE→half→Attention→FP32/BF16 outputまでのcomponent試験。prepared input oracleとraw input end-to-end component oracleを分け、入力変換誤差とAttention実装誤差を区別する。
- FP64とのmax abs/relative L2/p99、head/row別誤差、ゼロ近傍absolute error、LSE、nonfinite、scale復元、BF16丸めを報告。adversarialの不合格・数値除外を全体平均で隠さない。閾値を事前に決め、後から緩めて成功扱いしない。
- 実C++ APIのinvalid shape/stride/overflow/alias/scratch、mask metadata、GQA不整合、scale、weight、異なるdevice等を検証する。
- mask方向、prefix/segment isolation、weighted bias、QK/PV scale復元、LSE、epsilon、tail/emptyを壊したmutationが失敗することを確認する。Graph replayはoutput/LSEをpoisonして検証する。leaf graphとfull model graphを区別。

### 4.2 性能

短Lは正常動作の確認と回帰記録のみ。最速化をgateにしない。長Lの既存主経路を不必要に退行させない。

Phase 2CのQKV-strided→BLHD、prepared half、FP32 output/LSE基準:

| L | 旧native ms |
|---:|---:|
| 128 | 0.114 |
| 512 | 0.438 |
| 1024 | 1.029 |
| 4096 | 10.724 |
| 16384 | 162.684 |
| 30801 | 577.912 |
| 34457 | 729.382 |
| 31222 | 596.117 |
| 34878 | 742.870 |
| 75626 | 3604.872 |

旧leafと新leafの同一shape/機能/dtype/layoutを比較する。追加機能による費用は分離し、full noncausalの速い経路を必要以上にgeneral化して損なわない。通常の長Lで再現性のある退行を発見した場合は原因と対策を示す。短L性能の承認済み制約と混同しない。

- 実日常4L＋高負荷のprepared leaf、pack/unpack、raw prepare込み、norm/RoPE/scale、LSE/output cast、fallback等を分離測定する。Qwen/VAE固有shapeの測定を別系列で記録する。既存GEMMを変更しない。
- warmup/反復/event/wall、clock/power/ECC、workspace/peak、external dependenciesを記録し、前回と可能な限り同じ環境で比較する。高負荷がfitしない場合は実shape/chunk/失敗を記録する。
- 本家ROOFLINE_WARLORD/PERF_ENGINEERINGに沿う。QK+PV full FLOPs、maskを含む実仕事、112 TFLOP/sと前回TC実測上限96.334 TFLOP/sの違い、実HBM利用率未計測と理論traffic下限の区別を維持する。ncu/nsysの無断導入はしない。
- CUDA memcheck/racecheck/synccheck、sm70 SASS、strict spill、memory profile、CPU/Volta/Python回帰を実行する。小shape sanitizerと長L性能測定のscopeを区別。modern buildを維持、sm86/89実GPU/Windows/full modelの未実施は明示する。

### 4.3 性能モデル更新

Phase 2Cの標準FP32/W8A16/full QKV推定を保持し、実装したPrepare/Norm/RoPE/scale/pack/cast/Attentionの実測、workspace/lifetimeと32GiB fitに置き換える。旧proxyの重複加算を避け、同じ機能にかかる時間を二重計上しない。

| workload | 前回初期 s | 前回最適化仮説 s |
|---|---:|---:|
| practical-141 | 511.692 | 491.436 |
| practical-158 | 603.313 | 580.597 |
| daily-141 (text512) | 575.181 | 554.661 |
| daily-158 (text512) | 667.670 | 644.701 |
| high | 2210.265 | 2160.426 |

Comfy server実測1569.344/1939.469秒に対する条件付き倍率、500～600秒、楽観/標準/悲観、各stage時間、resident blocks/VRAMを更新する。実activationのfallback率、GEMM追加1.2倍、固定投影3%等の未測定仮定は明記する。長Lの改善を再び将来1.3倍係数として加えない。Sparkは未実装で目標達成の必須条件にしない。Ref2VA/合成activationとEros baselineのcheckpoint/品質差を残し、動画生成の実測とは称さない。

## 5. 完了条件・成果物

| Gate | 条件 |
|---|---|
| C1.1 prior art | 残契約に関連する最新source確認、採用範囲・権利・依存 |
| C1.2 semantic | full/causal/GQA/rectangular/segments/prefix/weighted/padding/empty/LSE、必須D64/72/128、各layoutのoracle |
| C1.3 prepare | typed FP32/BF16入力、Norm/RoPE/range-aware QK/PV、出力型とadmission契約、adversarial |
| C1.4 safety | 実API invalid/mutation、sanitizers/spill/SASS/graph、scratch/allocator、modern build/既存回帰 |
| C1.5 perf | 長L fast pathの維持、prepare込み実測、短L制約の文書化 |
| C1.6 model | 新予算、容量、未測定、GEMM再設計/2Dの接続境界 |

Pass/Fail/Blocked/Not runを区別する。必須contractが未完了の場合は具体的な原因・最小の残作業・次の判断を示し、完全対応と報告しない。短Lで先行より遅いことは今回の承認済み制約であり、これだけを理由に停止しない。

成果物:
- docs/volta/phase-2c.1-report.md: 完了範囲、各gate、数値/速度/容量、未完了、次Phase案。
- docs/volta/dense-attention-interface.md: 確定契約、対応機能、dtype/scale/workspace、admission、短L非最適化、後続接続。
- docs/volta/prior-art.md、README.md、implementation-plan.md、test-plan.md、performance-model.md: 今回の承認・調査・実測と残gateを追記。旧報告・manifest・履歴を改変しない。
- native/ の最小production実装と試験、scripts/volta/ の再現可能な比較・検証コード、docs/volta/benchmarks/ のmanifest、phase-2c.1-input.json等の性能モデル入力/出力。
- 将来のupstream PR向け制約文（L≤128は専用最適化していない、正常動作の試験は実施）、性能表と既知の未対応範囲。実際のPR投稿は行わない。

## 6. 環境とGit

mandarin編集、sweet実GPU、開始branch SHA/上流SHA記録、CUDA12.9/GCC14、既存V100 PCIe 32GB環境を保持。専用buildとGPU lock、公開/固定試験fixtureと今回の専用試験出力を使用する。既存ComfyUI/llama.cpp/venv/driver/OS/Toolkit/モデルを無断変更しない。サービス停止、clock固定、RunPod課金、新規大容量モデル取得、私的output/workflow/history/chat/認証情報閲覧、外部連絡は禁止。外部source/重み/binary/巨大ログを公開forkへ転載しない。

feature/volta-sm70へreview可能な単位でcommit/push。main/upstream変更、force-push禁止。開始/終了SHA、実行command、source hash、試験数/失敗/skip、実測範囲を記録する。

完了報告は(1)長L方式維持と短L承認の反映、(2)semantic/Prepareの完成範囲、(3)数値/異常系/安全性、(4)長L・prepare込み実測、(5)更新性能モデルと残gate、(6)GEMM再設計への推奨判断の順で要約する。

**GEMM再設計、Phase 2D、3A以降は別承認とし、自動着手しない。** full engine/CLIの未対応TUは記録するが、この段階で全model portへ範囲を広げない。sm70 full model inferenceの早期拒否を維持する。

以上。
