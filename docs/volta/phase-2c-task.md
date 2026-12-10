# Phase 2C 作業依頼書 — Volta Dense Attentionの最終比較と実装

2026-12-10 JST / maestro-mu/tela / feature/volta-sm70

前提: [Phase 2B.5報告](phase-2b.5-report.md)、[Prior Art台帳](prior-art.md)、[Dense Attention境界](dense-attention-interface.md)、[性能モデル](performance-model.md)、[実装計画](implementation-plan.md)。

## 1. 目的と承認範囲

Phase 2B.5の成果を受け、W8A16とFP32内部状態を今後の主設計候補とする。Phase 2BのFP32基準leaf・K分割/INT64 leafは数値検証用に保持する。品質の最終採用判定は実activation/全DiT/生成gateで行う。

次はP2-04のVolta Dense Attentionを実装する。ただし、Prior Art Firstに従い、**Phase 2Cの前半(C0)で追加の先行方式比較を完了してから、後半(C1)のproduction leaf/adapter実装方式を決める。** 調査だけを別Phaseに分ける必要はない。性能・数値・容量・権利の根拠が揃えば同じ作業内でC1に進んでよい。

最優先の追加候補はpeisukeのSm70 FlashAttention-2 (FA2)。先行tlsneo WMMAとPyTorch CUTLASS FMHAはPhase 2B.5でsweet実測済み。llama.cpp Volta Attention schedulingもソースで比較し、有望で実行可能なら隔離probeを行う。

GEMMのFasterTransformer型fused decode、PR #235のwarp/MMA単位BF16 scaling、W8A16/W16A16 production再設計は別承認単位（2B再設計）に残す。今回必要なdtype/scale/prepare契約は先に合意可能な形へ整えるが、GEMM側を全面実装しない。Spark、full engine/DiT、Qwen/VAEの全統合も別Phase。

## 2. C0 — Prior Art Firstと追加の実機比較（方式確定gate）

### 2.1 最新情報・固定ソース

開始時と方式確定時にupstream main、Issue/PR、新規forkを確認し、prior-art.mdを更新する。特にPR #235の差分/レビュー/性能要求、Volta対応の新規候補、upstreamのAttention・QKV・norm・LoRA契約変更を確認する。無断でmainへmerge/rebaseしない。

最低限の比較対象:

- [peisuke/flash-attention](https://github.com/peisuke/flash-attention/tree/b12f7a818695b6d94b66a327387533822e76670d) / v100-sm70-support、既知SHA b12f7a818695b6d94b66a327387533822e76670d。Sm70 8x8x4、non-ldmatrix load、PV用P buffer、tile/SMEM/register制約を実コードで確認。最新HEADも調べる。
- [tlsneo/tela-v100](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17)。BM128/BN64、8warp、WMMA online softmax、FP32 output、strided input。Phase 2B.5の別cloneとadapterを再利用する。
- Phase 2B.5のPyTorch Sm70 CUTLASS memory-efficient Attention。固定PyTorch/CUTLASS revision、既存wheel、最良layout、FP16出力とFP32変換の境界を維持。
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0bc838c75ca2daedab8791077f954a0b8eff0c15) の fattn/fattn-mma-f16 Volta経路。長L/H3向けのtile、warp配置、shared memory、GQA、mask/scale/出力契約を比較。LLMのdecode性能をH3の長L full Attentionへ換算しない。
- 新規のSm70 CUDA/C++ FA、xFormers系、他engineのAttention候補。実際のsm70 support、license、依存を確認。既存候補より有望な根拠があるものに絞る。

peisuke FA2は実際にsweet上で隔離build/runを試みる。既存CUDA12.9/GCC14と既存torch環境を壊さないよう、専用clone/buildまたは限定forward harnessを使う。必要なら既存環境に依存しない一時venvを提案するが、大容量package取得やsystem変更は無断で行わない。失敗時はcompile error/dependency/権利などの具体的根拠、最小の対処と残る比較不確かさを報告する。未測定を遅いと判定しない。Python/ATenをtela runtimeへ持ち込まない。

### 2.2 同一sweet比較

Phase 2B.5と同じhalf Q/K/V値、seed、full mask、H56/D128、同じLで比較する。QKVの値が同じでも出力dtypeが異なることに注意。

| L | WMMA BHLD ms | CUTLASS BHLD→FP32 ms | WMMA QKV-stride ms |
|---:|---:|---:|---:|
| 4096 | 16.236 | 14.311 | 16.378 |
| 16384 | 248.707 | 244.796 | 250.407 |
| 30801 | 871.849 | 901.004 | 878.811 |
| 34457 | 1090.111 | 1134.533 | 1098.013 |
| 75626 | 5215.184 | 5828.558 | 5260.853 |

L31222/34878（text512 daily）のAttentionが前回欠測なので、新たに測定する。小shape/短L（128/512/1024等）、rectangular Lq/Lk、causal、GQA、D64/72/128も代表例を測定する。TE/VAEの実shapeは現ソースで確認して別系列とし、H3 DiTの数値に混ぜない。

- BHLD contiguous、BLHD contiguous、fused QKV-stridedを区別。候補が要求するlayout変換を別計測し、最善の合法layout＋prepare/cast込みも比較する。
- kernel-only、copy-only、output cast、prepare-inclusiveを分ける。half outputをFP32にcastしてもnative FP32 accumulator出力の精度と同じにはならない。FP64 oracleで両出力を評価する。
- LSEを必要とするcontractはLSE付き経路で測る。APIがLSEを返さない場合、直接検証できないことを明記し、同一機能の速度と称しない。
- warmup/反復、event/wall、median/min/max、clock/power/temperature/ECC、peak VRAM/workspace、SASS、spillsを記録。前回のclock変動を踏まえ、主要候補を交互に複数回測定し、僅差を勝利と断定しない。
- Roofline: 4*H*Lq*Lk*D（full QK+PV、同Dの場合）、causal/segmentの実仕事量、112 TFLOP/sに対する実効効率、HBM trafficの理論下限、可能なら実hardware counter/HBM利用率を区別する。本家の docs/HOUSE/ROOFLINE_WARLORD.md と PERF_ENGINEERING を確認する。counterを取れなければ推定と明記。
- N²のscore allocationは禁止。独立FP64参照は長Lで少数query×全K、短Lは全出力。finite/LSE/all-masked、尾部、strideを検証した合格値のみ速度比較に採用する。

### 2.3 C1へ進む判断

同一GPU/shape/機能/出力契約での性能、数値精度、容量、依存/ライセンス、実装量を比較表にし、長L/短Lのproduction第一候補を選ぶ。

まず最善の有望方式1つのproduction leafを成立させる。短LのCUTLASS優位等が有意で、他候補の追加維持コストに見合うなら第二backendを追加してよい。候補3つのproduction実装を最初から必須にはしない。将来拡張できるtyped DensePlanを持ち、callerにGPU/shape分岐を散在させない。

Phase 2B.5の最良経路を基準に、実日常shapeで原則同等以上を狙う。小さな差は測定揺らぎと区別。完全mask等の追加機能を含むことによる差は別に説明する。先行より明確に遅い方式を採用する必要がある場合、FA2等の有力比較が阻塞して優劣が不明な場合、権利が解決しない場合は、無断で不利な方式に固定せず結果と代替案を提示する。重要な設計変更・採用判断が必要ならC1を止め、依頼者の判断を待つ。比較不能な候補があるだけで全作業を中止する必要はないが、選択の根拠と残るリスクを明示する。

## 3. C1 — production Volta Dense Attention

### 3.1 構造・dtype契約

native/src/kernels/attn/compat.*等に独立Sm70 leafとadapterを設ける。Phase 2Bのh3_volta source allowlist/central capabilityを拡張する。sm86/89/120のhot path/既定値を維持し、sm70 foundationの未実装model inferenceは引き続きload前に拒否する。

[dense-attention-interface.md](dense-attention-interface.md)の現行契約とPhase 2B.5見直し案を具体化する。

- typed View<T>、要素単位int64 stride、batch、Lq/Lk/Hq/Hkv/D/Dv、mask、segment/prefix、FP32 logit scale/key bias、LSE、workspace。
- half operand＋FP32 running max/sum/output accumulatorを基本とし、native FP32 outputを第一候補、BF16 outputを互換/容量用境界として扱う。half出力のみの外部leafはその精度を独立評価する。
- QKVのFP32入力を第一級として扱い、BF16入力adapterも設けられる契約とする。prefix KV storage、FP32 residual、次のW8A16/GEMMとの接続を考慮。checkpointやpublic C ABIを不用意に変更しない。
- layoutはDiT [L,3,H,D]、Qwen [L,(Hq+2Hkv)D]、VAE interleaved [L,H,3,D] を混同しない。任意stride/batch/Dvをサポートできない場合は明示的に拒否し、実modelが必要とする範囲は未完了gateとして残す。
- CUDA Graphを意識したcaller-owned scratch/stream、measureとexecuteの共通carve、no hot device allocation/host sync/download。cache/graph keyにbackend・shape/layout/precision・mask topology等を含める設計を明記する。本格graph統合は2D以降。

### 3.2 Prepare・range対策

FP32 QK weighted RMSNorm→RoPE→range guard→half layout、VのKV head共通scaleを基本候補とする。Phase 2B.5で修正したepsilon込みpeak-scaled normのoracleを再利用し、既存telaの正規化順序と一致を確認する。

QK scalingが必要な場合、各tileのlogitをsoftmax max/exp前に元スケールへ戻す。key bias ln(weight)もその後。VのscaleはPV部分和合算前、またはhead共通なら最終出力で復元する。別key shardのscaleをLSE merge後に一律適用しない。

同一row/tile内の微小値消失、±200000、1e30、相殺、NaN/Inf、all-maskedを独立oracleで扱う。FP32 fallback/明示失敗等のadmission契約を記録し、未検証のhalf化やclampをしない。FP32 fallbackを選ぶ場合もN² materializationは禁止。実activationでの頻度/品質は3Aで評価。

full FP32 QKV＋half prepareを初期の保守的なlifetimeとする。QKをchunk prepareしfull FP32 Vだけ残す案は容量改善候補。全有効keyのV peak確定前にhead共通half scaleを固定しない。今回V-only lifetimeを必須実装にせず、同一結果/メモリ削減を実証できる場合のみ採用候補とする。

### 3.3 Attention semantic contract

full / causal、rectangular、GQA mapping、segments隔離、prefix可視性/stride、weighted key、valid keys、padding、empty/all-masked (output=0,LSE=-Inf)、tail/partial warpを実装・検証する。

H3 DiT、Qwen LM/vision、Video/Image VAEの現configとflash::Args/attn::Sourceの必要契約を調べる。D64/72/128を代表とするが、他の必須dimがあれば追加。Qwen/VAE全model呼出の統合は別Phase、今回のleafが未対応契約を黙って別計算に置換しない。

SM70のfragment配置はSM75と異なる。ldmatrix、cp.async、Sm75 m16n8k8、INT8 MMAをsm70で使わない。WMMA/Volta MMA 8x8x4等の合法命令、明示的なfragment mappingとSMEM barrierを実証する。

### 3.4 外部コードと保守性

peisuke FA2/CUTLASS/PyTorchなど採用する場合は固定revision、必要headerの推移閉包、ライセンス/notice/CLA、再配布権利を確認する。dropout/backward/ATen/Philox等の不要依存を切り離す。PyTorch/Tritonをtela本体のruntime必須依存にしない。

tlsneo/旧forkの実コードを許諾不明のままcopy/cherry-pickしない。別cloneでの測定と公開forkに転載することは別。独立実装や正当に再利用可能なライブラリによる同等アルゴリズムを採る。現telaの機能を旧forkの狭い契約で置換しない。

## 4. 試験と性能評価

- Phase 2B/2B.5の成果物、数値基準、旧性能モデル入力を保持する。既存CPU suite（前回54/54）、foundation tests、Python tests、modern build/policy regressionを確認する。modern実GPU/Windows未実施は別gateとして明記。
- 小shape FP64 oracleから実日常/H3 production shapeへ進む。全長でfinite scan、sample query×全K、LSE。FP32/BF16/half出力別の許容誤差とadversarial exclusionsを事前定義し、失敗を許容差変更だけで隠さない。
- invalid shape/stride/mask/alias/insufficient scratch、GQA不整合、zero/negative/NaN weight等、C++実APIの不正入力検査。scale復元忘れ、mask方向、LSE、prefix/segment isolationをmutationで検出。
- sm70 SASS、strict spill audit、memcheck/racecheck/synccheck、workspace測定、GPU memory profileを実施。small validationとproduction長の検証範囲を分ける。追加kernelのRoofline（SOL/HBM）分析を記録。
- full engine/CLI未合格を解消できる範囲でbuild blockersを再調査し、次の未対応TU/symbolを記録する。今回無関係な全model portへ範囲を広げず、foundation-onlyとfull engineを区別する。

### 性能モデルの更新

Phase 2B.5の標準FP32/W8A16/full QKV推定を基準とする。

| workload | 初期 s | 最適化仮説 s |
|---|---:|---:|
| practical-141 | 619.424 | 518.648 |
| practical-158 | 734.849 | 611.561 |
| daily-141 (text512) | 746.516 | 629.246 |
| daily-158 (text512) | 916.337 | 764.658 |
| high | 2804.769 | 2271.101 |

前回のAttention追加1.3倍仮定を、今回のproduction leaf実測で再校正する。達成済みの改善を将来の1.3倍係数と重複計上しない。新たな追加高速化仮説は根拠と未測定を明示する。norm/RoPE/prepare/layout/cast/LSE/workspace、長L/短Lと不一致shape、FP32 fallback、32GiB fitとresident blocksを反映。Qwen/VAEやGEMMの未実装コストを測定済みにしない。

Comfy実測1569.344/1939.469秒と比較する条件付き予算、500–600秒への余裕/不足、2倍/3倍、楽観/標準/悲観を更新する。dense-onlyの達成可能性を優先し、Sparkの未実装改善を必須の実測として含めない。Ref2VA重み/合成activationとEros実測のcheckpoint差、生成品質未検証を明記する。

## 5. 成果物・判定gate

- docs/volta/phase-2c-report.md: C0比較と採用理由、C1実装、数値/速度/メモリ、gate、性能モデル、次Phaseの推奨。
- docs/volta/prior-art.md: 固定SHA、追加調査、FA2等の実測/失敗、採否、権利、PR #235と本家性能基準の最新状況。
- docs/volta/dense-attention-interface.md: 確定したleaf/prepare/dtype/layout/scale/LSE/workspace契約、未対応範囲、2B再設計/2Dとの境界。
- native/ の最小production実装・CPU/GPU試験・ビルド/capability更新。比較prototypeは scripts/volta/benchmarks/ に分離。
- docs/volta/benchmarks/、scripts/volta/phase-2c-input.json等: 実測manifest/再現手順/性能モデル、旧データの再現性。
- implementation-plan.md、test-plan.md、README.md、performance-model.md: 達成範囲/残課題/実測を追記。

| Gate | 完了判定 |
|---|---|
| C0 | FA2の隔離実機比較または具体的阻塞根拠、先行WMMA/CUTLASS等との同条件比較、方式選択 |
| C1 build | production Sm70 Dense leaf/adapterのcompile/link/SASS、modern build回帰 |
| C1 numeric | 必須semantic/scale/LSE/shape oracle、invalid/mutation、明示非対応 |
| C1 perf | 実日常/長L/短L実測、prepare込みの先行比較、Roofline、workspace |
| C1 safety | sanitizer/spills/allocator/stream契約、既存CPU/Volta regression |
| C1 model | 実測反映した新予算、GEMM再設計/2D/3Aに必要な変更と残課題 |

Pass/Fail/Blocked/Not runを区別。C0が不十分で不利な方式しか選べない場合は無理にC1を完了させない。production leafの成功をfull engineや動画生成の成功と称さない。

## 6. 環境・Git運用

mandarinで編集、sweetで実GPU。開始SHA、upstream SHA、作業treeを記録。既存CUDA12.9/GCC14、driver、ComfyUI/llama.cpp/venv、モデル、OS/Toolkitを維持。専用build/cloneと既存GPU lockを用いる。既存サービス停止、clock固定、RunPod起動/課金、大容量モデル取得、upstream投稿は不可。私的output/workflow/history/chat/認証情報にアクセスしない。公開/固定試験fixtureと専用試験出力のみ使用。外部コードや重み、巨大ログを公開forkへ転載しない。

feature/volta-sm70へreview可能な単位でcommit/push。main/upstream変更、force-push禁止。開始・終了SHA、実行command、測定環境、試験件数/失敗/skip、未実施を報告する。

完了報告の先頭に、(1) FA2等の実測比較、(2) 採用した方式と理由、(3) production Denseの完成範囲、(4) 数値/実効性能/メモリ、(5) 500–600秒への新見積もり、(6) 次のGEMM再設計への推奨判断を記載する。

**GEMM再設計、Phase 2D、3A以降には自動的に着手しない。**

以上。
