# Phase 2B.5 作業依頼書 — Prior Art First：先行技術の比較評価と設計の再選択

承認日: 2026-12-10 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 2A実測](phase-2a-report.md)、[Phase 2B完了報告](phase-2b-report.md)、[BF16 bridge](bf16-bridge.md)、[Dense Attention境界](dense-attention-interface.md)、[性能モデル](performance-model.md)、[実装計画](implementation-plan.md)

## 1. 目的と依頼者の方針

Phase 2Bの成果物は承認済み。ただし、そこで採用した演算方式を最終仕様として承認したわけではない。Phase 2Cの本実装に進む前に、先行開発を徹底調査し、我々の設計とアルゴリズム・数値精度・性能・メモリ・保守性の観点から比較する。

V100向けの先行開発が存在する以上、後発の本プロジェクトが同じ問題を独立に解くだけで、性能でも劣るのであれば開発する意味が乏しい。**少しの手戻りを許容し、優れた方式が見つかれば既存の設計を見直すこと。** 過去の投入工数を理由に現在の方式に固執しない。一方、Phase 2Bの成果は再現可能な基準経路・テストとして保持する。

プロジェクト全体の目標:

- V100 PCIe 32GB上で同等品質・条件のComfyUI比2倍以上、約0.7MP・6秒の動画を500～600秒程度で生成する。
- V100向け先行方式と同等以上の性能を原則として目指す。性能で劣る方式を選ぶ場合は、数値品質、メモリ制約、互換性、ライセンス等の合理的な理由と代替案を示し、依頼者の承認を得る。
- upstreamとの保守性・拡張性を維持し、既存対応GPUの性能を低下させない。

今回の目的は**比較・実証・採用候補の選択**。独立prototypeと必要な限定的な設計変更案を作ってよい。production backendの全面差替、Phase 2Cの本実装、Phase 2D以降の統合は別途承認とする。比較の結果、2Bの一部を作り直す必要があれば具体的に提案する。

## 2. 全フェーズ共通の開発原則

Prior Art Firstを実装前の必須gateとする。

1. 各フェーズの開始時と方式決定前にupstream、関連fork、Issue、PR、最新commit、論文、関連エンジンを確認する。
2. 発見した事例についてリポジトリ・固定SHA・調査日・対象GPU・実装範囲・アルゴリズム・数値基準・性能測定条件・制約・ライセンスを記録する。
3. 単なるプロジェクト一覧で終わらせず、実装候補と比較し、何を採用するか、何を採用しないか、その理由を記録する。
4. アルゴリズムの知見を参考にすることとコードの再利用を区別する。権利の未確認なコードのcopy/cherry-pickはしない。必要なら公開仕様・論文・既存の利用可能なライブラリをもとに独立実装する。
5. 独自実装を目的にしない。利用可能な先行実装をそのまま活用する方が合理的なら、その選択肢も含める。
6. 比較は可能な限り同一実機・shape・dtype・数値契約・測定範囲で行う。第三者のSXM2ベンチとsweetのPCIe実測を直接ランキングしない。差異を明記し、未測定の補正値を実測にしない。

成果物 `docs/volta/prior-art.md` を以後も更新する台帳とし、各フェーズの依頼書・実装計画から参照する。

## 3. 調査対象

### 3.1 tela関連（最優先）

- sfumato-ai/tela の現行main、関連Issue/PR（特に#71）、新規fork・旧GPU対応変更。開始SHAと現在のupstream差分を確認するが、今回無断でmerge/rebaseしない。
- [tlsneo/tela-v100 / feature/ac922-sm70](https://github.com/tlsneo/tela-v100/tree/feature/ac922-sm70)
  - 既知の固定SHA: b61a7fbb425650accaa0a1021a055ed4b0e5dd17。最新HEADも確認する。
  - [W8A16](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I02.2-w8a16.md)、[H256とwide-range](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I02.3-h256.md)、[Epilogue/LoRA](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I02.4-epilogue.md)、[Prepared Weight](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I02.5-prepared-chunks.md)。
  - [FP32 Norm/RoPE/scaled V](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I04.4-norm-rope.md)、[FP32 NN統合](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/features/I04.5-nn-f32.md)。
  - [実重みGEMM試験](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/benchmarks/2026-12-05-I02.6-real-ref2va.md)、[実重みDense NN試験](https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/v100/benchmarks/2026-12-05-I04.6-real-ref2va.md)。
  - 設計文書だけでなく、A16、FP32 norm/attention、WMMA、scratch/chunkの実コードを追う。旧base v0.4.10、SXM2 16GB、POWER9、CUDA12.4、合成activation、実重み使用範囲、full engine未完成という条件を明示する。
- [wawo-123/tela-rtx20xx-sm75](https://github.com/wawo-123/tela-rtx20xx-sm75)：Turing向け実装。VoltaにはINT8 TC/ldmatrixがないことを前提に、BF16対策、fallback、layout、全体統合の知見を調査する。sm75コードがsm70でそのまま動くと仮定しない。

### 3.2 他の推論エンジン・カーネル

llama.cpp、stable-diffusion.cpp、CUTLASS/CuTeのSm70、PyTorchのmemory-efficient Attention、旧xFormersのCUTLASS FMHA、その他Volta向けの量子化GEMM・Attention、MiniMax H3専用推論エンジン（mmh3、h3.c等）を調査する。Spark-H3および関連Sparse AttentionのVolta対応事例も確認する。

対象は例示であり、新規fork・別プロジェクトも探す。実際のsm70対応と単にCUDA対応を謳うものを区別する。検索語、検索範囲、調査日、未確認事項を記録し、先行技術が存在しないとの断定は避ける。無関係な実装を網羅的に読み続けて主要比較を遅らせない。

## 4. 最優先比較: GEMMの数学・精度・実効性能

Phase 2Bの暫定INT8 leafはK≤1024分割＋INT64合算を用いる。M=30801の主要4行列合計674.8ms、約35.2 TFLOP/s（変換・epilogue込み）。Phase 2Aの一括K GEMMは71–78 TFLOP/sだが整数oracleで最大11216差があり、範囲の異なる測定である。先行forkは実H3重みのW8A16でM4096 warm 66.8–76.6 TFLOP/s（SXM2、activation準備/epilogue込み、weight snapshot準備は除外）を報告している。

### 4.1 方式の比較と候補

| 方式 | 位置付け |
|---|---|
| W8A8、K分割＋INT64合算 | Phase 2Bの数値基準・暫定経路 |
| W8A8、一括FP16 TC＋FP32 accumulation | 精度・性能の比較候補。未合格を既定採用しない |
| W8A16、ConvRot回転基底を維持、row scale付きFP16 TC | 最優先の実験候補 |
| BF16/W16→FP32 GEMM | 値域・精度の基準 |
| W16A16、range-aware FP16 TC | BF16固定投影等の高速候補 |
| W4A16、DP4A、その他 | 先行実装の比較・将来の候補。今回の全面実装は不要 |

W8A16は単に既存INT8 activationをhalfへcastするものではない。元のBF16/FP32 activationをFP32でスケーリング・H256変換してからhalfに変換し、回転済みINT8重みcodeをhalfで計算する。元のactivationのINT8量子化を省略する。元重みのscaleとactivationのpower-of-two scaleをFP32 epilogueで戻し、bias等を加える。回転の正規化規約、重みscaleの粒度、H256の向き、K制約、tailをソースで確認する。

式として W≈s_w R^T q_w、Rを正規化された直交変換、x'=R x・2^(-e_x) とすると、W8A16候補は y≈s_w・2^(e_x)・dot(half(q_w),half(x'))+b。W8A8はactivationも量子化し、別scaleを伴う整数dotである。実際のConvRotの規約に合わせて式を確定し、元基底のFP64 referenceと回転基底のreferenceで独立に検証する。W8A16の誤差が小さいことと元のW8A8出力と等しいことは別である。

### 4.2 実機比較（必須）

sweet上で既存Phase 2B leafをbaselineとして再利用し、W8A16（FP32内部状態とBF16 storage入力の両方を可能な範囲で比較）およびrange-aware W16A16の独立prototypeを実装・測定する。既存実行可能な先行コードを別cloneで試験する場合はライセンスが許す範囲に限り、公開forkへ転載せず、既存環境と隔離する。実行不能なら理由を記録し、アルゴリズムに基づく独立prototypeで比較する。

| 行列 | N | K |
|---|---:|---:|
| QKV | 21504 | 5376 |
| out | 5376 | 7168 |
| fc1 | 28672 | 5376 |
| fc2 | 5376 | 14336 |

M=1/128/1024/2048/4096、実日常30801/34457、Phase 1.5の日常31222/34878を優先し、high75626もメモリ・実行負荷の許す範囲で測定する。M chunkとtail、K/H256境界、全Mを処理した時間を明示する。小Mや一部分の測定をそのまま全Mと称さない。

同じ入力/重みを使って、W8A8基準、W8A16、FP64/FP32 referenceを比較する。合成activation（通常分布、外れ値、wide row gains、ゼロ、相殺、subnormal、±200000、NaN/Inf）と、readonlyの既存公開H3 INT8 ConvRot実重みを用いる。まず代表blockの4行列、可能なら50blocks/200行列をsample oracleで確認。モデル全重みの同時FP16展開はしない。実モデルactivationは正規に取得可能な固定試験tensorがある場合だけ利用し、存在しなければ後続Phase 3Aのgateとする。

数値比較は次の二軸を分離する。

- 量子化済み重みをFP64で復元したweight-only referenceに対する誤差（W8A16の数学・実装誤差）。
- 元のW8A8/INT32 dot+scale+BF16 roundingのreferenceに対する差（方式変更による差を含む）。

最終出力のBF16/FP32、scale後のrelative L2/max abs/p99、ゼロ付近のabsolute error、NaN/Inf、overflow/underflowを測定する。量子化モデルで整数厳密性がどこまで必要かは実モデル品質の評価を待つ。INT8追加精度研究やK分割の網羅探索を再び最優先にしない。基準経路は残すが高速候補を整数厳密性だけで棄却しない。

### 4.3 性能の測定境界

TFLOP/sは2MNKを実時間で割る。以下を別々に計測する。

- GEMMのみ（prepared W/X）。
- activation prepare（scale、ConvRot、cast）、GEMM、scale/bias/outputを含むwarm projection。
- 重み展開/snapshot準備を含むprojection（disk/H2Dは別）。
- M chunk/tail全行の実行、workspace/VRAM、FP16/BF16/FP32出力のtraffic。

先行forkと同じM4096および測定境界で照合した後、実日常shapeへ展開する。V100 PCIe 112 TFLOP/s、SXM2 125 TFLOP/sという仕様差は併記するが、単純なpeak比補正を実測同等とはしない。可能なら先行方式そのもののsweet実測を最重要の比較基準とする。

## 5. FP32内部状態とBF16 storageの比較

Phase 2BではBF16 storageをFP32へ展開しpedantic FP32 GEMMを使用している。高速FP16 bridgeは未実装。先行forkのFP32 hidden/residual/norm/epilogue＋FP16 TC方式を有力候補とする。

- BF16 storage＋必要時のFP32/FP16 bridge、FP32 hidden/residual＋A16、両者の混合構成を比較する。全モデル重みをFP32で常駐する意味ではない。
- peak-scaled FP32 RMSNorm、Q/K weighted norm、RoPE、AdaLN、SwiGLU、residual、gate、bias、LoRAの処理順序・dtypeを解析する。
- RMSNormでの二乗overflow回避、epsilonのスケーリング、zero variance、wide dynamic range、scale復元と相殺、subnormalを独立FP64 oracleで確認する。任意のBF16/FP32入力が一つのhalf scaleで可逆とは仮定しない。
- 有望なnorm/scale prototypeを実GPUで計測する。hidden=5376、H56/d128と代表M。HBM traffic、FP32保持による容量増、変換回数の削減、workspace lifetimeを比較する。
- 既存のFP32基準leafは残し、高速pathへの無条件な置換をしない。FP32へ退避する頻度・時間を推定または測定し、未測定の実activation分布を明記する。
- Q/Kはscaleをlogitのsoftmax前に正しく復元すること、VのscaleはPV部分出力を合算する前または共通scaleの場合は出力時に復元することを確認する。先行forkのQ/K正規化後half化とKV head単位V scaleの成立条件を検証する。

FP32 storageによって既存のnn::Linear/Ctx/model ABI、DiT/Qwen/VAE、graph、offloadに生じる変更範囲と保守コストも評価する。性能だけを比較してパイプラインの変更費用を無視しない。

## 6. Dense Attentionの先行方式比較

Phase 2Cの設計を確定するために実施する。今回は全契約対応のproduction移植はしない。

- tlsneoのWMMA Attention、既存PyTorch Sm70 CUTLASS FMHA、vendored CUTLASS Sm70による独立leaf等を比較する。候補ごとのtile、online softmax、QK/PV精度、mask/GQA/prefix/segments/weighted key、LSE、scale、stride、出力layout、workspaceを調査する。
- Phase 2Aの実測（H56/d128、L30801で連続約0.899秒/packed約1.017秒、L34457で1.132/1.332秒、L75626で5.796/8.643秒）を基準とする。
- ライセンス上可能で実行できる候補をsweet上で比較する。小shape oracle、L4096/16384、L30801/34457、高負荷L75626を代表とし、全head・同一Q/K/V・同一mask・FP32基準を使用する。最低限、既存CUTLASS実測と有望な別方式の実測または測定不能の具体的根拠を提示する。
- 先行forkのL4096の単一ブロック統合時間67.17msはAttention単体の時間ではない。可能なら同等のprojection/norm/attention/MLPを組み合わせた限定benchmarkを作るが、full DiT統合は不要。
- QKV生成から直接適切なlayoutにする案、prepareで変換する案、stridedで読む案を比較する。copy-only、kernel-only、prepare込みの時間を分ける。
- N² score allocationを行わない。Phase 2BのAttention境界の変更が必要なら理由と新契約を提示する。Qwen/VAE固有shapeは別評価する。
- PyTorch/CUTLASSの依存・ライセンス・header閉包を再確認し、telaのzero-Python方針を保つ。先行forkを直接利用できないことを理由に、優れたアルゴリズムを比較対象から外さない。

## 7. 量子化・メモリ管理・Sparseの補足

- W4A16、FP8/NVFP4のsoftware decode、Hadamard/SVDQuantの先行方式を調査し、W8A16と共通化可能な境界を検討する。Voltaにnative INT4/FP8/NVFP4 TCがあるとは仮定しない。今回の必須実装には含めない。
- Prepared Weight、M chunk、重み常駐、Ring、scratch alias、FP32内部状態、QKV layoutによる32GiB VRAMのfitを比較する。weight準備を除外したwarm値と実際に毎forward必要なcostを混同しない。
- Spark/Sparse Attentionの先行Volta実装があれば方式・性能・品質を比較し、routing、exact、summary、reblock、Dense warmupを含む将来の改善余地を更新する。今回はSparkの本格移植をしない。

## 8. 共通試験・性能モデル・意思決定

Phase 2A/2Bの再現規約、GPU idle、CUDA12.9/GCC14、sm70 SASS、数値oracle、sanitizer、workspace、実測manifestを維持する。warmup・反復・median/range、CUDA event/wall、clock/power/ECC、cold/warm、H2D、memory peakを記録する。代表試験の繰返し回数を削減する場合は理由を記録する。速度はoracleに合格した範囲の値を採用する。品質未検証の候補はその旨を併記する。

Phase 2Bの既存入力と結果を保存し、性能モデルを候補別に更新する。

| 基準 | 141 frame | 158 frame |
|---|---:|---:|
| ComfyUI server実測 | 1569.344秒 | 1939.469秒 |
| Phase 2B初期推定 | 784.650秒 | 951.048秒 |
| Phase 2B最適化仮説 | 634.058秒 | 764.860秒 |

W8A16等の実測を反映し、日常141/158・高負荷条件で初期/最適化の見積もり、GEMM、Attention、変換、norm、非DiT、転送、VRAMの内訳を更新する。GEMMのFP32保持によるメモリコスト、prepared Wの作成、追加変換や未知costを二重計上・除外しない。楽観/標準/悲観を維持し、実測と推定を分離する。

各候補について、次の判断表を作成する。

| 軸 | 判断項目 |
|---|---|
| 性能 | 同一sweet条件の実効時間、先行方式との差、全体性能への影響 |
| 精度 | weight-only referenceとW8A8 referenceの両方、数値契約、モデル品質未検証事項 |
| メモリ | 32GiB fit、FP32 hidden/temporary、chunk/residency |
| 実装 | 現mainとの互換、変更量、外部依存、保守性、ライセンス |
| 結論 | 採用推奨 / 予備経路 / 不採用 / 欠測により保留、根拠と次のgate |

同等品質を実証していない時点でtelaの実測speedupを宣言しない。先行方式に性能で負ける場合、差を隠さず、改善可能性・採用見直しを示す。絶対時間・2倍目標も評価し、後続の実モデル品質gateを維持する。推奨する設計変更・手戻りと、Phase 2C/2D/3Aの変更計画を具体化する。採用の最終承認は依頼者が行う。

## 9. 成果物・完了条件

- `docs/volta/prior-art.md`：継続更新する先行技術台帳。調査日・検索範囲・固定SHA・実装根拠・性能・数値・条件・制約・ライセンス・採否を記録する。
- `docs/volta/phase-2b.5-report.md`：結論を先頭に置き、先行方式との比較、実測、推奨方式、必要な手戻り、残る不確かさ、次Phase案を示す。
- `docs/volta/benchmarks/`：比較manifest、数値oracle、測定境界、集計、再現コマンド。生ログやモデル/巨大データは公開リポジトリへcommitしない。
- `scripts/volta/benchmarks/` 等：独立prototype、比較コード、試験、必要な設定。権利が未確認の外部コードを転載しない。
- `scripts/volta/phase-2b.5-input.json` 等：候補別に再計算できる性能モデル入力・必要な計算ツールとテスト。
- `docs/volta/performance-model.md`、`implementation-plan.md`、`test-plan.md`、`README.md`：Prior Art Firstの継続gate、比較結果、推奨変更、残作業を追記する。既存成果と旧計算結果を消さない。
- BF16/Attention設計文書は現行契約と見直し案を区別して追記する。未承認の新方式を実装済み仕様として記述しない。

必須の完了判断は、(1)先行技術のソースレベルの比較、(2)W8A16とFP32内部状態の有望候補の実機評価、(3)Attention候補の比較と採用提案、(4)性能・数値・メモリの比較表、(5)更新性能モデルと設計変更案。未実施・失敗・欠測を明示し、実行できなかった測定を成功扱いしない。全候補をproduction実装することや全動画生成の品質実証は今回求めない。

## 10. 作業環境・Git運用・制約

開始時にfeature/volta-sm70を同期し、開始SHAを記録。mandarin編集、sweetの実GPU、既存CUDA12.9/GCC14環境を基本にする。独立build/prototypeを用い、Phase 2Bのproduction foundation・基準leaf・試験を破壊しない。今回の比較用コードを既定backendへ接続しない。

既存ComfyUI/llama.cpp/モデル/driver/Toolkit/OS/venvを無断変更しない。既存サービス停止・clock固定・大容量モデル取得・RunPod起動/課金・upstream投稿は不可。公開固定fixtureと今回の専用試験出力のみ使用し、私的output、workflow/history、chat、認証情報にはアクセスしない。外部ソースの取得・試験は許可されたライセンスの範囲で隔離し、再配布/CLA条件を確認する。

成果物をreview可能な単位でcommit・pushする。main/upstream変更、force-push、既存作業破壊は禁止。

完了報告の最初に、先行方式の重要な発見、sweet実測比較、採用推奨方式、Phase 2Bからの手戻り箇所、更新推定秒数、目標達成の可能性、Phase 2C開始の推奨判断を示す。source SHA、commit SHA、試験件数・失敗・skip、再現手順も示す。

**Phase 2C以降の本実装は依頼者の承認を待つ。**

以上。
