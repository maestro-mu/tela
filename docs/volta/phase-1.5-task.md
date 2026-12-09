# Phase 1.5 作業依頼書 — 初期性能見積もりと開発継続判断

承認日: 2026-12-09 JST  
対象: maestro-mu/tela / feature/volta-sm70  
前提: [Phase 1 調査報告](README.md)、[実装計画](implementation-plan.md)、[量子化・GEMM](quantization-and-gemm.md)、[テスト計画](test-plan.md)

## 1. 目的

Phase 1の調査は承認済み。Phase 2A（Volta基礎実行環境・実機probe）に先立ち、Phase 1.5として初期性能モデルを構築する。

本プロジェクトの目的は単なるsm70対応ではなく、Tesla V100 PCIe 32GB上でMiniMax H3を既存ComfyUIより高速に実行することにある。実装に多くの工数を投入する前に、どの程度の高速化が期待できるか、開発継続に価値があるかを、粗くても根拠のある見積もりで判断したい。精度の高い予測を最初から要求しない。見積もりは後続フェーズの実測で段階的に更新する。

目標は、同等の生成条件・品質でComfyUI比2倍以上、約0.7MP・6秒の動画を500～600秒程度で生成すること。2.8倍という他GPUでの報告をV100にそのまま適用しない。

## 2. 作業範囲と進め方

- 作業開始時に対象ブランチを同期し、対象ソースのcommit SHA、環境、既存測定記録を確認する。未コミット変更を壊さない。
- Phase 1で判明したモデル寸法、演算経路、量子化、メモリ管理の情報を再利用する。必要な箇所のみ追加解析する。
- 初回は机上計算と既存の実測値を優先する。tela本体のsm70ビルドや実装を待たずに数値を出す。
- 足りない値は根拠と範囲を明示した仮定で補う。実測値、仕様上の理論値、推定値、第三者報告を区別し、分からない値を実測として記載しない。
- 既存のログが不足する場合、承認済みの小規模なComfyUIテストや独立したマイクロベンチマークを提案する。Phase 1.5の完了をその実測待ちにしない。本格的なprobeはPhase 2Aで行う。

## 3. 比較基準とワークロード

以下の3種類を分ける。

1. 最小動作・数値検証用: 小shapeの固定tensor / 固定latent。速度目標の判定には用いない。
2. 日常利用の性能目標: 約0.7MP、9:16、6秒、Eros-Max v1.0等の既存8-step生成経路を第一候補とし、telaで同等条件のモデル・LoRA・sampler・scheduleが利用可能か確認する。
3. 参考となる高負荷条件: 約1MP、9:16、10秒、8-step。日常条件からの単純な時間比例ではなく、Attentionのsequence長依存などを反映する。

画素数、縦横、fps、実フレーム数、latent shape、patch、video/audio/text/refのtoken数、CFG、samplerのforward回数、モデル/LoRA、量子化方式を明示する。モデルの互換性が確認できない場合は比較可能なH3 INT8 ConvRot条件を別に設け、異なるモデル・品質で得た速度比を同等条件と称さない。

既存ComfyUIの実測ログから、load、Text Encoder、参照入力encode、DiT、VAE、出力の時間を収集し、cold/warm、cache、offload、VRAMを区別する。ログがなければ欠測として記録し、必要な測定コマンド・fixture案を提示する。新規fixtureを作成する際は既存canonicalを改変せず、非プライベートな固定入力を使用する。正確な解像度・フレーム数はモデルの制約に合わせて確定し、その根拠を書く。

## 4. 性能モデル

生成時間を、load/configure、Text Encoder・入力encode、refiner、デノイジング、Video/Audio VAE、出力処理に分解する。デノイジング時間は実際のforward回数・step別shapeに基づき合算し、CFG・追加評価・sampler固有の処理を反映する。

DiT forwardを少なくとも以下に分解する。

- GEMM（QKV、out projection、fc1、fc2、その他projection）
- Attention（QK、softmax、PV、mask/segment等）
- activation量子化・ConvRot・INT8→FP16 cast・scale/bias・BF16出力
- BF16固定投影のFP16/FP32 bridge、norm、RoPE、SwiGLU、residual、LoRA
- VRAM内のメモリ移動、PCIeストリーミング、必要ならNVMe I/O
- kernel launch、同期、sampler更新等

演算と転送のoverlapを考慮し、重複計上しない。cold/warmと常駐/streamedを別に評価する。

### 4.1 GEMM

Phase 1で確認した標準50ブロックの主要行列形状を用いる（Wは[N,K]、Xは[M,K]）。

| 行列 | N | K |
|---|---:|---:|
| QKV | 21504 | 5376 |
| out | 5376 | 7168 |
| fc1 | 28672 | 5376 |
| fc2 | 5376 | 14336 |

主要4行列の重みは約19.27B要素、INT8で約17.94 GiB。これは他の重み・activation・workspaceを除く下限である。対象checkpointの実寸法・pruned構成との差は別に反映する。

各行列のFLOPs = 2×M×N×K（FMAを2演算と数える）を基本とし、実際のtoken数・modalityごとの行数やchunkingを反映する。全50ブロック・実forward回数に展開する。理論ピークと実効性能の仮定を分ける。

少なくとも以下の経路を比較する。

- INT8 ConvRot codeをFP16にcastし、FP16 Tensor Core + FP32 accumulation + FP32 scale/biasで演算する初期互換案
- 行列ごとのFP16展開とcuBLASLt利用（scratch・FP32出力traffic・変換コストを含む）
- タイル単位cast/融合による最適化後の見込み
- DP4Aまたは既存FP32/FP16経路（比較基準・必要時のfallback）

元の量子化数学を維持する案とweight-only復元案を混同しない。数値精度・値域の問題はPhase 1の指摘を維持する。

### 4.2 Attention

Dense exactのQK/PV演算量と実際のquery/key/head形状、causal/GQA/segmentsを反映する。長sequenceのN²依存を明示し、score行列を全保存しないメモリ効率のよい実装を前提に、workspaceと帯域を見積もる。既存Volta対応Attentionの公表値を用いる場合はGPU形態、shape、dtype、バージョンを明記し、sweetでの実測と区別する。Sparkの効果を初期互換経路に無条件に算入しない。

### 4.3 メモリとRoofline

V100 PCIe版のFP16 Tensor Core理論ピーク、FP32性能、HBM2帯域、PCIe Gen3 x16の仕様値を一次資料で確認する。SXM2版との混同を避ける。

各主要演算について、演算量/実効FLOPS、HBM traffic/実効帯域、PCIe traffic/実効帯域を評価する。完全overlapと非overlapの境界を示し、実装に即した推定値を置く。INT8 castの読み書き、FP16一時領域、FP32 output/epilogue、ring/lease寿命を含める。理論ピークから求めた時間は下限であって実行時間の予測ではない。

32GiB VRAMに対し、常駐重み・activation・Attention/GEMM scratch・ring・その他予約領域の概算表を作り、常駐できる範囲と不足時の転送量を見積もる。128GB host RAMとNVMeの利用も考慮するが、pin可能量や実効帯域は未知値として扱う。

## 5. 初回見積もりと判断

各ワークロードについて楽観・標準・悲観の3シナリオを作る。各シナリオの仮定値と出典、計算結果を表にする。

必須出力: load、encode、refiner、GEMM、Attention、変換・その他、転送の非overlap時間、DiT全体、VAE、出力、合計秒数、ComfyUI比、peak VRAM概算。既存ComfyUIの比較条件が未確定の場合は条件付き速度比として示す。

理論下限、初期互換実装の見込み、最適化後の見込みは別に示す。高速化率は全生成時間の比であり、DiTのみの高速化率とは区別する。Amdahlの法則で非DiT部分の影響も確認する。

| 同等品質・条件での推定全体高速化率 | 暫定判断 |
|---|---|
| 3倍以上 | 非常に有望 |
| 2倍以上3倍未満 | 開発継続を推奨 |
| 1.5倍以上2倍未満 | ボトルネック・追加最適化余地を評価 |
| 1.2倍以上1.5倍未満 | 実装方針を再検討 |
| 1.2倍未満 | 開発継続の妥当性を再評価 |

これは判断材料であり、自動的な中止・続行命令ではない。500～600秒目標も別軸で判定する。見積もりの不確かさが大きい場合は無理に結論を断定せず、どの未知値を測れば判断が変わるかを示す。最終的な継続判断は依頼者が行う。

感度分析として、GEMM効率、Attention効率、cast帯域、常駐率、PCIe帯域、forward回数、非DiT時間などを変え、性能への寄与を比較する。最も効果の大きい測定・実装項目を優先順位付きで提示する。必要ならPhase 2B/2Cの順序変更を提案する。

## 6. 継続的な詳細化とPhase 2Aの測定仕様

| フェーズ | 更新内容 |
|---|---|
| Phase 1.5 | 理論値・既存ログ・仮定による初回性能モデル |
| Phase 2A | FP16 TC実効GEMM、INT8→FP16、FP32→BF16、HBM2、PCIe、既存Volta Attentionの実効性能、ComfyUI baseline |
| Phase 2B | INT8互換GEMMのproduction shape実測 |
| Phase 2C | Attentionのshape別実測 |
| Phase 2D | fusion、変換、scratch、データ移動の統合コスト |
| Phase 3A | 固定conditioning/latentによるDiT単体実測 |
| Phase 3B | Text Encoder/VAEを含むend-to-end実測 |
| Phase 4 | profileに基づく最適化と改善幅 |

Phase 2A向けの具体的なmicrobenchmark計画を作る。GEMMは正方行列だけでなく上記production N/Kと実Mの代表値を用いる。warmup、反復、中央値・ばらつき、CUDA eventとwall time、同期境界、GPU clock/power/ECC、workspace、転送量を記録する。精度・shape・backendを明記し、演算結果を検証する。cast/epilogue単独と一連のGEMM経路を分けて測る。PCIeはpinned/pageable、H2D/D2Hと必要なら同時転送、HBMはread/write/copyを区別する。実測のたびに性能モデルを更新し、見積もりとの差を記録する。

## 7. 成果物と完了条件

- `docs/volta/performance-model.md`: 初回見積もり、式、3シナリオ、根拠・出典、感度分析、VRAM見積もり、継続判断、Phase 2A測定仕様、更新履歴。
- `scripts/volta/performance_model.py` と必要な設定/サンプル入力: 標準ライブラリを優先し、入力パラメータを変更して各stage時間・合計・速度比を再計算できるようにする。単位（GB/GiB、FLOPS、秒）を明記し、不正入力を拒否する。入力例・実行方法・簡単な計算検証を文書化する。実測値と推定値の種別を入力データでも保持できるようにする。
- `docs/volta/README.md`、`implementation-plan.md`、`test-plan.md`: Phase 1.5、後続フェーズごとの性能見積もり更新、判断ゲート、必要なfixtureと測定計画を追記する。Phase 1で確認した事実や既存の検証基準は消さない。既存のP2-01〜等との対応を明示し、Phase 2A〜2D / 3A〜3Bへ細分化する。

初回見積もりは粗くても数値を提示すること。測定不能項目があっても、仮定と不確かさを明記して計算可能なモデルを提出する。文書と計算結果が一致し、第三者が同じ入力で再現できることを完了条件とする。

## 8. 制約

- 今回は性能分析・計画・独立計算スクリプトのみ。tela推論ソース、カーネル、ビルド設定の変更は行わない。Phase 2A以降の実装は別途承認。
- 既存ComfyUI/llama.cpp環境、driver、CUDA Toolkit、モデルを無断変更しない。大容量モデルの新規取得、RunPod起動、費用発生、upstreamへのIssue/PR投稿は行わない。
- 私的な生成物、チャット、認証情報にはアクセスしない。公開リポジトリに個人データ、秘密情報、私的prompt等を含めない。
- 成果物はfeature/volta-sm70にコミット・pushする。mainとupstreamは変更しない。既存変更の上書きやforce-pushを行わない。

## 9. 完了報告

対象SHA、成果物・コミットSHA、比較基準の有無、楽観/標準/悲観の推定秒数と速度比、目標達成可能性、最重要ボトルネック、感度分析の結論、次に測定すべき項目、開発継続の推奨判断とその根拠、未解決事項を簡潔に報告する。実測していない項目を実測済みとしない。

以上。
