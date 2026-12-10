# Volta（Tesla V100）対応 Phase 1 調査

## Phase 3B.2 現在地（2026-12-11 JST）

[報告](phase-3b.2-report.md) / [native pipeline](native-pipeline.md)。通常CLI/C APIでraw T2VAのTE→DiT→Video/Audio VAE全native生成が成立した（toy boat640×1152/141f、最終CLI450.66秒（初回451.50秒））。同一latent VAEはPSNR74.13dB/SSIM.9999875、Audio relL2約1.13e-6。依頼者の3B.1映像・音声視聴承認をQ6へ反映するが、新native視聴・公式canonicalは別gate。

vision/prefix/Video encode/ref adapters/LoRA/CFG2は未対応で早期拒否。modern実機非劣化・公式golden/dualGPU/Windows等は未完。Native TE/VAE/統合coreを保存し、初回Volta PR準備を次の承認単位へ前倒しする。W4A16・Sparkは各別PR、今回PR投稿は行わない。以下の「未着手」「視聴待ち」等は各過去Phase時点の履歴である。


## Phase 3B.1 — 同一VAE比較素材を生成（2026-12-11 JST）

[報告・視聴場所](phase-3b.1-report.md)、[数値比較](benchmarks/phase-3b.1-comparison.json)、[配送manifest](benchmarks/phase-3b.1-manifest.json)。Phase3Aの既存両latentを同一の既存ComfyUI Video/Audio VAEで全量decodeした。mandarinの `/home/mune/tela/work/volta/phase-3b.1/review/` に元動画2本・音声を分離した比較動画・代表5frame比較・WAVを配置し、hashを確認した。

平均frame PSNR25.4245dB/SSIM0.912076、PCM相関0.979823、clipping0。latent差を品質劣化率と解釈しない。Q1〜Q5 Pass、Q6の最終品質は依頼者の実視聴待ち。外部VAEによる参考予算473.228秒、完全native実測ではない。native TE/VAE移植・精度改善・W4/Spark/上流PRには着手していない。以下の3A時点の未decode記述は履歴。

## Phase 3A — 実50block×全8step

2026-12-11 JST。[報告](phase-3a-report.md)、[trajectory契約](dit-trajectory.md)、[入力](benchmarks/phase-3a-input.json)、[実行](benchmarks/phase-3a-trajectory.json)、[数値](benchmarks/phase-3a-numerics.json)、[manifest](benchmarks/phase-3a-manifest.json)。同一Eros checkpointと実conditioning/initial latent/LCM scheduleで共有arena・refiner・embedding・固定projection・50異なるblock・final head・samplerを接続し、Video/Audio Latentを生成した。

通常DiT409.708秒。normal/trace/graph/47resident streamingの全step出力はbit一致。実fast head22237/22400、通常CUDA観測使用27.453GiB。Comfy最終latent差はVideo15.75%/Audio12.16% relL2で、最終品質・同品質速度は未認定。旧独自barの承認済み保留と本家必須gateを維持する。3BのTE/VAE/decode・動画音声生成には未着手。以下の未対応/未着手記述は各過去段階の履歴であり、現行範囲は本節と3A報告を参照。

## Phase 2D — 限定 DiT caller 統合

[完了報告](phase-2d-report.md)、[接続とfeature matrix](backend-integration.md)、[メモリ/転送](memory-performance.md)、[再計算モデル](benchmarks/phase-2d-model.json)。W8A16/W16A16、FP32状態、Dense Attentionを実H3 block callerへ接続し、実重み代表block・短列、全50圧縮重みschedule、CUDA Graph/status/lifetimeを検証した。通常full engine/model capabilityはfalseで、全50block実forward・全step・TE/VAE・生成品質は未検証。

Phase2C.3の独自raw/row/LSE未達は**承認済み保留**。本家必須数値基準は維持し、公式fixture未実行をPassとしない。**Phase3A以降は未着手**で、移行は報告の残gateを条件として別承認後に行う。以下の「承認待ち／2D未着手」は過去の履歴。

## Phase 2C.3（実 Activation の高速経路）

[報告](phase-2c.3-report.md)、[scaling設計](attention-scaling.md)、[実測モデル](benchmarks/phase-2c.3-model.json)。V scaleが全headを低速化していた問題を分離し、Q/K全rowのGPU head選択を追加した。旧strict診断、Q再利用、FP32直接出力を維持する。実9件の比較、400回の候補統計、精度の原因分解と独立数学比較を保存する。

旧独自raw/row/LSE不合格は合格へ書き換えていない。独自barの保留案は承認待ちで、公式fixture・実モデル品質のgateを残す。**Phase2Dは未着手。** 以下の2C.2以前の記述は履歴である。

## Phase 2C.2（数値gate N3は未達）

[報告](phase-2c.2-report.md)、[数値契約](numeric-contract.md)、[再計算予算](benchmarks/phase-2c.2-model.json)。上流oracleを維持し、Attention/A16のnormal・strict・diagnosticを分離した。実W8A16は72/72合格し、通常丸めによる1行の過剰拒否を解決した。旧head0 Attention9件は正常だが、追加全56headでは後段3件のraw出力/prepared LSE・BF16比較条件が未達で、全9件精度合格とはしない。高精度leaf比較・容量/費用を記録し、production fallbackは追加していない。

**Phase 2Dへの移行は保留を推奨する。** 全面統合/全trajectory/生成品質は未検証。以下のPhase 2B改以前の記述は履歴として保持する。

## Phase 2B改（承認済みの到達点）

[production GEMMと比較報告](phase-2b-rework-report.md)、[Memory–Performance Co-optimization](memory-performance.md)、[再計算入力](../../scripts/volta/phase-2b-rework-input.json)。typed W8A16/W16A16、FP32 RMSNorm/scale/bias/output、caller-owned snapshot/chunk、Attention staged-Q再利用をisolated componentとして実装した。旧reference・2C.1成果物は保持する。容量・数値品質を満たす中で最速の計画を比較し、単純なVRAM最小化をしない。

公開実activationは既存Attention admissionに不合格であり、高精度fallbackは未実装。予算はadmitted条件付き。Phase 2D以降の全面nn/model/VRAM scheduler接続は未着手、full engineはload前拒否を維持する。

## Phase 2C.1（承認済み）

[作業依頼](phase-2c.1-task.md)に基づく[完了報告](phase-2c.1-report.md)。1Cat Q64/K128の長L方式を採用し、短Lの性能保留を解除した。typed raw FP32/BF16 Prepare、D64/72/128/Dv、causal/GQA/rectangular/segments/prefix/weights/lengths/empty/LSE、range復元と明示失敗契約を実装した。[確定API](dense-attention-interface.md)と[実測モデル](performance-model.md)を参照。

L≤128は専用最適化していない。正常動作/精度は検証済みで、先行より遅いことだけを停止理由にしない。今後のPRにもこの制約とL128既測条件を残す。

> The Volta dense-attention backend targets long-sequence video workloads. Sequences of 128 tokens or fewer have not been specifically optimized. Short-sequence correctness is tested; performance may be lower than other implementations.

sm70 full model capabilityはfalseのまま。Audio D256等の未対応、real activationの拒否解決、full graph、sm86/89実GPU/Windowsの残gateを明示し、componentを全モデル対応と称さない。GEMM再設計は上記Phase 2B改で実施した。2D/3A、Spark、upstream投稿は別承認で未着手。以下のPhase2C以前の節は履歴である。

**現在（Phase 2C、2026-12-10 JST）:** [2C報告](phase-2c-report.md)、[最終実測](benchmarks/phase-2c-native32.json)、[予算](benchmarks/phase-2c-model.json)。Phase2B.5とW8A16＋FP32状態は承認済み。peisuke FA2をsweetで測定し、1Cat H3由来のoptional full D128 native FP32/LSE leafを追加した。**全C1契約は未完了**で、raw prepare/rangeとmask/GQA/他dim等のgateを残す。full engine/生成対応は未合格。GEMM再設計、2D/3Aは未着手。以下の過去Phaseの採否・未承認表記は履歴として保持する。

**現在（Phase 2B.5、2026-12-10 JST）:** [Prior Art台帳](prior-art.md)、[比較報告と方式変更案](phase-2b.5-report.md)、[実測manifest](benchmarks/phase-2b.5-comparison.json)、[候補別モデル](benchmarks/phase-2b.5-model.json)。先行forkそのものと独立W8A16・FP32 norm・Dense候補をsweetで比較した。W8A16＋FP32状態を有力候補に変更する提案であり、最終採用は未承認。productionソース、full engine/CLI、Phase 2C以降の本実装は変更していない。[Phase 2B](phase-2b-report.md)と以下の判断は履歴として保持する。以後は各Phase開始・方式決定前にPrior Art gateを再実行する。

調査日・環境構築日: **2026-12-09 JST**。ソース調査対象は upstream / fork 共通の **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**（`fix(cli): use UTF-8 path probing ... (#216)`）。本書群のソース参照はこのコミットに固定する。その後の環境構築・ビルド検証は **`e3be1f60a0b2f0a281239a9def8def998f2d838f`** で実施した。ソース調査と導入後の実測を区別する。

**Phase 2A（2026-12-10 JST）の実測と継続判断:** [最終報告](phase-2a-report.md)、[測定manifest・再現手順](benchmarks/README.md)、[更新性能モデル](performance-model.md)、[Spark移植可能性](spark-feasibility.md)。開始SHAは`c8dc9680558a89e22b56c7f571126ab09a4942d1`。以下のPhase 1/1.5時点の結論と未測定記述は履歴として保持する。Phase 2B以降のproduction実装には着手しない。

## 結論

**V100対応は技術的に実現可能と判断するが、アーキテクチャ指定の追加だけでは実現しない。複数の演算を覆うVolta互換バックエンドの追加が必要である。** モデル、Sampler、メディア出力、メモリ管理を全面的に書き直す必要はない。一方、GEMM、メモリ効率のよいAttention、Video VAE encoderの畳み込み、BF16とFP16/FP32間の数値境界を整備し、Qwen・DiT・VAEすべてに接続する作業は小規模修正の範囲を超える。

- 既存の `flash::Dtype::fp16` と `attn::Path::mma_int8_f16` はVolta互換Attentionではない。前者も新しいMMA・`ldmatrix`・`cp.async`、後者はINT8 Tensor Coreに依存する。
- 公開INT8 ConvRot checkpointは**ファイルを変換せず使用できる見込みが高い**。ただし、量子化コードとscaleだけでなくConvRotの数学的意味を保って、実行時に必要な行列だけFP16等へ展開する新しい計算経路が必要。実機での全体推論は未検証。
- 標準50ブロックの主要4行列だけでFP16は **35.89 GiB**。全モデル一括展開はV100の32GiBに収まらない。既存の常駐INT8重み、行列単位ストリーミング、限定した展開バッファを組み合わせる。
- FP16へ一律変換するとBF16の値域を失う。FP32 accumulationだけでは入力変換時のoverflowを防げない。BF16 storageを残し、FP32境界または明示的なscaleを用いる設計・数値試験が必要。
- Phase 2は **導入済みCUDA 12.9 + GCC 14でのFP16 TC/VMM等の実機probe、`gpu::Facts`に基づく選択、sm70用ビルド対象の分離** から進める。小さなCUDA kernelとcuBLASLt初期化はsweetで確認済み。CUDA 13系はVolta向けoffline compilationとライブラリ対応を廃止している。[NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#deprecated-architectures)
- Phase 1.5の[初期性能モデル](performance-model.md)を追加した。日常条件の初期互換案は約442/799/1888秒（楽観/標準/悲観）、Dense高負荷条件の主要演算だけの理論下限は約794秒。同条件ComfyUI baselineは欠測で、実測の高速化率はない。まずPhase 2Aのbaseline・Attention/GEMM等の測定を推奨し、全面実装の継続判断は測定後に行う。

## 文書案内

| 文書 | 内容 |
|---|---|
| [architecture.md](architecture.md) | CLIから動画出力まで、T2V/I2V/Ref2VA、構造体、CPU/RAM/NVMe、denoising境界 |
| [code-reading-guide.md](code-reading-guide.md) | 推奨読み順、実際の呼出経路、DiT/量子化GEMMの追跡方法 |
| [sm70-compatibility.md](sm70-compatibility.md) | ビルド、A–E非互換一覧、Attention/Qwen/VAE、既存移植とライセンス |
| [quantization-and-gemm.md](quantization-and-gemm.md) | dtype/packing/scale/ConvRot/LoRA、V100計算方式比較、メモリ計算 |
| [implementation-plan.md](implementation-plan.md) | Phase 2–5の依存関係、変更候補、工数、移行ゲート、未解決事項 |
| [test-plan.md](test-plan.md) | 数値oracle、実機試験、canonical fixture、性能・品質の評価条件 |
| [phase-1.5-task.md](phase-1.5-task.md) / [performance-model.md](performance-model.md) | 承認済み性能分析依頼、再計算可能な3シナリオ見積もり、感度・VRAM・Phase 2A測定仕様 |

最初は本書→code-reading-guide→architecture→quantization-and-gemm→sm70-compatibilityの順を推奨する。計画と試験仕様はPhase 2開始前に併読する。

初期性能モデルは `python3 scripts/volta/performance_model.py --format markdown`、感度は `--sensitivity` で再計算できる。入力は `scripts/volta/example-input.json`。分析用shapeをcanonical render fixtureとして使わず、後続の実測ごとに出典区分と予測誤差を更新する。

## 実環境の確認

Phase 1の調査ではmandarinから既存SSH設定の `sweet` を使い、構成確認コマンドだけを実行した。両cloneとも調査対象SHA、`feature/volta-sm70`、origin=`maestro-mu/tela`、upstream=`sfumato-ai/tela` を確認した。mandarinの当時の未追跡 `.vscode/` は調査対象・コミット対象から除外。その後、ユーザーの依頼で両台に開発環境を導入し、両台の `/home/mune/tela/build` でsm86向けCLIとCPU testsをビルドした。**調査・編集はmandarin、今後のVolta向けGPU実行はsweetの `/home/mune/tela`** で行う。

調査中にmandarin側へ設定のみの既存コミット `f6486868589ec46414e0b62113bbdc53c0e4cede` が追加された。推論ソースとの差分がないことを確認し、その履歴を保って調査文書を後続コミットにした。ソース参照の基準SHAは上記 `32bdd249...` のままである。下表はPhase 1の観測値に導入後のツールチェーンを反映しており、RAM空き容量は当初の観測値である。

| 項目 | sweetで観測した値 |
|---|---|
| OS / kernel | Ubuntu 26.04.1 LTS / `7.0.0-44-generic`、x86_64 |
| GPU / VRAM / CC | Tesla V100-PCIE-32GB / 32768 MiB / 7.0 |
| Driver | 580.196.07 |
| PCIe最大構成 | Gen 3 ×16（実効DMA帯域は未測定） |
| CPU | AMD EPYC **7402** 24-Core Processor、48 logical CPUs。依頼書の7402Pとは表示が異なる |
| RAM | `free -h`: total 123 GiB、available 約119 GiB（確認時点） |
| NVMe | KIOXIA-EXCERIA PLUS G3 SSD、931.5 GiB |
| CUDA Toolkit / nvcc | **CUDA 12.9 / nvcc 12.9.86**、`/usr/local/cuda-12.9`。開発用パッケージ導入済み |
| Host compiler | **GCC/G++ 14.3.0**をビルドに明示選択。OS既定のGCC/G++ 15.2.0は維持 |
| CMake / Ninja | 4.2.3 / 1.13.2 |
| ccache / cuBLAS | 4.12.3 / 12.9.2.10（cuBLASLt開発用ライブラリを含む） |
| glibc | 2.43 |
| メディアツール | ffmpeg / ffprobe がPATH上に存在 |
| ComfyUI用既存venv | `~/venvs/comfy-v100`、PyTorch `2.10.0+cu126`、`torch.version.cuda=12.6`、arch listにsm_70 |
| ComfyUI source SHA | `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` |

PyTorchのCUDA 12.6はそのwheelのビルド/runtime情報であり、開発用nvccの版とは別である。`nvidia-smi`のCUDA表示もToolkitのインストール版を表さない。CUDA 12.9の公式OS検証対象にUbuntu 26.04はなく、GCC 15はhost compilerの範囲外、GCC 14は範囲内である。今回の導入ではnative userlandに以下の互換修正を適用してビルド・実行を確認した。[CUDA 12.9 installation guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

### 開発用ツールチェーン

mandarin/sweetとも `~/.config/tela/env.sh` で `CC=gcc-14`、`CXX=g++-14`、`CUDAHOSTCXX=g++-14`、`NVCC_CCBIN=g++-14` とCUDA 12.9のパスを選択する（compiler変数の実値は `/usr/bin/` 以下の絶対パス）。新しいBash/SSHセッションでは `.bashrc` から自動読込みし、既存シェルでは `source ~/.config/tela/env.sh` を実行する。CUDA開発用パッケージはNVIDIAのUbuntu 24.04 repositoryから12.9系を選択するAPT pin付きで導入した。driver/kernelと既存ComfyUI venvは変更していない。

glibc 2.43との例外指定の衝突に対応するため、`/usr/local/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h` 内の `sinpi` / `sinpif` / `cospi` / `cospif` / `rsqrt` / `rsqrtf` の6宣言に `noexcept (true)` を付けた。元ヘッダー、差分、導入・検証ログは両台の `~/.local/state/tela-toolchain/` に保存した。CUDAパッケージの再インストール後は必要に応じ `python3 ~/.config/tela/cuda-glibc-compat.py` で再適用する。[NVIDIA forumの互換修正例](https://forums.developer.nvidia.com/t/error-exception-specification-is-incompatible-for-cospi-sinpi-cospif-sinpif-with-glibc-2-41/323591)

両台でsm86向けtela CLIとCPU testsをビルドし、CPU **53/53、0 skips** を確認した。sweetでは `COMFYUI_MODELS=off` をテスト実行時だけ指定した。各実GPU（mandarin: sm61、sweet: sm70）では、別のC++20 CUDA kernelとcuBLASLt初期化probeが成功した。**この結果はtela本体のsm70ビルドやV100での推論成功を意味しない。** FP16 TC GEMM、VMM、SMEM等の残りのgateは[test-plan](test-plan.md)を参照。

構築済み環境でのビルド・CPU test再実行例（sm86向け。Volta用の `build-volta` と分ける）:

```bash
cd ~/tela
source ~/.config/tela/env.sh
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX"
cmake --build build --parallel 2
COMFYUI_MODELS=off ctest --test-dir build -L cpu --output-on-failure
```

再確認に使う主なコマンド（ビルド・インストールは行わない）:

```bash
ssh sweet 'hostname; cat /etc/os-release; uname -r'
ssh sweet 'nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv'
ssh sweet 'command -v nvcc; nvcc --version; g++-14 --version; cmake --version; ninja --version'
ssh sweet 'git -C ~/tela rev-parse HEAD; git -C ~/tela status --short --branch; git -C ~/tela remote -v'
ssh sweet '~/venvs/comfy-v100/bin/python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_arch_list())"'
```

## 証拠の読み方と調査範囲

**確認済み**は上記SHAのソース、接続先のコマンド出力、またはリンク先の公開記録で確認した事柄。**第三者報告**は外部作者の実験でありsweetの再現結果ではない。**提案／見積り**は未実装の移植方針である。対応表のA–Eも静的解析に基づく分類であり、sm70 compile成功や生成成功を保証しない。

upstream HEADは `git ls-remote upstream HEAD` でも対象SHAと一致した。公開Issue/PR/commit検索は2026-12-09時点。`Volta OR V100 OR sm_70 OR sm70 OR Turing OR sm_75` でIssue #71が見つかり、同条件のPR検索は0件だった。「別表記や未公開の移植が存在しない」という意味ではない。既存forkの基盤実装とTuring移植は[互換性文書](sm70-compatibility.md#既存事例と取り込み条件)に固定SHA付きで整理した。

Phase 1の調査時点では推論ソース変更、Toolkit/driver/package更新、生成、モデル本体のダウンロード、私的な生成物へのアクセス、RunPod起動、Issue/PR投稿は行っていない。公開Hubのメタデータだけを `hf` で確認した。同日後続の環境構築・CPU/CUDA probe検証は上記の通り別途実施した。数値性能・2倍高速化・500–600秒の目標達成は未評価。調査時点と導入後の検証範囲は[test-plan](test-plan.md)に記録する。

本書群はfork内の調査成果物。将来のupstream PRは対象演算・試験ごとの変更を選び、`docs/volta/`を無条件に含めない。
