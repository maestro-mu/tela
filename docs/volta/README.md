# Volta（Tesla V100）対応 Phase 1 調査

調査日: **2026-12-09 JST**。調査対象は upstream / fork 共通の **`32bdd2494f15a87f9dc4b0f4926055c8b72d3280`**（`fix(cli): use UTF-8 path probing ... (#216)`）。本書群のソース参照はこのコミットに固定する。調査文書のコミットはこのコードコミットの後続であり、両者を区別する。

## 結論

**V100対応は技術的に実現可能と判断するが、アーキテクチャ指定の追加だけでは実現しない。複数の演算を覆うVolta互換バックエンドの追加が必要である。** モデル、Sampler、メディア出力、メモリ管理を全面的に書き直す必要はない。一方、GEMM、メモリ効率のよいAttention、Video VAE encoderの畳み込み、BF16とFP16/FP32間の数値境界を整備し、Qwen・DiT・VAEすべてに接続する作業は小規模修正の範囲を超える。

- 既存の `flash::Dtype::fp16` と `attn::Path::mma_int8_f16` はVolta互換Attentionではない。前者も新しいMMA・`ldmatrix`・`cp.async`、後者はINT8 Tensor Coreに依存する。
- 公開INT8 ConvRot checkpointは**ファイルを変換せず使用できる見込みが高い**。ただし、量子化コードとscaleだけでなくConvRotの数学的意味を保って、実行時に必要な行列だけFP16等へ展開する新しい計算経路が必要。実機での全体推論は未検証。
- 標準50ブロックの主要4行列だけでFP16は **35.89 GiB**。全モデル一括展開はV100の32GiBに収まらない。既存の常駐INT8重み、行列単位ストリーミング、限定した展開バッファを組み合わせる。
- FP16へ一律変換するとBF16の値域を失う。FP32 accumulationだけでは入力変換時のoverflowを防げない。BF16 storageを残し、FP32境界または明示的なscaleを用いる設計・数値試験が必要。
- Phase 2の最初の作業は **隔離したCUDA 12.8系 + GCC 13のツールチェーン確認、`gpu::Facts`に基づく選択、sm70用ビルド対象の分離**。CUDA 13系はVolta向けoffline compilationとライブラリ対応を廃止している。[NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#deprecated-architectures)

## 文書案内

| 文書 | 内容 |
|---|---|
| [architecture.md](architecture.md) | CLIから動画出力まで、T2V/I2V/Ref2VA、構造体、CPU/RAM/NVMe、denoising境界 |
| [code-reading-guide.md](code-reading-guide.md) | 推奨読み順、実際の呼出経路、DiT/量子化GEMMの追跡方法 |
| [sm70-compatibility.md](sm70-compatibility.md) | ビルド、A–E非互換一覧、Attention/Qwen/VAE、既存移植とライセンス |
| [quantization-and-gemm.md](quantization-and-gemm.md) | dtype/packing/scale/ConvRot/LoRA、V100計算方式比較、メモリ計算 |
| [implementation-plan.md](implementation-plan.md) | Phase 2–5の依存関係、変更候補、工数、移行ゲート、未解決事項 |
| [test-plan.md](test-plan.md) | 数値oracle、実機試験、canonical fixture、性能・品質の評価条件 |

最初は本書→code-reading-guide→architecture→quantization-and-gemm→sm70-compatibilityの順を推奨する。計画と試験仕様はPhase 2開始前に併読する。

## 実環境の確認

mandarinから既存SSH設定の `sweet` を使い、構成確認コマンドだけを実行した。**調査・編集はmandarinの `/home/mune/tela`、今後のビルド・GPU実行はsweetの `/home/mune/tela`**。両cloneとも上記SHA、`feature/volta-sm70`、origin=`maestro-mu/tela`、upstream=`sfumato-ai/tela` を確認した。mandarinの既存未追跡 `.vscode/` は調査対象・コミット対象から除外。

調査中にmandarin側へ設定のみの既存コミット `f6486868589ec46414e0b62113bbdc53c0e4cede` が追加された。推論ソースとの差分がないことを確認し、その履歴を保って文書を後続コミットにする。ソース参照の基準SHAは上記 `32bdd249...` のままである。

| 項目 | sweetで観測した値 |
|---|---|
| OS / kernel | Ubuntu 26.04.1 LTS / `7.0.0-44-generic`、x86_64 |
| GPU / VRAM / CC | Tesla V100-PCIE-32GB / 32768 MiB / 7.0 |
| Driver | 580.196.07 |
| PCIe最大構成 | Gen 3 ×16（実効DMA帯域は未測定） |
| CPU | AMD EPYC **7402** 24-Core Processor、48 logical CPUs。依頼書の7402Pとは表示が異なる |
| RAM | `free -h`: total 123 GiB、available 約119 GiB（確認時点） |
| NVMe | KIOXIA-EXCERIA PLUS G3 SSD、931.5 GiB |
| CUDA Toolkit / nvcc | `command -v nvcc`で発見せず。`/usr/local/cuda*`、`/opt/cuda*`、`~/cuda*`および代表的Toolkitパッケージにも該当なし。任意の非標準配置まで不存在を証明したものではない |
| Host compiler | default GCC/G++ 15.2.0、**G++ 13.4.0**と11も既存 |
| CMake / Ninja | 4.2.3 / 1.13.2 |
| glibc | 2.43 |
| メディアツール | ffmpeg / ffprobe がPATH上に存在 |
| ComfyUI用既存venv | `~/venvs/comfy-v100`、PyTorch `2.10.0+cu126`、`torch.version.cuda=12.6`、arch listにsm_70 |
| ComfyUI source SHA | `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` |

PyTorchのCUDA 12.6はそのwheelのビルド/runtime情報であり、開発用nvccの存在証明ではない。`nvidia-smi`のCUDA表示もToolkitのインストール版を表さない。CUDA 12.8の公式OS検証対象にUbuntu 26.04はなく、GCC 15はhost compilerの範囲外。一方、既存GCC 13は範囲内である。Ubuntu 24.04 userland等を隔離して使う方法をPhase 2で評価する。[CUDA 12.8 installation guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-linux/index.html#host-compiler-support-policy)

再確認に使う主なコマンド（ビルド・インストールは行わない）:

```bash
ssh sweet 'hostname; cat /etc/os-release; uname -r'
ssh sweet 'nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv'
ssh sweet 'command -v nvcc; g++ --version; g++-13 --version; cmake --version; ninja --version'
ssh sweet 'git -C ~/tela rev-parse HEAD; git -C ~/tela status --short --branch; git -C ~/tela remote -v'
ssh sweet '~/venvs/comfy-v100/bin/python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_arch_list())"'
```

## 証拠の読み方と調査範囲

**確認済み**は上記SHAのソース、接続先のコマンド出力、またはリンク先の公開記録で確認した事柄。**第三者報告**は外部作者の実験でありsweetの再現結果ではない。**提案／見積り**は未実装の移植方針である。対応表のA–Eも静的解析に基づく分類であり、sm70 compile成功や生成成功を保証しない。

upstream HEADは `git ls-remote upstream HEAD` でも対象SHAと一致した。公開Issue/PR/commit検索は2026-12-09時点。`Volta OR V100 OR sm_70 OR sm70 OR Turing OR sm_75` でIssue #71が見つかり、同条件のPR検索は0件だった。「別表記や未公開の移植が存在しない」という意味ではない。既存forkの基盤実装とTuring移植は[互換性文書](sm70-compatibility.md#既存事例と取り込み条件)に固定SHA付きで整理した。

Phase 1では推論ソース変更、Toolkit/driver/package更新、生成、モデル本体のダウンロード、私的な生成物へのアクセス、RunPod起動、Issue/PR投稿は行っていない。公開Hubのメタデータだけを `hf` で確認した。数値性能・2倍高速化・500–600秒の目標達成は未評価。実施した文書検証と実施できない実機ゲートは[test-plan](test-plan.md#phase-1で実施した検証)に記録する。

本書群はfork内の調査成果物。将来のupstream PRは対象演算・試験ごとの変更を選び、`docs/volta/`を無条件に含めない。
