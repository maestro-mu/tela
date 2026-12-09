# Phase 2B 完了報告 — sm70 foundation と BF16 演算境界

2026-12-10 JST。対象 `maestro-mu/tela / feature/volta-sm70`、依頼書 [phase-2b-task.md](phase-2b-task.md)。Phase 1/1.5/2Aの承認済み入力・結果を保持した。

1. **sm70 foundation build/linkはPass。full engine/CLIは未合格。** 明示source集合の `h3_volta`、`tela-volta`、CPU/GPU testsをCUDA12.9/GCC14で構築し、sm70 SASSとspills0を確認した。既存Attentionのmodern ISAを空kernelで置き換えていない。
2. **BF16はstorageを保持し、明示FP32演算を成立させた。** 全65536 encodingの展開・identity GEMMは有限値を正確に保持。通常/production抽出oracleは差0。極端な相殺ではmax abs125952が残り、全値域の厳密GEMMやモデル品質を保証しない。FP16自動選択は追加していない。
3. **Phase 2Cの設計準備は完了。** [Attention境界](dense-attention-interface.md)にlayout、dtype、QK/PV scale、mask、prefix、workspace、依存headerと最初のoracleを固定した。kernel移植は開始していない。
4. **暫定INT8は独立production leafまで。** K≤1024のFP16/FP32部分積とINT64合算、scale/bias/BF16 epilogueを検証した。整数内積の追加研究・K探索・融合最適化、generic multiply/direct callerへの接続は保留。
5. **更新推定はEros141で785/634秒、158で951/765秒（初期/最適化仮説、標準scenario）。** ComfyUI実測との条件付きコスト比は約2.000/2.475、2.039/2.536。品質一致の実測speedupではない。500–600秒には追加削減が必要。
6. **次は別途承認後のPhase 2Cを推奨。** BF16の実モデル分布とINT8の最終方式は別議論とし、今回Phase 2C/2D/3には着手していない。

## Git・環境

開始時のmandarinはclean、`b4eb186`。originの最新依頼書を取り込み、**開始SHA `5422ee62f47704f5a5909b3d0160e9fd9527d640`**へfast-forwardした。確認したupstream HEADは `080be7e550db5153d0600aa87cbd686491402f99`。upstream/mainへのmerge/rebase/pushはしていない。最終SHAはこの報告書を含む `git rev-parse feature/volta-sm70` で再取得でき、完了チャットにも完全SHAを記載する。

実装commitは **`8882fe91935c2fa548e11975a3f87b82f20a266f`**。計測時に未commitだったsource群のSHA256をこのcommitの内容と照合し、全件一致を確認した。続くcommitに測定manifest、性能モデル、再現手順と本報告を分けた。

sweetもcleanな `b4eb186` から同じ開始SHAへ同期し、明示した変更ファイルだけを転送した。開始時のSSH認証は依頼者が復旧し、その後全GPU試験をsweetの既存環境で実行した。V100-PCIE-32GB、driver580.196.07、CUDA12.9.86、GCC14.3.0、ECC Enabled、power limit250W。専用 `build-volta` と `/tmp/tela-volta-phase2a.lock` を使用し、既存ComfyUI、venv、モデル、driver/Toolkit/OSには変更していない。GPU idle residencyは658MiB。専用GPU timelineでは実行中SM1380MHz、memory877MHzを観測した（clock/power固定はしていない）。

[leaf manifest](benchmarks/phase-2b-leaf.json)にcompiler、開始SHA、計測source SHA256、library SHA256とログhashを保存した。生ログ・実行物はsweetの `build-volta/results`、mandarinのcopyは `build-volta/results-sweet`。個人データ・重み・動画・巨大buildログはcommit対象外。

## Gate

| Gate | 判定 | 証拠・制約 |
|---|---|---|
| B1 foundation | Pass | sm70 compile/link、`tela-volta`、6 kernelのSASS/spills0 |
| B1 full engine/CLI | Blocked | 既存 `attn/dense.cu` のldmatrix、mma.m16n8k32、cp.asyncがsm70でcompile不可。今回構成はfull targetを作らず、foundation-onlyと明示 |
| B2 policy | Pass | hardwareとcompiled images、storageとleaf/model可否を分離。model load前の中央拒否。sm86/89/120既定値、real/PTX/a/f、非搭載backendをCPU検証 |
| B3 BF16 | Pass（範囲付き） | 全encoding変換・identity、RNE、通常/production oracle、scratch/alias。FP32相殺限界と未検証model品質を残す |
| B4 Attention境界 | Pass（設計） | ABI/layout/dtype/softmax/workspace・依存調査。実装なし |
| B5 暫定INT8 | Pass（leaf） | K≤1024、INT64 code-dot差0、scale/bias/RNE。generic dispatch、ConvRot生成処理の新規実装、LoRA/fusion/direct call接続は未実施 |
| B6 tests/model | Pass（今回の範囲） | CPU54、foundation2、Python23、ASan/UBSan contract、3 GPU sanitizers、3 arch spills0、2回memory profile、mutation、モデル更新 |

full model/graph CFG1/2、sm86/89実GPUのcanonical A/B・PSNR/SSIM、Windows、TE/VAE integrationはNot run。Phase 2→3の全gateの通過や生成対応を意味しない。

## 設計と変更範囲

`native/CMakeLists.txt` はarch70専用構成で明示source allowlistへ分岐する。core、cuBLASLt cache、compat leaf、profile/capability、diagnosticだけを構築し、modern-only Attention、family kernels、Blackwell object、tela_w4a4を含めない。mixed sm70/modern構成は理由付きconfigureエラー。通常86/89/120の既定archは変更していない。

`gpu/capability.{h,cpp}` は `Facts` とbuilt native/PTX imagesを照合し、通常cubinのminor互換、PTX forward、aのexact、fのfamily境界を区別する。a/fの互換性は[NVIDIAの仕様](https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features)に従い、generic PTXのように将来majorへ拡張しない。`gpu::pick` は実buildを既定とし、synthetic CPU testは明示Buildを渡す。FP8/NVFP4/INT4/Spark/DWDを含むVoltaのmodel inferenceは一括して拒否するため、Spark onのdefault presetから不正kernelへ到達しない。GPU quantizeの入口もload前に同じ検査を通す。doctorは未搭載のfoundationを提供しているとは表示しない。C ABIは変更0。

`kernels/linear/compat.*` は既存 `DenseGemm`/algorithm cache、`Bump`/`Arena`、`overlaps`を再利用する。`compat/layout.h` がmeasureとexecuteの唯一のscratch配置。呼出内GPU alloc・sync・host downloadは0。1行列のWだけ展開し、M chunkでX/product/sumを再利用する。詳細は[BF16契約](bf16-bridge.md)。初回plan/cache作成はwarmupに含め、graph対応は未検証。

full buildの最初の正確な失敗TUは `native/src/kernels/attn/dense.cu`、objectは `CMakeFiles/h3_kernels.dir/src/kernels/attn/dense.cu.o`。ptxasはldmatrix（sm75+）、m16n8k32/cp.async（sm80+）を拒否した。link前の失敗なので未解決symbol一覧を捏造しない。次の最小変更はPhase 2Cの独立Dense leafとadapterで、family/full-engine全体のmodern TUを安全に隔離する最終link作業はその後にも必要。

外部実装のcopy/vendoringは0。既存CODING_STYLE、PERF_ENGINEERING、CONTRIBUTING、CLA/CI規約を確認した。PyTorch/CUTLASS候補は固定revisionとlicenseを文書化しただけで、upstream投稿・CLA署名・新規大容量downloadはしていない。

## 数値・メモリ・性能

全BF16 encodingの変換とidentity GEMMはfinite65280、NaN254、Inf2を分類し、有限値のmax abs/rel L2/p99は0。196608件のFP32→BF16丸め境界も通過した。通常の小GEMMはmax abs0。極端値fixtureはmax abs125952、rel L2約3.34e-26、p99 abs125184。相殺で有意な小項を保持する契約ではなく、FP32誤差上限に収まる基準経路としてのみ合格とした。

INT8はK=1/127/1024/1025/6144/25600、random/worst(-128)、chunk/tailで整数参照との差0。productionはM=2049/30801/34457、N/Kの主要4組。全出力finite確認、先頭/中間/末尾3行×3列の全K oracleでBF16出力差0・INT64 code-dot差0。これを全production出力の整数/FP64 oracleとは称さない。実モデルactivationや品質評価は未実施。

M=30801のevent中央値（秒、変換/epilogue込み）:

| N × K | BF16→FP32 leaf | 暫定INT8 leaf | BF16 scratch MiB | INT8 scratch MiB |
|---|---:|---:|---:|---:|
| 21504 × 5376 | 0.5251 | 0.2038 | 683 | 777.5 |
| 5376 × 7168 | 0.1805 | 0.0669 | 277 | 259.5 |
| 28672 × 5376 | 0.6955 | 0.2724 | 886 | 1019 |
| 5376 × 14336 | 0.3590 | 0.1317 | 480 | 361 |

M=34457もmanifestに保存。warmup3/測定5、通常smallは10/30。wallはwarmupを完了eventでdrainしてから測り、eventと概ね一致した。cast/dot+sum/epilogueは別の1回のwarm trace。stage比率をtotal中央値で正規化したモデル内訳は推定で、各stage独立中央値ではない。

memory profile（M2049、production N/K、2回）はpeak RSS約1147MB、GPU PID peak2056MiB、warm write0.01MB、VRAM leak0、orphan0。model plannerの検証ではなくleaf/harnessの限定profile。実モデル中間tensor、full Mのresident model併存、fusion scratch lifetimesはPhase 2D/3で別途検証する。

## 実測に基づくモデル更新

Phase 2A入力のSHA256は `4081255626a383d1b1648304f7dcd987e778cf56ba5b4c1bcf5a0c063d30f0dd` のまま。Phase 1.5/2A/rawの旧 `calculate()` 出力は開始SHA版と完全一致を確認した。新規入力は [phase-2b-input.json](../../scripts/volta/phase-2b-input.json)、集計は [phase-2b-model.json](benchmarks/phase-2b-model.json)。

| Eros系列 | Phase 2A 初期 / 最適化 s | Phase 2B 初期 / 最適化仮説 s | Comfy実測 s | 条件付き比 初期 / 最適化 |
|---|---:|---:|---:|---:|
| 141 frame | 751.927 / 587.716 | 784.650 / 634.058 | 1569.344 | 2.0001 / 2.4751 |
| 158 frame | 914.174 / 712.800 | 951.048 / 764.860 | 1939.469 | 2.0393 / 2.5357 |

同じM/N/Kだけを新leaf実測へ置換した。INT64合算と実際の変換/epilogueを含め、固定BF16 projectionの従来3%仮定を実測FP32 leafで再評価した（**3%自体は未測定**）。FP32 projectionをINT8最適化係数で割らない。scratchは旧FP32 sumからINT64 sumへの差224MiBを追加し、二重計上を避けた。Qwen/VAE proxy、Attention、未知のintegration費は新しく測定していない。daily/highなど未一致shapeはPhase 2A校正のまま。

600/500秒に必要なAttention peak効率（他stage固定、帯域を無視した必要条件）:

| 系列/案 | 600秒 | 500秒 |
|---|---:|---:|
| 141 初期 | 43.71% | 79.45% |
| 141 最適化仮説 | 34.82% | 54.28% |
| 158 初期 | 66.84% | 148.44%（不可能） |
| 158 最適化仮説 | 49.60% | 83.79% |

141初期の「2倍」余裕は約0.02秒しかなく、未知costを含めた達成保証はない。634/765秒は未実装のfusion/GEMM/Attention改善係数を含み、初期案から実証済みの高速化ではない。Phase 2Aの一括71–78 TFLOP/s、K分割43–44 TFLOP/sは履歴として保持するが、新しいINT64 leafの速度へ読み替えない。

## 再現・検証

```bash
source ~/.config/tela/env.sh
cmake -S native -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_WARNINGS_AS_ERRORS=ON
cmake --build build-volta --parallel 4 --verbose
./build-volta/tela-volta
flock /tmp/tela-volta-phase2a.lock ctest --test-dir build-volta --output-on-failure
flock /tmp/tela-volta-phase2a.lock ./build-volta/test_volta_leaf --production 30801
flock /tmp/tela-volta-phase2a.lock ./build-volta/test_volta_leaf --production 34457
python3 scripts/check_spills.py build-volta --strict-hot
flock /tmp/tela-volta-phase2a.lock compute-sanitizer --tool memcheck --error-exitcode 86 ./build-volta/test_volta_leaf
# racecheck / synccheck は --tool を同名へ変更
flock /tmp/tela-volta-phase2a.lock python3 scripts/volta/mutation.py --kind widen
# --kind round / sum も実行。pristine成功と各mutation固有の失敗理由を照合
python3 scripts/volta/collect_phase2b.py --results build-volta/results-sweet
python3 scripts/volta/phase2b_model.py
python3 -m unittest discover -s scripts/volta -p 'test_*.py'
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
```

collectorはsweetの専用resultsをcopyしたdirectoryを指定する。standaloneのstdoutを結果ファイルへ保存した名前は `final-2049.jsonl` / `final-30801.jsonl` / `final-34457.jsonl`。sanitizer等の命名とmemory profile commandは[build/test manifest](benchmarks/phase-2b-build.json)および保持済みPhase 2A手順と同じ。sm86構成は既存 `build` でCLIと全CPU対象を再buildし54/54、skip0。foundationはCPU1+GPU1の2/2、skip0。Python23/23。新contractのASan/UBSan+LSanは1/1。sm89/120は新leafのcompile/spill検査のみで、full buildや実GPU回帰ではない。

## 残作業

- Phase 2C: 文書化したDense leaf/adapter、依存header閉包、FP32 softmaxとrange-aware QK/PVのoracle。
- Phase 2D以降: generic multiply、gate/SwiGLU、Qwen direct calls、Ctx/graph/fusion、TE/VAE、full engine/CLI link、full model/canonical品質。
- 別議論: INT8整数厳密性と品質/速度の必要条件、実activation、誤差伝播、追加K探索・独自融合。今回のK≤1024は暫定であり最終方式ではない。
- 未検証: full-model graph CFG1/2、sm86/89実機無劣化、Windows。これらのgateは保持する。
