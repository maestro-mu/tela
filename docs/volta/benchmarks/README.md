# Phase 2B.5比較の再現手順

[報告](../phase-2b.5-report.md)、[先行技術台帳](../prior-art.md)、[比較manifest](phase-2b.5-comparison.json)、[モデル](phase-2b.5-model.json)。以下はsweet既存CUDA12.9/GCC14・venvでの独立比較。productionへ接続しない。下部のPhase2A/2Bの保存手順・結果はそのまま保持する。

実測sourceは`45dbe8ccf7b5dd3ebd89d86e6ec8578c9263b703`（初回prototypeは`e82ac9c`）。後続のroot補助scriptはmanifestの`additional_source_sha256`で実行内容を固定した。externalは`b61a7fbb425650accaa0a1021a055ed4b0e5dd17`、改変なし。raw JSON/log/CSVはsweetの`build-volta-prior/results/`、初期cuBLASLt12.6のprojection結果は`cu126-results/`へ保存した。公開集計のGEMM/storageは12.9.2再実行分である。

## Buildと同一条件の測定

初回の外部cloneは専用directoryを使う。checkpointは既存公開INT8 ConvRotファイルをread-onlyで使う。`compare_gemm.py`が全ファイルのSHA256を検証する。全重みの同時half展開、package更新、renderは不要。

```bash
cd ~/tela
source ~/.config/tela/env.sh
export TELA_PRIOR_ROOT="$HOME/tela-prior-tlsneo"
git clone --branch feature/ac922-sm70 https://github.com/tlsneo/tela-v100.git "$TELA_PRIOR_ROOT"
git -C "$TELA_PRIOR_ROOT" checkout --detach b61a7fbb425650accaa0a1021a055ed4b0e5dd17
cmake -S "$TELA_PRIOR_ROOT/native" -B "$TELA_PRIOR_ROOT/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_TESTS=ON
cmake --build "$TELA_PRIOR_ROOT/build" -j 4
cmake -S native -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_TESTS=ON
cmake --build build-volta -j 4
bash scripts/volta/benchmarks/build.sh
mkdir -p build-volta-prior/results
bash scripts/volta/benchmarks/build_candidates.sh > build-volta-prior/build.log 2>&1
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_comparison.sh
```

`run_comparison.sh`はprocess内だけToolkitのcuBLASLtをpreloadし、4本のGEMM/Attention/norm/storageを直列実行する。既存serviceを変更しない。GEMMは4行列×10M×2入力dtype＋W16 square4件、storageは4×6M×2dtype。全M/tailを実行し、oracleは層別24行以下×16列×全K。Attentionは5L×3layout、全56head、production oracleは3query×全K。先行と候補は同じ値を使う。イベント/同期込みwall、warm/cold、段階別median/range、PyTorch peak、row別誤差をraw JSONに保持する。全tensor FP64 oracleではない。

castと**修正版同士**のhidden norm bridgeは別scriptで測る。元fork11試験は実重み200行列・12800点とweighted norm/RoPE/LoRA/限定NNを確認する。公開checkpointがないQwen試験は選択せず、11試験の範囲をmanifestへ固定する。

```bash
export LD_PRELOAD="/usr/local/cuda/lib64/libcublasLt.so.12${LD_PRELOAD:+:$LD_PRELOAD}"
export H3_REF2VA_CHECKPOINT="$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/measure_output_conversion.py --output build-volta-prior/results/output_conversion.json
flock /tmp/tela-volta-phase2a.lock ctest --test-dir "$TELA_PRIOR_ROOT/build" \
  --output-on-failure -R '^(kernels_|nn_)' -E nn_a16_qwen_checkpoint \
  > build-volta-prior/results/prior-tests.log 2>&1
cp "$TELA_PRIOR_ROOT/build/Testing/Temporary/LastTest.log" build-volta-prior/results/prior-LastTest.log
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/measure_inventory.py --prior-root "$TELA_PRIOR_ROOT" \
  --output build-volta-prior/results/inventory.json
```

上の新規inventory出力では`loaded_probe_facts.cublaslt_version`と実load pathを確認する。公開manifestは初期default load120604を`inventory.loaded_probe_facts`に保持し、最終再確認120902を**`inventory.cu129_recheck.loaded_probe_facts.cublaslt_version`**に保存した。Torch build表示cu126と同義ではない。Attention/normはLtを使わない。

## Oracle、sanitizer、メモリgate

```bash
~/venvs/comfy-v100/bin/python scripts/volta/benchmarks/test_candidates.py -v
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/validate_candidates.py --memory > build-volta-prior/results/validation.log 2>&1
for tool in memcheck racecheck synccheck; do
  flock /tmp/tela-volta-phase2a.lock compute-sanitizer --tool "$tool" --error-exitcode 3 \
    ~/venvs/comfy-v100/bin/python scripts/volta/validate_candidates.py \
    > "build-volta-prior/results/$tool.log" 2>&1
done
python3 scripts/check_spills.py build-volta-prior/libcandidate.so --strict-all \
  --json build-volta-prior/results/spills-candidate.json
python3 scripts/check_spills.py "$TELA_PRIOR_ROOT/build/libh3_kernels.a" --strict-all \
  --json build-volta-prior/results/spills-prior.json
flock /tmp/tela-volta-phase2a.lock python3 scripts/profile_mem.py --repeat 2 \
  --json build-volta-prior/results/profile-mem.json --forbid-nonzero --forbid-oom --forbid-orphans \
  --warm-max-write-mb 1 --max-vram-leak-mb 0 --max-rss-mb 8192 \
  -- ~/venvs/comfy-v100/bin/python scripts/volta/validate_candidates.py --memory
```

validationは実C ABI invalid9件、ConvRot基底65536、独立projection、修正版norm、Attention/LSE/全mask、head別scaled Vを検査する。`--memory`は同processで2回検証し、初回後と2回目後のfree bytes不変を確認する。subnormal A16の既知失敗はmain adversarialで別記し、この小gateにすべての値域合格を代表させない。spillはsm70 SASS全entry、sanitizerは小validation scopeであり、full model gateではない。

mandarinの既存CPU buildとrepo-local hygieneも実行する。GPUの原始result directoryをmandarinの同名directoryへcopyした後、collectorがactual CTestログ、数値除外、測定coverage、実行補助source hash、GPU/memoryゲートを照合して公開manifestを作る。

```bash
ctest --test-dir build --output-on-failure -L cpu > build-volta-prior/results/cpu-tests.log 2>&1
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 -m unittest discover -s scripts/volta -p 'test_*.py'
python3 scripts/volta/collect_phase2b5.py --results build-volta-prior/results
python3 scripts/volta/phase2b5_model.py
```

比較policyの4testsは直接実行する。`benchmarks`全体のunittest discoverは既存Comfy拡張もimportするため使わない。モデル入力で退避率、optimized gain、固定投影案、QKV lifetimeを変更できる。source SHAは実測時を保存し、最新HEADで測定したように書換えない。生ログ/巨大tensor/重み/外部sourceは公開commitに含めない。

# Phase 2A測定データと再現手順

Phase 2Bは[報告](../phase-2b-report.md)、[leaf manifest](phase-2b-leaf.json)、[build/test結果](phase-2b-build.json)、[更新モデル](phase-2b-model.json)を参照。以下は保持したPhase 2Aの手順。Phase 2Bのnative testは `build-volta/test_volta_leaf --production [rows]`、model再計算は `python3 scripts/volta/phase2b_model.py`。Phase 2A入力・結果を上書きしない。

測定はsweetのV100 PCIe 32GBのみ。開始SHAは`c8dc9680558a89e22b56c7f571126ab09a4942d1`。最終結果と欠測は[報告](../phase-2a-report.md)、予測更新は[性能モデル](../performance-model.md)、Sparkは[移植可能性](../spark-feasibility.md)へ集約する。

## 環境と隔離

既存CUDA12.9/GCC14と`~/venvs/comfy-v100`を使用する。新規package、重み、RunPodは不要。`~/ComfyUI`のcheckout・既存venv・既存serviceは変更しない。ComfyUIの既存変更`comfy/text_encoders/qwen35.py`も保存する。専用serverは127.0.0.1:8289、base/user/output/tempは`~/tela/build-volta-probe/comfy`。私的な8188 serviceのhistory/queue/output/workflowは読まない。

`prepare_gpu()`は**今回起動した8289 instanceだけ**に`/free`を送り、そのmodel residencyを解放してからprobeを始める。既存serviceの約658 MiBは維持する。benchmarkは`flock /tmp/tela-volta-phase2a.lock`で直列化する。このlockに従わない外部serviceの競合までは防げないため、`nvidia-smi`/pmonとclock/power/memoryも確認する。GPU競合時は実行せず欠測にする。

生ログ、動画、全telemetry、ビルド済み`.so`はsweetの`build-volta-probe/results`と専用output以下に保持する。公開するのは新規fixture、source、manifest、集計のみ。モデル本体・生成動画・APIの巨大tensor tracebackはcommitしない。

実測集計は[summary.md](summary.md)、主要データは[141 baseline](comfy-daily141-manifest.json)、[158 baseline](comfy-daily158-manifest.json)、[Attention](attention-final.json)、[raw GEMM](gemm.json)、[部分和GEMM](gemm-split1024.json)、[帯域/変換](memory.json)、[Qwen/VAE](component-attention.json)、[FP32 Attention](attention-fp32.json)。sanitizerとメモリの集約は[validation.json](validation.json)、[profile-mem.json](profile-mem.json)。

## ComfyUI

別terminalで専用serverを起動する。

```bash
cd ~/tela
bash scripts/volta/benchmarks/start_comfy.sh \
  > build-volta-probe/results/comfy-server.log 2>&1
```

新規boat fixtureは`comfy_baseline.py::PROMPT`に固定。prompt/graphをCC0-1.0で提供し、input画像・参照・LoRAを用いない。six-section形式、発話なし、seed702026、24fps。upstream canonicalは変更しない。Erosは公開model cardのLCM/simple候補に沿うが、SLA/VSA・二段生成を使わない単段Dense条件で、依頼者の私的workflowの複製ではない。

```bash
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/comfy_baseline.py --width 256 --height 256 --frames 5 --steps 1 \
  --output build-volta-probe/results/comfy-smoke.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/comfy_baseline.py --frames 141 \
  --output build-volta-probe/results/comfy-daily141-r1.json
python3 scripts/volta/benchmarks/collect_comfy.py \
  --request build-volta-probe/results/comfy-daily141-r1.json \
  --output build-volta-probe/results/comfy-daily141-manifest.json
```

158 frameは`--frames 158`、標準H3試験は`--model minimax_h3_ref2va_pruned_int8_convrot.safetensors --sampler euler --scheduler simple`。後者の**コマンドが存在することを実測済みとしない**。実行した条件はmanifestのstatus/graph/actual forward数を確認する。

`--cache-none`で推論node省略を防ぐ。APIは自分で送信したIDの`/history/{id}`だけを取得する。wallには最大2秒のpoll待ちがある。server execution timestampとの差も保存する。node/forward境界で同期する計測用instanceであり、通常serviceの無計装時間とは区別する。TE loadはCLIPLoaderとCLIPTextEncode、DiT loadはUNETLoaderとKSampler前半へ分散する。refinerはforward内に含まれ、個別計測していない。

## Attention / GEMM / memory

```bash
source ~/.config/tela/env.sh
bash scripts/volta/benchmarks/build.sh > build-volta-probe/results/build-final.log 2>&1
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_native.sh \
  --output build-volta-probe/results/gemm.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/attention.py --lengths 1024 4096 8192 16384 31222 34878 31942 35598 75626 76658 30801 34457 \
  --output build-volta-probe/results/attention-final.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/memory.py --output build-volta-probe/results/memory.json
flock /tmp/tela-volta-phase2a.lock ~/venvs/comfy-v100/bin/python \
  scripts/volta/benchmarks/component_attention.py --output build-volta-probe/results/component-attention.json
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_native.sh \
  --k-chunk 1024 --rows 31222 34878 75626 30801 34457 \
  --output build-volta-probe/results/gemm-split1024.json
```

GEMMの新規sourceはstandalone C ABI/libraryだけ。FP16入力、FP32 compute/output、beta0、row-major X/W、transB=T、workspace32MiB、Mchunk2048と実tail。全Mを順に処理し、Cはchunkごとに再利用する。Wは展開済みで保持。INT8→halfの一回castはmemory側で別測定する。`run_native.sh`はそのprocessだけToolkit12.9のcudart/cuBLAS/cuBLASLtを明示preloadする。PyTorch wheelのビルドCUDA12.6表示と実際のlibrary versionを区別する。

kernel単独のAttentionは連続BHLD、forward測定はBLHD由来のstrided Q/K/Vと出力contiguous化。後者にはkernelのlayoutによる性能差も含み、差分を単純なcopy時間と呼ばない。FP16 dtypeとbackendを固定し、profilerの`fmha_cutlass...sm70`を保存する。Q/K/V生成とFP64 oracleは計測外。全head一括、score N²を全保存しない。production oracleは3 query×全K、GEMMは最初/中間/最後chunkの抽出行列で全Kを比較する。full tensor oracleではない。

原則warmup10/測定30。L≥20k・大Mはwarmup3/測定5。percentileは線形補間。CUDA eventsと、各反復のend-event同期までのwallを両方保存する。PyTorch peakはそのallocatorの範囲で、library内部やComfy dynamic VMMを含む全VRAMではない。host RSS/page faultはprocess累積値。initial Attention artifactは旧harnessの上限メモリ・packed oracle未実施値なのでfinalとは分ける。

```bash
python3 scripts/check_spills.py build-volta-probe/libprobe.so --strict-all
cuobjdump --list-elf build-volta-probe/libprobe.so
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/sanitize.sh memcheck
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/sanitize.sh racecheck
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/sanitize.sh synccheck
flock /tmp/tela-volta-phase2a.lock python3 scripts/profile_mem.py --repeat 2 \
  --json build-volta-probe/results/profile-mem.json --forbid-nonzero --forbid-oom --forbid-orphans \
  --warm-max-write-mb 1 --max-vram-leak-mb 0 --max-rss-mb 8192 \
  -- bash scripts/volta/benchmarks/run_native.sh --smoke \
  --output build-volta-probe/results/native-profile-mem.json
```

自作shared-memory kernelのspill検査とprobeのmemcheckは、本体全kernelのspill/racecheck/graph/modern GPU回帰を代替しない。完全なFP16互換演算・BF16 bridge・品質barの合格も別gate。

## 再計算

`update_model.py`はPhase 1.5入力を読み直し、shapeが一致したAttention/GEMM秒数を差し込む。Attentionはpacked forwardのoracle合格を要求する。shape不一致では既存解析式を使い、その系列は推定である。変換・HBM/PCIeの集約、非DiTの残り仮定は[性能モデル](../performance-model.md)に記載する。旧入力の出力は完全一致で維持した。

```bash
python3 -m unittest discover -s scripts/volta -p test_performance_model.py
python3 scripts/volta/benchmarks/update_model.py \
  --attention docs/volta/benchmarks/attention-final.json \
  --gemm docs/volta/benchmarks/gemm-split1024.json --memory docs/volta/benchmarks/memory.json \
  --baseline docs/volta/benchmarks/comfy-daily141-manifest.json docs/volta/benchmarks/comfy-daily158-manifest.json \
  --non-dit-proxy \
  --snapshot docs/volta/benchmarks/update-final.json
python3 scripts/volta/performance_model.py --input scripts/volta/phase-2a-input.json --sensitivity
python3 scripts/volta/benchmarks/spark_model.py --output docs/volta/benchmarks/spark-sensitivity.json
python3 scripts/volta/benchmarks/decision.py --output docs/volta/benchmarks/decision.json
python3 scripts/volta/benchmarks/summarize.py
```

旧1200/3600秒は仮の比較予算で、今回のbaselineには使用しない。Eros/LCMと標準H3/Eulerを別系列にし、quality=unverifiedの間は計算ツールもmatched speedupを出さない。

初期更新の[保存入力](inputs/)も再計算できる。各snapshotの`input_file`とSHA256を確認する。raw GEMM採取後、sanitizer用のsmoke縮小とprofiler無効化を追加した。raw採取時の`gemm.py`を厳密に復元する場合は使い捨てcopyの対象ファイルを明示し、GNU `patch`で[差分](raw-gemm-source.patch)を適用する。復元後SHA256は`65ddf61f58e31b8613def618139fa9599544c3992e7f4fd241b6aff806ee073f`でraw manifestと一致する。通常のproduction計測経路の数学は変更していない。
