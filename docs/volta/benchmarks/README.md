# Phase 2C比較・full D128 leafの再現手順

## Phase 2D

[報告](../phase-2d-report.md)、[manifest](phase-2d-manifest.json)、[model](phase-2d-model.json)。`phase-2d-{blocks,sequence,shapes,streaming,representative,cupti-pinned1,cupti-pinned2,cupti-staged2,memory,stream-memory}.json` は限定caller/実weight scheduleのsummary。生tensor/sample値/Chrome trace/binary/巨大logはbuild配下に留め、公開物にはhashを保存する。`scripts/volta/benchmarks/run_integration.sh` と `run_integration_safety.sh`、`collect_integration.py`、`phase2d_model.py` が再現入口。生成/Phase3Aは未実施。以下は旧成果物の索引。

## Phase 2C.1 — typed componentと同一binding追試

[報告](../phase-2c.1-report.md)、[確定contract](../dense-attention-interface.md)、[raw/paired性能](phase-2c.1-performance.json)、[高負荷共有binding追試](phase-2c.1-paired-leaf.json)、[build/gate manifest](phase-2c.1-build.json)。以下はsweetの既存CUDA12.9/GCC14、固定1Cat/CUTLASS checkout、既存venvで実行する。新規package/モデル、service/clock変更は不要。

```bash
source "$HOME/.config/tela/env.sh"
cmake -S native -B build-volta-component -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DH3_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DH3_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" -DH3_TESTS=ON
cmake --build build-volta-component -j 4
mkdir -p build-volta-component/results
bash scripts/volta/benchmarks/build_component.sh
```

比較旧binaryはPhase2Cで固定した`build-volta-phase2c/libdense.so`。今回のhashは報告の通り前回manifestと一致する。再buildする場合は`bd44054f393b1ad185d7b06becf7442ba355ee68`の別detached worktreeで、同じ2 root/flagsの`h3_volta/h3_core`と、そのtreeの`dense_adapter.cpp`からshared libraryを作る。新/旧sourceを同じbuildへ混ぜない。binary hashはbuild path/toolchainでも変わるので、再測定manifestへ実際のhashを保存する。

```bash
LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 \
  flock /tmp/tela-volta-phase2a.lock "$HOME/venvs/comfy-v100/bin/python" \
  scripts/volta/benchmarks/phase2c1.py --shapes \
  --output build-volta-component/results/performance.json
LD_PRELOAD=/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12 \
  flock /tmp/tela-volta-phase2a.lock "$HOME/venvs/comfy-v100/bin/python" \
  scripts/volta/benchmarks/paired_leaf.py --rounds 4 \
  --output build-volta-component/results/paired-leaf.json
```

旧/新preparedは同じhalf値・H56/D128・full noncausal・QKV-strided→BLHD・FP32 output/LSE。初回は独立scratch/output allocation、追試はscratch/output/LSEも同じaddressで4 round順序反転する。bit-exactは別snapshotへcloneして確認し、共有output同士を比較する恒等テストにはしない。raw componentは既存seed702026のhalf-representable FP32入力、Norm/RoPE/range/half/finishを含む。full L≤1024 FP64、longは層別query×全K×全headと全出力finite。実activation/動画生成ではない。

GPU gateは同じlockの中で順番に実行する。下記のstdout/stderrを同名results logへ保存した。

```bash
ctest --test-dir build-volta-component --output-on-failure
python3 scripts/volta/mutation_dense.py --build build-volta-component
python3 scripts/volta/mutation_component.py --build build-volta-component
compute-sanitizer --tool memcheck --error-exitcode 86 ./build-volta-component/test_volta_component
bash scripts/racecheck.sh build-volta-component
python3 scripts/check_spills.py build-volta-component --strict-hot \
  --json build-volta-component/results/spills.json
python3 scripts/profile_mem.py --repeat 2 \
  --json build-volta-component/results/memory.json --forbid-nonzero --forbid-oom --forbid-orphans \
  --warm-max-write-mb 1 --max-vram-leak-mb 0 --max-rss-mb 2048 \
  -- ./build-volta-component/test_volta_component
```

ASan/UBSanは専用buildでC++ host/testをinstrumentする。CUDA deviceは上のcompute-sanitizer scopeである。LeakSanitizerを無効化せずCUDA shadow mappingを許可する。

```bash
cmake -S native -B build-volta-component-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DH3_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DH3_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" -DH3_TESTS=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-volta-component-asan -j 4
ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  flock /tmp/tela-volta-phase2a.lock ctest --test-dir build-volta-component-asan --output-on-failure
python3 -m unittest discover -s scripts/volta -p 'test_*.py'
PYTHONPATH=scripts/volta/benchmarks "$HOME/venvs/comfy-v100/bin/python" \
  -m unittest test_candidates test_phase2c_scan
```

`comfy_metrics`はComfyUI serverのpluginであり、benchmark policy unittestのdiscover対象にはしない。既存serviceへimport/installしない。modern86/89/120の専用Release buildではCPUラベルの54 targetをbuildし、`ctest -L cpu`を実行した。

最後に`LastTest.log`、CPU/Python/policy/ASan logsをresultsへ保存し、native header closureとmanifestを生成する。collectorはlate sanitizer failure、missing mutation、source/binary mismatch、未完了のshape、共有binding追試の未解決退行を拒否する。

```bash
cp build-volta-component/Testing/Temporary/LastTest.log build-volta-component/results/LastTest.log
python3 scripts/volta/inventory_phase2c1.py \
  --cat-root "$HOME/tela-phase2c-1cat" --cutlass-root "$HOME/tela-phase2c-cutlass"
python3 scripts/volta/collect_phase2c1.py --results build-volta-component/results \
  --output docs/volta/benchmarks/phase-2c.1-build.json \
  --implementation-commit 7c664aea4e3df380c29a8690080d745747cae446
python3 scripts/volta/phase2c1_model.py
```

`component_adapter.cpp`のC ABIは信頼できる固定fixture専用のbenchmark harnessであり、production公開APIではない。raw hashes/実行HEADは測定時の値を保持し、後から実装commitへ書き換えない。`--implementation-commit`は測定sourceの絶対/相対pathをrepository内へ正規化し、指定commitのblob SHA256と照合して別fieldへ記録する。公開forkへ外部header、重み、binary、巨大SASS logを転載しない。短Lの非最適化制約とfull model/Windows/dual-GPU/real-activationのNot runは報告通りである。


[2C報告](../phase-2c-report.md)、[最終比較](phase-2c-native32.json)、[gate manifest](phase-2c-build.json)、[モデル](phase-2c-model.json)。以下はsweetの既存環境と専用GPU lockを使う。全C1 semantic/prepareやfull engine対応ではない。外部sourceをこのrepositoryへコピーしない。

```bash
cd ~/tela
source ~/.config/tela/env.sh
git clone --filter=blob:none --depth 1 --branch v100-sm70-support \
  https://github.com/peisuke/flash-attention.git ~/tela-phase2c-fa2
git -C ~/tela-phase2c-fa2 checkout --detach b12f7a818695b6d94b66a327387533822e76670d
git -C ~/tela-phase2c-fa2 submodule update --init --depth 1 csrc/cutlass
git clone --filter=blob:none --depth 1 --branch v1.6.0 --sparse \
  https://github.com/1CatAI/1Cat-vLLM.git ~/tela-phase2c-1cat
git -C ~/tela-phase2c-1cat sparse-checkout set flash-attention-v100/kernel/h3
git clone --filter=blob:none --depth 1 --branch v4.4.2 --sparse \
  https://github.com/NVIDIA/cutlass.git ~/tela-phase2c-cutlass
git -C ~/tela-phase2c-cutlass sparse-checkout set include examples/41_fused_multi_head_attention
export TELA_FA2_ROOT="$HOME/tela-phase2c-fa2"
export TELA_CAT_ROOT="$HOME/tela-phase2c-1cat"
export TELA_CAT_CUTLASS="$HOME/tela-phase2c-cutlass"
mkdir -p build-volta-phase2c/results
bash scripts/volta/benchmarks/build_fa2.sh > build-volta-phase2c/results/fa2-build.log 2>&1
bash scripts/volta/benchmarks/build_cat.sh > build-volta-phase2c/results/cat-build.log 2>&1
python3 scripts/volta/benchmarks/build_roofline.py > build-volta-phase2c/results/roofline-build.log 2>&1
cmake -S native -B build-volta-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_WARNINGS_AS_ERRORS=ON \
  -DH3_VOLTA_FMHA_ROOT="$TELA_CAT_ROOT" -DH3_VOLTA_CUTLASS_ROOT="$TELA_CAT_CUTLASS"
cmake --build build-volta-dense --parallel 4
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared \
  -Inative/src -I/usr/local/cuda/include scripts/volta/benchmarks/dense_adapter.cpp \
  -o build-volta-phase2c/libdense.so -Wl,--start-group \
  build-volta-dense/libh3_volta.a build-volta-dense/libh3_core.a -Wl,--end-group \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublasLt -lcudart -ldl -pthread
python3 scripts/volta/mutation_dense.py --compile-only
PYTHONPATH=scripts/volta/benchmarks ~/venvs/comfy-v100/bin/python \
  -m unittest test_candidates test_phase2c_scan -v \
  > build-volta-phase2c/results/numeric-policy-tests.log 2>&1
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_phase2c_native.sh
export H3_REF2VA_CHECKPOINT="$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
flock /tmp/tela-volta-phase2a.lock ctest --test-dir "$HOME/tela-prior-tlsneo/build" \
  --output-on-failure -R '^(kernels_|nn_)' -E nn_a16_qwen_checkpoint \
  > build-volta-phase2c/results/prior-tests.log 2>&1
cp "$HOME/tela-prior-tlsneo/build/Testing/Temporary/LastTest.log" build-volta-phase2c/results/prior-LastTest.log
```

2Cは既存`~/tela-prior-tlsneo`固定`b61a7fb`と`build-volta-prior/libprior.so`も使う。そのclone/buildは下記2B.5手順で再現できる。大容量package/modelを取得せず、既存venvを更新しない。`build_roofline.py`はrepoの実ceiling関数を抽出し、独自のGEMMを実装しない。native binaryにはbuildの`notices/`を付属する。

実行source snapshot、source/binary SHA256は`native32.json`へ入る。L75626でbackendの出力を同時保持した初期harnessはfinite scan時にOOMした。修正版はchunked scanとlayout毎のbuffer解放を行い、その失敗runを採用データに混ぜず全比較を再実行する。GPU値全体をCPUへdownloadして判定しない。

header closureの取得とinventoryは次のとおり。raw `.d`/SASS/巨大logを公開しない。

```bash
nvcc -std=c++20 -arch=sm_70 -Wno-deprecated-gpu-targets \
  --expt-relaxed-constexpr --expt-extended-lambda -Inative/src \
  -I"$TELA_CAT_ROOT/flash-attention-v100/kernel/h3" -I"$TELA_CAT_CUTLASS/include" \
  -I"$TELA_CAT_CUTLASS/examples/41_fused_multi_head_attention" \
  -M native/src/kernels/attn/compat.cu > build-volta-phase2c/results/dense-headers.d
python3 scripts/volta/inventory_phase2c.py --cat-root "$TELA_CAT_ROOT" --cutlass-root "$TELA_CAT_CUTLASS"
python3 scripts/check_spills.py build-volta-phase2c/libfa2.so --strict-all \
  --json build-volta-phase2c/results/spills-fa2.json
```

FA2のstrict-allは8 hot spillで非0終了が期待値。native strict-hotは0を要求する。native suite/3 mutation/memcheck/racecheck.sh/2回profile_memをwrapperで実行し、その後ceiling＋全候補のLSE付き比較を行う。2roundの順序を反転し、median/min/maxと各round前後telemetryを保存する。短Lのcold graphは64MiB超のbinding pool、warm graphは同じbindingを反復する。結果の`nodes`はlogical binding slot数で、packを含む実CUDA node数ではない。

mandarinで旧CPU/モデル回帰を実行し、sweetの専用resultsを同名directoryへcopyした後に集計する。collectorは現在の実行sourceとのhash一致を要求する。

```bash
ctest --test-dir build --output-on-failure -L cpu > build-volta-phase2c/results/cpu-tests.log 2>&1
python3 -m unittest discover -s scripts/volta -p 'test_*.py' > build-volta-phase2c/results/python-tests.log 2>&1
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 scripts/volta/collect_phase2c.py --results build-volta-phase2c/results
python3 scripts/volta/phase2c_model.py
```

旧2A/2B/2B.5入力と結果は以下の履歴として保持する。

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

## Phase 2B改 production再現

[完了報告](../phase-2b-rework-report.md)と[memory/performance契約](../memory-performance.md)に採用条件を記録した。sweetの既存CUDA12.9/GCC14、venv、公開モデル、固定外部checkoutを利用する。以下はrepo rootから実行する。package/toolkit/modelの追加取得は含まない。FT/1Cat/CUTLASSの固定SHA・licenseは[台帳](../prior-art.md)にある。

```bash
source "$HOME/.config/tela/env.sh"
cmake -S native -B build-volta-rework -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DH3_VOLTA_FOUNDATION=ON -DH3_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DH3_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DH3_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass"
cmake --build build-volta-rework -j8
mkdir -p build-volta-rework/results
TELA_FT_ROOT="$HOME/tela-fastertransformer-rework" \
  bash scripts/volta/benchmarks/build_rework.sh
bash scripts/volta/benchmarks/build_component.sh build-volta-rework
python3 scripts/volta/mutation_a16.py --build build-volta-rework --compile-only
cmake -S native -B build-volta-component-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DH3_VOLTA_FOUNDATION=ON -DH3_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DH3_VOLTA_FMHA_ROOT="$HOME/tela-phase2c-1cat" \
  -DH3_VOLTA_CUTLASS_ROOT="$HOME/tela-phase2c-cutlass" \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build-volta-component-asan -j8
```

`rework_bitexact.py`の`liba16-before.so`は今回のpower-scale/frexp最適化前production componentである。自作sourceだけの[復元差分](a16-reference.patch)を使い捨てcheckoutに`patch -p1`で適用し、同じCMake設定で別buildする。変更対象は`a16.h/cu`の2fileだけ。そこで`a16_adapter.cpp`を`build_rework.sh`と同じlink commandでcompileし、その`liba16.so`を元buildの`liba16-before.so`へコピーする。現行runtimeを逆patchしない。小shape 12caseのbit一致証明であり、旧prototypeの比較とは別である。

実activationのraw sampleはcommitに含めない。再採取時はGPU lock下で`VOLTA_ACTIVATION_DIR="$PWD/build-volta-rework/activation"`、`VOLTA_METRICS_LOG="$PWD/build-volta-rework/results/capture-metrics.jsonl"`を専用`start_comfy.sh` processにだけ渡す。port8289が未使用であることを確認し、起動したPIDだけを終了trapで回収する。`comfy_baseline.py --width 640 --height 1152 --frames 141 --steps 8 --sampler lcm --scheduler simple --output build-volta-rework/results/capture-request.json`で、既存CC0 toy boat・seed702026の新規requestを送る。prompt/conditioningを発明しない。server readiness後に送信し、そのrequest IDだけをpollする。既存serviceやhistoryを使わない。取得境界はblock0/24/49×step0/3/7、post Norm/RoPEのhead0・最初17query×全keyである。

Phase 2B.5の`build-volta-prior/{libprior,libcandidate,libbaseline}.so`と`build-volta-probe/libprobe.so`も既存固定sourceから準備済みであることを確認する（比較用`candidates.py`の`Libraries`が使用する。既存`build_candidates.sh` / `build.sh`に手順がある）。基準oracleのAPIとproduction APIは分離している。モデルは既存`$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`で、再downloadしない。

```bash
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_rework.sh
python3 scripts/check_spills.py build-volta-rework --strict-hot
python3 scripts/check_spills.py build-volta-rework/libft.so --strict-hot
cuobjdump --dump-sass build-volta-rework/libft.so > build-volta-rework/results/ft-sass.log
python3 scripts/volta/collect_rework.py
python3 scripts/volta/phase2b_rework_model.py
python3 -m unittest discover -s scripts/volta -p 'test_*.py'
"$HOME/venvs/comfy-v100/bin/python" -m unittest discover \
  -s scripts/volta/benchmarks -p 'test_*.py'
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
```

GPU比較は同一CUDA stream・dtype・M/N/K・chunk・sourceで、2 roundの順序を反転する。Attentionは`--same-build`で両buffer policyを同じbinaryから選ぶ。ASanにはrepo既存の`protect_shadow_gap=0`をprocess-local指定し、LSanを有効にする。FT SASSはHMMA512行、LDSM/LDGSTS0行を確認した。全測定source/binaryと失敗を含むraw logは[manifest](phase-2b-rework-manifest.json)のhashで識別する。生tensor・model・外部source・binaryは公開物へ含めない。

## Phase 2C.2 — 数値policy・実Activation

[報告](../phase-2c.2-report.md)、[数値契約](../numeric-contract.md)、[総合manifest](phase-2c.2-manifest.json)。beforeは旧strict0/9拒否を再現、attentionは最終native binaryの旧9件＋全56head9件、comparisonは測定前に式を固定したBF16-QKV比較と既存FP32 SDPAの限定評価である。**N3の後段3件不合格は保存し、admission0/finiteを精度合格へ読み替えない。**

a16は実W8A16 72ケースとW16実固定重み/input proxy12ケースを区別する。gemm-performanceは既存と同じ入力RNGを再現した20形状×3policy、performanceは同じAttention合成値・全invocationを交互測定する。modelは新20点chunk4096の条件付き予算と、不合格も含む実semantic leafの費用のみの感度を分離する。旧4chunk測定・旧strict oracle・旧reportは改変しない。

capture tensor、model、外部source/binary、巨大raw logは専用build領域だけに保持する。公開JSONは全headの誤差・worst rows/failing IDs・有限性・数値/性能/容量・hashのbounded evidence。再現commandと全残gateは報告を参照。
