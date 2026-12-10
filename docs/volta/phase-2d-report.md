# Phase 2D — Volta backend / memory integration 完了報告

2026-12-10 JST。対象 `feature/volta-sm70`、[依頼書](phase-2d-task.md)。Phase2C.3承認と独自raw/row/LSE基準の保留指示に基づく。Phase3A以降は未着手。

1. **接続・build:** `h3_volta_dit` に実H3 block caller、typed W8A16/W16A16、FP32 state、Dense Componentを接続。sm70 build/link/診断は成立。限定Dense CFG1で、通常full model capabilityはfalse。
2. **数値:** Ref2VA実重みblock0/24/49のL17・30801、0→1短列がfinite・status正常・graph bit-exact。長Lの局所5 gateは全合格。Block49のAttention→残差relL2 **1.113870%**を保留として記録。同一checkpoint goldenではない。
3. **容量・安全性:** L30801 block arena **7.010664GiB**。全50実圧縮weight＋限定live set **27.157654GiB**を実確保。24GiB capで不成立2件を実行前拒否、39resident/2slotsは23.910838GiBで成立。owner/lease/graphの失敗復帰・leak検査を通過。
4. **転送:** 実H2Dはpinned約13.08GB/s、bounded staging約12.42GB/s。47residentのDMA/kernel重複はpinned1slot **31.20%**、2slots **95.66%**、128MiB staging/2slots **97.79%**。重複率をそのままlatency短縮率にしない。
5. **予算:** practical141の旧522.429秒から、条件付き費用感度 **500.759 / 508.844 / 526.428秒**へ更新。標準は600秒より91.156秒短く、500秒に8.844秒不足。生成速度の実測ではない。
6. **残gate:** 独自raw/row/LSE未達は承認済み保留。本家必須基準は維持。公式Sage/modern golden、modern GPU実機、Windows、full-model CFG1/2、canonical生成品質はNot run。modern既存hot spill4件はFailのまま、新規増分0。
7. **3A判断:** 限定統合は次段階の基盤として採用を推奨。3A着手は別承認後。shared arena/Slots、正しい同一checkpoint conditioning/latent、fixed projection/final head等の接続・gateが必要。全DiT/全step/生成を今回成功したとはしない。

## Gate 判定

| Gate | 判定 | 根拠・範囲 |
|---|---|---|
| D1 | Pass（限定target） | sm70 build/link、中央policy/feature拒否、[caller到達表](backend-integration.md) |
| D2 | Pass（Dense CFG1 block） | Linear/Norm/MLP/Gate/Attentionを実model weight viewで接続。FP32 state、ConvRot、row_mod、bias/順序を検査 |
| D3 | Pass（実施scope）＋承認済み保留 | 小FP64全要素・長L局所gate・短列。独自Attention誤差は保留、同checkpoint golden/公式fixtureはNot run |
| D4 | Pass（限定live set / 全weight schedule） | 共通carve、actual allocation、margin比較、cap拒否、failure/replan。full sampler Slotsは未接続 |
| D5 | Pass（実weight schedule） | pageable/pinned/staging、1/2slot、GPU copy/kernel CUPTI、host RSS/故障後解放、出力identity |
| D6 | Pass（限定owner/graph/Ring） | bit-exact replay、poison/sticky/reset、binding/version、例外・fragmentation・ring wrap・リーク、sanitizer/mutation |
| D7 | Pass（条件付きモデル・後続gate） | 実caller/転送感度/容量再計算、未知18回/他L転送/品質を明示。3A自動着手なし |

## 実装とcaller境界

詳細は[backend-integration.md](backend-integration.md)。`gpu::pick_block`でbackend/保存型/featureを決定し、FP32 nn callerと`model::dense::Block`をsm70 allowlistへ追加した。normal/strict/diagnostic、既存reference、canonical ConvRotとFP32直接outputを保持する。modern C ABI/checkpoint/default dispatchを変更せず、既存bounds診断は共有TUへ移動した。stubやTorch/ATen runtime依存は無い。

ownerはshape/policy/device/stream/全binding/source/version/generationを固定し、別weight/shape/residencyへはdrain→graph破棄→再構築→warm→capture。各block host同期は加えず、statusは列全体へsticky ORする。traceはeager専用でbyte capacity・device・全read/arena/H/他trace非aliasをenqueue前検査する。capture中のCUDA12.9 `cudaStreamGetDevice`禁止を実caller試験で検出し、eager warmで所有streamを検証する形に修正した。

CFG2/Spark/DWD/reuse/window/LoRA/INT4/NVFP4等はplan前拒否。canonical fixtureのLoRAを外したrenderは作っていない。Qwen LM/vision、VAE、full samplerの未接続TUとtyped adapter境界は到達表に記載。W16 final-head実入力はNot run。

## 入力・oracle・下流誤差

重み: `minimax_h3_ref2va_pruned_int8_convrot.safetensors`、20,970,379,616bytes、SHA256 `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779`。activationは既存公開Eros toy-boat captureを2C.2 manifestの各hashと照合した。Eros checkpoint SHA `267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2`。block0 QKV capture SHA `59fbc48036fc5be2c49540e21addb38a63535492fbfad058e76ab5a708034d73`。

**captureは正規化済みpre-linear inputをresidualとして再解釈**。実Ref2VA AdaLN biasをzero curveで使い、modality境界91/561と合成48-pair BF16 RoPEを与えた。異checkpoint・異境界の試験で、実conditioning/positionのgoldenではない。native小H256/L17,129は独立FP64、実H5376/L17は全stage、L30801は24query（境界含む）×56head×全key、projection全K/全columnを検査した。

| Block / L30801 | QKV relL2 | Attention relL2 | 最大head relL2 | Attention→out relL2 | Attention→残差 relL2 | 局所5 gate |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.00008870 | 0.00051880 | 0.00073222 | 0.00049023 | 0.00044949 | Pass |
| 24 | 0.00015486 | 0.00040836 | 0.00059777 | 0.00043745 | 0.00035584 | Pass |
| 49 | 0.00008623 | 0.01048200 | 0.04374027 | 0.00989110 | 0.01113870 | Pass |

局所gateは従来A16 global≤0.002/row≤0.004/cell absdot bound、Norm/gate bound、MLP composite≤0.004を維持し実assertする。small実重みfinal relL2はblock0=9.262e-5、24=4.548e-4、49=0（text gateが0のためstage比較も必須）。native全block oracle最大7.32e-6。実block0→1のL17 final relL2=9.453e-5、L30801は全output finite/status0、eager/graph bit-exact（long全列FP64 goldenではない）。

独自旧9captureのBlock49 raw/row/LSE未達、最大head3.304%/row12.880%/prepared LSE差0.011804は履歴のまま保留。今回の再解釈inputでは最大head4.3740%、残差1.11387%を観測し、旧同入力の改善/悪化とは比較しない。out局所GEMM/gate/MLP自身のgateは全合格で、Attention差の伝播を分離した。LSEはblockで後続consumer無し。finite/hard status・strict/diagnosticの新たな失敗は無いが、生成への影響と品質は未判定である。

## Caller時間とleaf比較

同一V100、H5376/H56/D128/F14336、chunk4096、normal。各stageは同じ連続forwardのevent vector3反復から中央値を取る。trace copyは性能測定から除いた。component中央値の単純和と連続block eventを混同しない。

| Block / L30801 | Norm1 ms | QKV ms | Attention ms | out+gate ms | MLP+gate ms | eager event中央値 ms | graph event中央値 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.312 | 102.817 | 614.819 | 42.624 | 238.797 | 998.680 | 1003.074 |
| 24 | 5.310 | 103.166 | 615.575 | 42.882 | 239.683 | 1014.737 | 1006.284 |
| 49 | 5.298 | 103.138 | 1027.162 | 40.411 | 239.888 | 1415.968 | 1416.819 |

non-Attention中央値389.633ms（9 vectorの範囲387.954–392.050ms）。旧isolated main4projection362.805msに対しcaller全norm/gate/MLP/snapshot等を含む。差26.828msは同一演算leaf退行の証明ではない。Attention約615msは従来同L fast component約608msと近いが、入力が異なるため厳密A/Bではない。以前の同入力・同addressの2C.3 leaf regression gateを保持し、新規CUDA fast leaf変更は0。

短列0→1 L30801の連続eager event2004.686ms、graph1998.152ms。追加日常L34457/31222/34878とhigh L75626は**固定captureのcyclic repeatを明示した合成入力**でtiming/finite/replayを測った。実weight shapeは同じ、実そのLのactivation oracleとは称さない。clock/power/ECCは各artifactに保存、clock固定無し、HBM counter/利用率/SOLは未測定。

## Memory / streaming / Graph

[実live set・Pareto](memory-performance.md)、[projection schedule](benchmarks/phase-2d-streaming.json)、[代表block schedule](benchmarks/phase-2d-representative.json)。実live setは共通Ctx carveで計測し、QKV/Attention終了後のarenaをout/MLPに再利用、MLPはchunkごとに一行列snapshotを再準備する。full raw QKVのdirect half chunk化は現方式で容量が足りるため追加しない。全key V peak前のscale決定は禁止したまま。

全50実圧縮weightをresident/offloadし、実FC1 fullK dependencyを持つprojection proxyと、source FC1 M1消費後に実block0をresetして反復するrepresentative proxyを別測定。後者も全50異block forwardではない。13合法projection planと2事前拒否、6合法representative planを検証。各block first row16 columns・fullKの結果がresident50とrepeat間でbit-exact。公開JSONには値を出さずdigestを保存した。

initial upload約1.94–2.07s、source prepare（47resident）はpinned約208–209ms、bounded staging約47msをsteadyから分離。成功trialはend.sync()でconsumerと依存copyを完了させ、Ringのcopy stream RAIIは全sourceのH2Dをhost tail解放前にdrainし、staged sourceではfeeder/copy/uploaderも停止・drainする。例外時のconsumer drainはouter StreamSyncGuardがarena解放前に行う。wall−eventはhost enqueue/destructor等の上限を含み、独立したCPU drain時間とは称さない。D2Hは計測後のstatus16bytes＋sample3200bytes/turnであり、steady scheduleにfull tensor D2Hは無い。

CUPTIは既存Torch/Kineto計測だけで、同じnative stream.cppのmainをshared harnessから呼び、CUDA12.9 cudart/cuBLASLt/cuBLASをpreloadした。初期upload/staging warmを最初のnative warm kernelより前として除外。nsysは未導入のためNot run。未preloadの最初の試行はTorch付属CUDA12.6にcudaStreamGetDeviceが無く失敗し、測定値には採用しなかった。サービス/venv/OS/driver/toolkitは変更無し。

## 更新予算

[入力](../../scripts/volta/phase-2d-input.json)、[再計算](../../scripts/volta/phase2d_model.py)、[JSON](benchmarks/phase-2d-model.json)。旧main GEMM、norm、aux/launch、integration reserveを新caller non-Attentionに置換。旧未実装GEMM fallback premium5.589508秒を除き、未測定固定投影3% FP32推定21.122187秒は別項で維持。TE/VAE/load/refiner/outputとComfy由来Attention頻度・未知18回は未測定仮定のまま。旧容量/常駐数は履歴fieldへ隔離した。

| practical141費用感度 | 旧秒 | 更新秒 | 600秒との差 | 500秒との差 | 条件付きComfy1569.344秒/更新 |
|---|---:|---:|---:|---:|---:|
| optimistic | 515.015 | 500.759 | -99.241 | +0.759 | 3.134× |
| standard | 522.429 | 508.844 | -91.156 | +8.844 | 3.084× |
| pessimistic | 539.045 | 526.428 | -73.572 | +26.428 | 2.981× |

同じ実装の費用感度であり3 backendではない。reset block inputのAttentionが全て最速/最遅の場合の別感度は約496–669秒で、tela trajectoryのdispatchは未確定。主な不確実性はAttention head頻度/Block49下流品質、TE/VAE/fixed投影、未接続sampler。数字を合わせる追加精度fallback/Spark係数/1.2・1.3gainは導入していない。

47residentへの切替を同L代表scheduleの実event差から8回へ仮置きすると、pinned2slotsは+2.112秒、bounded staging2slotsは+2.246秒、pageable1slotは+3.736秒。これはclock/帯域競合・host費用も含む別process2反復の感度で、旧「margin差約0.2秒」を保証しない。実submission/wait増分はそれぞれ0.158/0.131/101.808ms per scheduleで、event差全体をDMA stallとしない。resident50ではDMA0を使う。別Lの転送費用は旧仮定と明記し、L30801の重複率を外挿しない。

日常4L/highの更新時間（caller実shape＋その他旧仮定）はpractical158=587.036秒、daily141=553.228秒、daily158=646.328秒、high=2111.222秒。daily158/highは600秒に未達。practical158のComfy1939.469秒との比は条件付き約3.304×。同品質・全engine実測の2倍達成は未判定。

## 回帰・安全性

| 試験 | 結果 |
|---|---|
| modern sm86 full build / CPU | build Pass、54/54 Pass、0 skip |
| Volta CTest / ASan+UBSan+LSan | 6/6 / 6/6 Pass、0 skip |
| Python | 既存63+22、新モデル6、計91 Pass |
| mutation | 既存Component33+A1613、新integration16、計62/62検出 |
| memcheck | integration/component/a16/dense/実streamingの5実行、各0 errors |
| racecheck/synccheck | 8/8 Pass、0 skipped/failed、0 hazards/errors/warnings |
| sm70 strict spills/SASS | 44 kernel-arch entries、0 hot/cold spill、new FP32 kernelも0 |
| memory repeat2 | block/Ring failure・graph shape往復、実staging stream、双方VRAM leak0/orphan0/OOM0 |
| style / perf lint / diff check | strict Pass、dirty0/perf violation0 |
| modern strict spills | 既存hot4件Failを保持、同じsymbol/stack/STL/LDL、新規増分0 |
| modern GPU 86/89/120 / Windows / official golden / full-model graph / canonical render | Not run、対応機または未接続full runnerが必要 |

race/sync測定後の追加変更はhost trace bounds/alias検査とbenchmark setup。CUDA kernel sourceは同一で、最終host build/CTest/ASAN/memcheck/16mutationを再実行した。故障注入は1GiB未満の小shapeや明示budget cap/fragmentで行い、全GPUをdriver OOMへ追い込んでいない。postallocation constructor失敗、queued work後bad_alloc、shape往復、同一Ringのcancel後再利用、free delta0を確認した。real driver OOM/context破損後の無条件retryは未実装・未主張。

modern既存4件は `nvfp4::fill_gaussian_philox_kernel`、`embed::rope_kernel`、`calib::fill_gaussian_f32_kernel`、`int4::gemm_swiglu_quant128_kernel`。このPhaseで合格へ変更しない。

## 再現・Git・未実施事項

開始local SHA `a7833724c83759f7ead2f37b03d4d6a6ed2e4640`、origin同期後/測定base `5a13146a493ccc9c61facc6685f841069c53737c`。測定時はworking-tree source hashとbinary hashを[manifest](benchmarks/phase-2d-manifest.json)へ固定した。成果本体/実装終了SHAは `6003a4fd2ca68d86eaf9c8e1208138da38aa4b41`。manifestへこのSHAを固定する追加記録commitを含む最終HEADはfeature branchのGit履歴と完了返信に記録する。通常commit/pushのみ、並行commitを保持し、main/upstream merge/rebase/force push無し。

```bash
# build手順は backend-integration.md。既存CUDA12.9/GCC14/固定外部rootを使用
bash scripts/volta/benchmarks/run_integration.sh
flock /tmp/tela-volta-phase2a.lock bash scripts/volta/benchmarks/run_integration_safety.sh
# 既存mutation runnerも同じbuildでcompile/relink/run（62件の内訳はmanifest）
python3 scripts/volta/record_integration.py
python3 scripts/volta/collect_integration.py
python3 scripts/volta/phase2d_model.py
python3 -m unittest discover -s scripts/volta -p 'test_*.py'
```

projection scheduleの保存測定v1はstaging初回warmをtrial1内に含む旧harness。source/binary hashを別保存し、final representative/CUPTIは明示warmした最終sourceを使用した。公開物は小summary/digestのみで、raw capture/trace/tensor/binary/外部source/巨大logは専用buildに留める。

Prior Artは[台帳](prior-art.md)の開始/採用/終了前SHAで確認。builder標準とSimplicity/UNSLOP・Maintainability/Test Rigor・Extensibilityのread-only panelを実施し、指摘したstatus/trace/metadata/recovery/モデル二重計上を修正。最終必須修正0。後続の具体手順と未接続TUは[implementation-plan.md](implementation-plan.md)。Phase3Aの全50block/全step runner実行、動画音声生成、最終品質判定は今回一度も実行していない。
