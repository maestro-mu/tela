# Phase 2B改 — production GEMMとMemory–Performance Co-optimization

2026-12-10 JST。[承認依頼書](phase-2b-rework-task.md)。開始SHA `47775916b991b04933fec4f7c63f145c3bbcf504`。実装commit `77de96d7c6aba61bc92ba97b1f29a20bfcfa0c58`。終了時の配信commitは完了返信に記録する。成果物のsource/binary/log hashは[manifest](benchmarks/phase-2b-rework-manifest.json)、容量・lifetimeの根拠は[memory-performance.md](memory-performance.md)。

## 結論

1. **production W8A16 componentを実装した。** INT8 ConvRot保存、FP32/BF16入力、half TC、FP32出力、明示BF16境界、既存DenseGemm/cacheを使う。先行比較の確定表は下記。
2. **FasterTransformer fused decodeはFP32 leafを実機比較し、PR #235はK32 scale/restoreの限定probeで評価した。** sm75命令をVoltaへ流用せず、外部sourceを転載しない。採否と精度境界は下記。
3. **容量最小化ではなく最速の合法planを比較する。** GEMM中間product除去とAttention staged Q再利用を実装し、chunk・margin・resident数を再計算した。削減GiBと追加/削減秒を併記する。
4. **OOM安全性はcomponent範囲で検証し、full allocatorの保証とは分けた。** caller-owned arena、source/version/generation/device/stream、非同期lease、graphの所有期間を契約化した。全面schedulerは未実装。
5. **実activationで既存Attention admissionが拒否することを早期に検出した。** 新しい公開toy boat実行からblock0/24/49×step0/3/7を採取した。閾値を変更せず、実APIの拒否bitとpoisonを記録する。ComfyUI側の生成成功はtela側admission成功ではない。
6. **性能モデルは旧1.2倍仮定を退役し、production測定・容量案を反映した。** 予算はadmitted条件付きであり、実動画の速度・同等品質の証明ではない。
7. **Phase 2D全面統合へは進めない。** 実activationのprecision契約と有効な高精度経路が未解決である。今回のGEMM/lifetime実装は保持し、その課題を先に閉じることを推奨する。

## production契約

実装は `native/src/kernels/linear/compat/a16.{h,cu}`。FP32 hidden/residualを受け取れるcomponentであり、全nn/model ABIの変更ではない。旧 `compat::bf16` pedantic FP32参照とK≤1024/INT64参照を保持する。canonical `rotate_group16` と既存block reduction、Bump、cuBLASLt algorithm cacheを再利用し、別cache/allocatorを新設しない。

weight-only式は `y=(xR)qᵀdiag(sw)+bias`。Rは既存canonical H256符号・1/16正規化。K%256を検査し、コード-128もhalfへ厳密変換する。activationのINT8量子化・INT64合算は主経路に入らない。W16A16はBF16保存重みとactivationの両方を行別power-of-twoでhalf化し、FP32でexponentを復元する。

peak/exponentをFP32で求め、負のexponentも許すため、旧prototypeのtiny/subnormal消失を無条件に踏襲しない。非有限入力、不正scale（zero/negative/NaN/Inf）、half変換の相対誤差上限、output overflowを分類し、拒否row/columnはNaN、global statusは非zeroにする。clamp・zero化・無言fallbackはない。zero activationは合法、weight scaleは正値必須。whole-row scaleは全BF16値域や相殺後のrelative output誤差を保証しない。

FP32 scale/biasはsnapshot内にコピーしimmutableにする。snapshotは1行列分で、sourceはprepare完了後にoffloadできる。BF16出力時のみchunk FP32 productをcarveする。normはpeak-scaled FP32 RMSNormを実装し、epsilonを保持する。componentのtyped epilogueはscale/bias/明示output丸めまで。Residual/Gate/SwiGLU/LoRAの全面接続は行わず、追加quant/LoRA metadataは入口で拒否する。元基底LoRA・row_mod・branch順序を旧forkのAPIで置換しない。

device statusは非同期結果であり、callerは成功を確認してから結果を採用する。fallback未実装のため、拒否時に必ず生成が完了するとはしない。graph replayはhost版version検査を再実行しない。所有期間と再capture条件は[memory契約](memory-performance.md)を参照。

## 同条件GEMM比較

公開Ref2VA `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779` をread-onlyで検査した。block0 QKV/out/FC1/FC2、同M/N/K、同activation、同FP32出力、同streamで比較する。timing fixtureはseed702026、既存8 row gainのBF16-grid合成値。自然合成値・実activationとは区別する。coldはsnapshot/packed W再準備込み、disk/H2D/初回heuristic/allocatorは別。warm/coldを交互の2 roundで測り、中央値とrangeを保存する。

| M | chunk | production cold ms | production warm ms | 旧prototype cold ms | tlsneo cold ms | FT warm ms | FT cold ms |
|---|---|---|---|---|---|---|---|
| 1 | 1024 | 3.701 | 1.537 | 3.658 | 3.732 | 1.559 | 36.930 |
| 128 | 1024 | 5.560 | 3.439 | 5.532 | 5.616 | 2.979 | 38.217 |
| 1024 | 1024 | 13.657 | 11.578 | 未測定 | 未測定 | 18.101 | 52.791 |
| 4096 | 4096 | 50.116 | 46.871 | 48.590 | 49.057 | 78.482 | 110.410 |
| 30801 | 4096 | 363.604 | 361.066 | 356.014 | 361.628 | 579.429 | 611.365 |
| 34457 | 4096 | 407.377 | 405.318 | 399.298 | 404.687 | 649.516 | 682.402 |
| 31222 | 4096 | 368.073 | 365.947 | 361.373 | 367.222 | 589.421 | 621.689 |
| 34878 | 4096 | 411.950 | 409.798 | 404.145 | 409.974 | 655.952 | 689.700 |
| 75626 | 4096 | 890.347 | 888.300 | 873.301 | 884.589 | 1427.825 | 1461.075 |

80/80 shape×chunkがproduction・FTともoracle合格、全caseの終了時live allocation差0。4projection合計は測定中央値の和。FTはM128 warmで有望だが、今回のlarge-Mではwarm/coldともmaterializedより遅い。FTのnaive packing費用を隠さない。長M productionはtlsneo比約0.2〜0.7%、旧prototype比約1.9〜2.0%の追加時間で、優位とは称さない。range-loss/finite判定などの契約を追加した費用を含む。M4096 coldは旧prototype比約3.1%増。

FP32出力はchunk productを除く。FC1・chunk4096では0.4375GiB削減し、BF16境界を選ぶとその分が戻る。M30801 cold363.604msは主要4projectionの有効65.29TFLOP/s（prepare/epilogue込み）で、過去TC ceiling96.334TFLOP/sの約68%。HBM最小trafficはactivation/snapshot/出力の読書きからの下限であり、今回counter測定を行っていない。

最初のFT独自adapterのWarpM128はpinned CUTLASS epilogueのindex制約で後半64rowを反復した。half/FP32両outputで再現し、CTA64×128×64/Warp64×32×64へ制限した。小oracleのworst-row relative L2はFP32 8.51e-8、half2.43e-4。M129/tail検査を追加してから80caseを採用した。[独立診断](benchmarks/phase-2b-rework-ft-validation.json)に失敗・原因・修正根拠を残す。FT全体が不正確という結論ではない。

FP64 sampleに対するproductionの最大relative L2は2.82e-4。max abs674.73は±200000 gainを含む別尺度であり、自然値の絶対精度と混同しない。自然値4caseと全200実行列12,800cellのfull-K oracleを別に合格した。

誤差はweight-only FP64、元W8A8との差、BF16境界丸めを区別する。小shapeは全出力、長Mは先頭/中央/tailの層別row×全K×16column、全output finite scanを行う。200実行列sampleは全50blocks×4projectionの別gateで、full-model activation/品質試験ではない。

## fused decodeとscaleの評価

FT固定SHA `df4a7534860137e060e18d2ebf019906120ea204`、CUTLASS `cc85b64cf676c45f98a17e3a47c0aafcf817f088`。元APIのhalf outputをFP32と同一視せず、外部source無変更でFP32 outputの独立template instantiationを構築した。Sm70のLDG→STS間にuint8 decodeを行う。half weight scaleは1を渡してcodeを正確に保持し、FP32 xs/ws/biasは外側で復元する。BはK×N転置、+128、4byte内1/2交換でprepareする。prepare kernel、cold境界も測る。

PR #235固定head `99b976103656b84790ab405c3598e399ec191043` のCTA/K-tile・warp/MMA scaleと、row power-of-twoを比較した。K tileごとに部分積を復元すれば、別tileにある極小項を残せる場合がある。同一tile内の極端な値域は保証できない。限定probeはhalf入力・FP32部分積のcuBLASLt呼出し、tile別scale復元、allocation/planningを含む。fused Volta実装の速度ではない。未実装の融合速度を上乗せしない。

| 相殺probe | FP64 | production status | 結果 | 無guard row誤差 | K32誤差 | row ms | K32 ms |
|---|---|---|---|---|---|---|---|
| 別K32 tile | 0.002243041992 | 2 | NaN拒否 | 23.810% | 0.000% | 0.049 | 2.365 |
| 同一K32内 | 0.0003004074097 | 2 | NaN拒否 | 27.301% | 11.111% | 0.046 | 2.319 |

W16A16は合成BF16重みN=K5376、M128/4096/30801/34457×chunk1024/4096の8/8で合格（最大relative L2 8.22e-7）。PR #235のscale/restore原理は別tileの精度改善に有望だが、同一tile相殺は解決しない。別tile probeの約48倍という時間は未融合・小shapeのdispatch込みであり、融合候補の性能評価や採否に外挿しない。productionはrow方式と明示拒否を採用し、warp/tile融合は別承認に残す。

固定source・license・採否の詳細は[台帳](prior-art.md)。tlsneo sourceはコピーせず既存別cloneを使った。Torch/ATen/Pythonをnative依存に追加していない。

## 実activation admission

専用ComfyUI SHA `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac`、公開Eros、CC0 toy boat、seed702026、640×1152、141frames、8steps、LCM/simple、CFG1を再利用した。既存service/source/venvは変更せず、専用port8289の新規request IDだけを追跡した。GEMM入力統計とNorm/RoPE後QKVを対象にし、raw tensorは一時build領域、公開物はhash/統計のみ。

| sample | status | 実API | 無guard診断max abs | 同relative L2 |
|---|---|---|---|---|
| step0-block0 | 80 | 拒否・NaN | 0.005340 | 0.000396561 |
| step0-block24 | 64 | 拒否・NaN | 0.011474 | 0.000344168 |
| step0-block49 | 80 | 拒否・NaN | 0.015091 | 6.87415e-05 |
| step3-block0 | 80 | 拒否・NaN | 0.004465 | 0.000242259 |
| step3-block24 | 80 | 拒否・NaN | 0.013576 | 0.000303125 |
| step3-block49 | 80 | 拒否・NaN | 0.013745 | 0.000109445 |
| step7-block0 | 80 | 拒否・NaN | 0.003760 | 0.00031639 |
| step7-block24 | 80 | 拒否・NaN | 0.014809 | 0.000307111 |
| step7-block49 | 80 | 拒否・NaN | 0.012621 | 0.00012623 |

実APIのacceptedは**0/9**。status64はprecision、16はconversionで、8件は80、1件は64。全56headの診断V変換max absは0.0134〜0.24994で0.001を超えた。native拒否出力から誤差値は計算せず、上表は別の無guard診断のみ。request `db63da97-caa9-4c2e-bf51-734d9f00c762` のComfy実行は1565.185秒で完了し、専用serverは終了済み。[model/TE hash](benchmarks/phase-2b-rework-capture-source.json)とprompt hashを保存した。

capture時の全56head V誤差はpower-of-two target2^14を使う診断で、actual componentのexponent選択率ではない。API検証は保存したhead0・最初17query×全keyを使い、post Norm/RoPEのため再norm/RoPEを適用しない。全56head×全queryのnative検証・tela W8A16全step通過率とは称さない。無guard half diagnosticが小誤差でも既存のworst-case admissionを緩める根拠にはしない。

次の承認候補は、実FP64/FP32参照とhead/query別の誤差分布をもとにしたprecision契約の検討、または容量・時間を計上したFP32 V/PV/QK予備経路である。full BF16/FP32 Attentionへの無条件退避、guard無効化、閾値変更は実装していない。

## 容量・性能モデル

| workload | 楽観 s | 標準 s | 悲観 s | 標準resident/50 | chunk | 標準Q配置 | 標準peak GiB | 残余GiB | 条件付きComfy比 |
|---|---|---|---|---|---|---|---|---|---|
| practical-141 | 471.628 | 516.736 | 674.173 | 50 | 4096 | 再利用 | 30.443 | 1.290 | 3.037× |
| practical-158 | 559.924 | 608.593 | 780.422 | 47 | 4096 | 再利用 | 30.646 | 1.086 | 3.187× |
| daily-141 | 506.240 | 578.761 | 942.538 | 50 | 4096 | 再利用 | 30.556 | 1.176 | 比較対象なし |
| daily-158 | 595.367 | 673.639 | 1072.254 | 46 | 4096 | 再利用 | 30.401 | 1.332 | 比較対象なし |
| high | 2007.447 | 2149.290 | 2939.424 | 10 | 4096 | 別output | 30.562 | 1.170 | 比較対象なし |

margin1GiB、fallback感度0/1/10%の**admitted条件付き推定**。日常practical-158は600秒を8.593秒、daily-158は73.639秒超える。daily-141は600秒まで21.239秒だが500秒まで78.761秒不足する。実admission拒否のため、目標達成やComfy品質一致・2倍高速化の実証ではない。楽観でresident0が出るのは初期load仮定の結果であり、runtimeの既定offloadにはしない。load除外最速候補もJSONへ別保存した。

margin別Pareto、stage live set、resident/streamingと回復手順は[memory-performance.md](memory-performance.md)。同じ測定済みGEMM gainを再び1.2倍しない。112TFLOP/sは仕様、96.334TFLOP/s・HBM855.3GB/s・PCIe13.08/13.55GB/sは過去の参考測定で、今回同processのSOL/counter実測ではない。HBM bytesは下限trafficであり、counter実測とは区別する。Sparkは前提にしない。

## Gateと再現

| gate | command / scope | 結果 |
|---|---|---|
| CPU | ctest -L cpu | 54/54、skip0、fail0 |
| Volta CTest | ctest --test-dir build-volta-rework --output-on-failure | 5/5、skip0、fail0（GPU4＋CPU1） |
| FP64実行列 / natural | rework_oracles.py | 200/200＋4/4、12,800実行列cell、full K |
| 旧/new bitexact | rework_bitexact.py | 12/12、status/output一致 |
| GEMM / W16 / Attention | rework_gemm.py / rework_scaling.py / rework_attention.py --same-build | 80/80、8/8、7/7 synthetic lengths |
| 実activation | rework_activation.py | 実験完了、admission 0/9（受入れgate失敗を明示） |
| memcheck | compute-sanitizer --tool memcheck --error-exitcode 99 | A16/componentとも0 errors |
| race / sync | bash scripts/racecheck.sh build-volta-rework | 6 passed、0 skipped、0 failed、0 hazards/warnings |
| mutation | mutation_a16.py --compile-only / --run-only | 8/8 killed |
| ASan / UBSan / LSan | ctest --test-dir build-volta-component-asan | 5/5、skip0、fail0、leak検出ON |
| memory | profile_mem.py --repeat 2 --ram-cap 2G | 2/2、RSS546.67/514.03MB、writes0、VRAM leak0、major faults0、orphans0 |
| sm70 spills / SASS | check_spills.py build-volta-rework --strict-hot / cuobjdump | 32 entries、hot/cold spill0；FT別leafもspill0、HMMA512行、LDSM/LDGSTS0行 |
| modern build | sm86/89/120 h3_kernels | build成功、変更compat45 entries spill0 |
| modern全体spill | check_spills.py build --strict-hot | 既存hot15件で全体gateは不合格。base同6TU再buildで同15signature、追加0 |
| Python | scripts/volta unittest / benchmarks unittest | 49/49＋6/6、fail0 |
| style / perf | style_scan.py . --include-tests --strict / perf_lint.py --strict | ともexit0、git diff --checkもexit0 |
| House review | Simplicity / Maintainability / Extensibility | 3者最終PASS、独立構造・lifetime・capacity audit |

開始時mandarin/sweetはcleanな`cc3c6d0`。対象remoteのtask追加だけを`4777591`へfast-forwardした。upstream main `6e629214acb5a4af14f38e0318350225467aea68`はread-only確認に留め、merge/rebaseしなかった。CI通知workflowは保持した。成果物はfeature branchへ通常commit/pushし、main変更・force-push・upstream投稿は行わない。

完全な手順は[benchmark再現README](benchmarks/README.md#phase-2b改-production再現)を参照する。再現は `scripts/volta/benchmarks/build_rework.sh` → GPU lock下 `run_rework.sh`、追加DMAは `rework_transfer.py`、集計は `collect_rework.py`、モデルは `phase2b_rework_model.py`。CUDA12.9/GCC14を既存envから使用する。Torchは2.10.0+cu126。比較processに12.9 libcudart/cuBLASLtをpreloadし、native API versionはruntime12090、Lt120902、driver13000を確認した。processにはTorch同梱と12.9の両libcudartがmapされており、単一runtimeのみという主張はしない。loaded library hashもstartup artifactに保存する。system/venvのlibraryを置換しない。Nsightの無断導入、clock固定、共有service停止、モデル新規取得、課金compute、私的history/認証情報閲覧、外部連絡は0。

full `test_model_cuda_graph`、sm86/89実GPU canonical、Windows、全TE/VAE、実schedulerの連続動画とOOM/retryは未実施であり、2D/3の必須gateとして残す。今回の拒否結果を隠してPhase 2D全面統合へ進まない。
