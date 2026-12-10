# Volta Phase 2D backend integration

## Phase 3B.2 — 通常native接続（2026-12-11 JST）

[stage/feature contract](native-pipeline.md) / [実測報告](phase-3b.2-report.md)。SM70 full buildはcanonical engine/C API v5/mediaを使い、DensePipeline familyへnative TE・typed DiT・FP16 Video/FP32 Audioを接続する。未接続段階の旧capability拒否を、全prerequisiteがcompiled時だけraw T2VA可へ進めた。fixture runnerのみをfull model対応と扱わない。20export/struct ABIを維持し、caller device/stream・progress・cancel・原子的configure/cacheを検証する。

`h3_inputs.request`は従来のlatent-only診断で、encode/decodeを省略。通常raw生成はcapture不要。refs/LoRA/CFG2/vision/prefix/特殊modeは拒否し、Spark/W4は別PR。modernの既定precision/overlap/tuningを維持する。3B.1の人間品質承認は旧toy boatのみ。初回PR準備へ前倒しするが、modern/Windows/canonical gateは未完。


## Phase 3A — fixed-input全DiT（2026-12-11 JST）

[3A報告](phase-3a-report.md)、[stage/fixture契約](dit-trajectory.md)、[実測](benchmarks/phase-3a-trajectory.json)を現行状態とする。以下の2D未接続表は履歴。`h3_volta_dit`に既存embedding/sampler/AdaLNとtyped checkpoint helperを最小閉包として接続し、`model::dense::denoise` / `tela-volta-trajectory`から同一Eros入力で2refiner＋50異なるblock×8step＋独立video/audio head/LCMを実行した。通常full engineのmodel capabilityはfalseのまま。

`dense::Workspace`がstatusとscratchを一つ所有し、immutable descriptorが借用する。sampler Slotsとblock scratch sub-Ctxを分離する。既存Slotsをcoreへ昇格し、Ringのpiece番号を全stepで連続させる。staged指定でpin確保に失敗した場合は明示拒否。resident graph、eager streaming、cancel/drain/replanを検証する。C ABI、modern既定precision、未対応CFG2/LoRA/Spark/TE/VAEの拒否は保持する。FP32固定投影/headは実入力全Kの独立FP64 oracleで検査し、head RMS energyの有限値二乗overflowを防ぐ。元BF16入口の丸めは保持する。

対象は固定入力の **Dense CFG1 DiT block と短い block 列**。全モデル load、全50 block の実 forward、全 denoise trajectory、TE/VAE、生成品質は未対応である。[依頼書](phase-2d-task.md)、[結果](phase-2d-report.md)を参照。

## Build と precision policy

`h3_volta_dit` は sm70 allowlist に既存 `h3_volta`、FP32 nn caller、H3 block owner、既存 graph/vram を link する。通常の `h3_nn`/`h3_dit` archive を丸ごと link せず、未対応 TU の stub も作らない。`tela-volta` は診断、`tela-volta-stream` は明示的な試験 harness であり、通常 `tela render` の代替ではない。

```bash
source ~/.config/tela/env.sh
cmake -S native -B build-volta-integration -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DH3_TESTS=ON \
  -DH3_VOLTA_FMHA_ROOT=/home/mune/tela-phase2c-1cat \
  -DH3_VOLTA_CUTLASS_ROOT=/home/mune/tela-phase2c-cutlass
cmake --build build-volta-integration -j 6
flock /tmp/tela-volta-phase2a.lock ctest --test-dir build-volta-integration --output-on-failure
build-volta-integration/tela-volta
```

1Cat `d02a050666497ba88c9c048f656f46ae544fc170`、CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2` の clean root と notices 検査を保持する。native runtime に Torch/ATen を追加しない。`include/h3/engine.h` の public C ABI、checkpoint 形式、modern の既定 dispatch は変更しない。`nn/bounds.cpp` は従来 `nn/norm.cpp` にあった同じ bounds 診断の移動で、modern と限定 target が同じ定義を使う。

`gpu::pick_block(Facts, Build, BlockFeatures)` が保存形式と限定 backend を決める。`Capability::dit_block` と `Capability::model` は別であり、sm70 の full model capability は false のまま。`BlockPolicy::a16_fp32` は INT8/BF16 storage、FP16 TC GEMM、FP32 accumulation/output/state、unfused norm/gate/SwiGLU、compat Dense を意味する。INT8 storage を modern INT8 TC/fusion capability と解釈しない。

## Caller 到達表

source は `native/src/` 起点の owning entry。各 primitive の byte 数は `Ctx::measure()` と execute が同じ forward/carve を通る。

| entry / source | 保存・入力 → compute / output | shape / sm70 接続 | 拒否・残境界 |
|---|---|---|---|
| `gpu/capability.cpp:37 pick_block` | INT8/BF16 storage、FP32 state | 一箇所で limited policy | INT4/NVFP4、Spark/DWD/reuse/window/LoRA/CFG2 を plan 前拒否 |
| `nn/f32/linear.cpp:37 Linear::forward` | canonical ConvRot INT8 または BF16 W、FP32/BF16 X → half TC / FP32 Y | A16 prepared snapshot、FP32 scale/bias、直接 FP32 output | rank/group/smooth/hadamard/LoRA 等の未対応 metadata を拒否 |
| `nn/f32/norm.cpp:8 AdaNorm::forward` | BF16 weight、FP32 H/table → FP32 | peak RMS、`(1+scale)*norm+shift`、ranges/row_mod | invalid row_mod は device sticky status、OOB read しない |
| `nn/f32/norm.cpp:16 Gate::add_to` | FP32 residual/Y/gate → FP32 FMA | row offset と `6*hidden` modulation stride | 非finite を epilogue status に保存 |
| `nn/f32/mlp.cpp:8 Mlp::add_to` | INT8/BF16 W、FP32 state | bounded chunk、FC1 → first-half SiLU × second-half up → FC2 → gate/residual | modern fused quant/SwiGLU/LoRA を呼ばない |
| `models/h3/dense.cpp:145 Block` | `model::Block` weight views、FP32 H と modulation | 代表 block/短列の production caller、immutable owner | full sampler/embedding/final head とは未接続 |
| 同 `forward` の QKV/Attention | row 内 Q-all-heads/K-all-heads/V-all-heads、FP32 packed | `row_stride=3*heads*128`、`head_stride=128`、weighted Q/K RMS → RoPE → Component | interleaved per-head triplet に変換しない。Norm/RoPE は一回 |
| `attn/compat::Component` | FP32 raw → prepared half → FP32 output | 1Cat Q64/K128 full + Q64/K64 semantic、head 単位選択、V 共通 scale/restore | 旧 strict/diagnostic と hard failure を維持 |
| H3 RoPE | BF16 2×2 matrix | 48 pair = 3 axes × 16、192 BF16/row、先頭96 dim を回転 | 残32 dim は不変。位置/axis は caller が同じ table を渡す |
| `nn/linear.cpp:287,294,310,375` | modern BF16 state、quant/fused dispatch | forward / AdaNorm / Gate / coded / row slice | 限定targetは `nn::f32` で置換。通常nn ABIは維持、sm70からmodern fusedへ到達させない |
| `nn/mlp.cpp:244,254,260`、`nn/norm.cpp:82` | modern BF16 Norm/MLP/gate | fused norm/quant/SwiGLU/gate、chunk/row_mod | 限定targetはunfused FP32型。LoRA/fused quantを暗黙fallbackしない |
| `nn/flash.h:37,47,56,65` | BF16またはFP16 packed/interleaved QKV、同型out | header内のArgs生成/attend | H3 limitedはComponent直結。他callerは3B adapter前まで到達禁止 |
| `kernels/attn/phases.h:22 Source` | BF16 QKV/normed/centred、stride、norm/rope、reuse tail | modern dense/Spark prepare/run | FP32 Raw requestを持つlimited Componentへ接続。reuseは中央拒否 |
| `kernels/flash/flash.h:28 Args` | BF16/FP16 raw/output、causal/GQA/prefix/segments/keybias/KV writer | 通常Flash dispatcher/direct Args | full DiTはprefix無しfull Dense。LM prepare_only/cache writer、VAE interleaved/FP16は未接続 |
| `models/h3/dit_graph.h:14,27` | WarmShapeKey / GraphKey | shape/precision/path/stream/scratch/bindings/weight hash | modern既存keyは不変。limitedはimmutable owner＋version key、full sampler接続時にbackend/revision/source/residencyを統合 |
| `models/h3/dit.cpp:913,929,971,996,1018` | LoRA branch/base、row slice、reference-post hooks | QKV/out/MLP branch順序、streamed branch rebase | limitedは全branchを検査して拒否。元基底/Kronecker/row offset対応を称さない |
| `models/h3/dit.cpp:900 run_block_impl` | 現行 BF16 state / modern fusion | 通常エンジンの意味論の基準 | 今回の FP32 owner を full Model に偽装して接続しない |
| dit.cpp:379 run_full_attn / :228 run_qkv_chunked_attn | BF16 packed / modern chunk | dense/Spark/reuse/CFG 等の通常 caller | 限定 owner は full Dense のみ。head-group/reuse route は未接続 |
| `dit_sampler.cpp:695 layout_dit_slots` / `prepare` | full sampler の Slots、latent/history/refiner/head | 既存 lifetime/planner の比較基準 | private full-model closure は未link。今回 Ctx/Arena/Bump/Ring/vram を再利用し、full sampler slot wiring は3A前 gate |
| `models/qwen3vl/qwen3vl.cpp:371` LM | BF16/quant W、GQA D128、causal/prefix/cache | Component の semantic primitive は存在 | 3B: cache writer、prepare_only、prefix generation、FP32 encoder state adapter |
| 同 vision | FP32 hidden、BF16 QKV/Attention、D72 | component D72 と encoder/TF32 replacement の境界 | 3B、通常 vision caller は未接続 |
| `models/h3/image_vae.cpp` | FP16 state、D64、SplitRope | raw FP16/output adapter 境界 | 3B、conv と interleaved layout も必要 |
| `models/h3/video_vae.cpp` | FP16 decode、D64 window/register keys | flash dispatcher と direct attention 両方が対象 | 3B。direct caller を通常 dispatch の port だけで済ませない |
| `models/h3/kernels/audio_vae_kernels.cu` | FP32 causal D256 | 独自 caller | 3B。D128 Component へ強制変換しない |
| `kernels/attn/common/ptx.cuh` | modern MMA/ldmatrix/cp.async | Dense/Spark/flash closure | sm70 integration target に入れない |
| `kernels/linear/int4_common.cuh` | modern s4/s8/BF16 MMA/ldmatrix | INT4/W4A8/fused closure | 未承認形式として拒否、compile stub 無し |
| `models/h3/kernels/dwd_kernels.cu:157,222` / `video_vae_w4a4.cu:69,125` | DWD precision closure / VAE cp.async・s4 MMA | full engine link blocker | DWD 拒否、VAE は3B前 gate |

H3 table の shift/scale/gate は attention が 0/1/2、MLP が 3/4/5。attention residual を hidden に反映してから Norm2、FC2 の後に MLP residual を反映する。BF16 storage と FP32 hidden/residual を分け、checkpoint 全体を half/FP32 に展開しない。W16 final-head 実入力 gate は今回の block 接続に含まれず、未検証のまま残す。

## Feature matrix

| 機能 | 限定 owner | 通常 full engine / 後続 |
|---|---|---|
| Dense CFG1、FP32 hidden、W8A16/W16A16 | 対応 | full sampler 接続は3A前 |
| ranges / row_mod、modality table、packed QKV、48-pair MatrixRope | 対応 | 実 conditioning/positions の capture golden は別 gate |
| normal / strict / diagnostic | 対応 | 独自 raw/row/LSE 未達を Pass に変更しない |
| resident eager / capture / replay | 対応 | full-model CFG1/2 `test_model_cuda_graph` は Not run |
| 実 Ring weight schedule | 専用 harness、eager | graph に host feeder を capture しない |
| CFG2、Spark、DWD、reuse、特殊window、LoRA | 明示拒否 | 元基底/row offset/Kronecker/branch 順序の gate を閉じてから対応 |
| TE/VAE / 動画音声生成 / 最終品質 | 未対応 | 3B承認後 |

公開 toy boat/Eros fixture の LoRA を取り除いた生成結果を作っていない。今回は既存保存 tensor の値を使う数値試験で、canonical render 合格や同一 checkpoint golden を意味しない。

## Lease / status / graph 契約

`dense::Block` は move-only。device、stream、shape/stride、storage/backend、numeric policy、workspace/chunk、modulation/rope/status address、weight address/source/version/generation と scratch を owner の生存期間中固定する。一つの owner は一つの host executor から使う。借用した重み・H・table・row_mod・rope は owner の drain/破棄まで保持する。

GraphCache は owner ごとに独立し、可変 key は version のみ。その他の binding は immutable owner 自体が key の領域を規定する。`run()` は毎回 source/version/generation を host で照合してから replay する。変更時は drain、graph破棄、owner再構築、eager warm、recapture。same-address weight hot swap も version 更新と再構築が必要。H/table/row_mod/rope の **値** は address/layout/lifetime を固定し、同じ stream の capture/replay 前に更新できる。trace は eager 専用で、明示 byte capacity、device、全 read/arena/H/他 trace との非alias を enqueue 前検査する。

A16 snapshot は一行列分だけを Ctx scope 内で prepare し、同じ stream の multiply/finish 後に領域を再利用する。`Ctx::scope()` は fence ではない。Ring の別 copy stream は consumer 完了 event を待って slot を再利用する。`Ring::Trace` の borrowed event spans は Ring/feeder より長生きさせる。pageable、tail pinned、既存 PinnedUploader の bounded staging を区別して測定する。

演算ごとの status/warnings と列全体の sticky status は別領域。A16 fatal、Attention fatal、epilogue fatal、warnings を保持し、後続の成功で消さない。`reset()` は新しい列の開始時に一度、`finish()` は合法な列完了/download 境界で確認する。各 block に host sync を加えない。strict の rejection/poison は成功へ変換しない。

`cudaStreamGetDevice` は CUDA12.9 の capture 中には禁止されるため、A16 prepare の stream owner 検査は eager warm 時に実行する。capture は warm 済みの同じ owner/binding と explicit stream に限る。constructor は local owner を完成してから commit し、失敗時は consumer drain、graph破棄、arena解放。`Arena::try_resize()` 失敗後は empty であるという既存契約を変えていない。
