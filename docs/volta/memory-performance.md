# Volta Memory–Performance Co-optimization

## Phase 3B.2 — native全stageのlive set（2026-12-11 JST）

[報告](phase-3b.2-report.md) / [実測manifest](benchmarks/phase-3b.2-performance.json)。TEの圧縮全LMを常駐し、encode完了drain後にGPU weight/work/pinをrelease。conditioningのみを保持して50resident DiTへ進み、DiT resourcesを破棄してVAEを順次実行する。peakをstageごとに加算しない。実全長2本・queued cancel・cache retryはwarm CUDA free一致、NVML終了leak0、swap0/orphans0。32GiBで全nativeが成立し、観測全体CUDA total-used peak約27.455GiB、process NVML27456MiB。

TE/Videoはvram::usable_bytesと単一合法planのweight+scratch事前検査、既存DiTはSlots/Workspace/Ring/pickを維持。TE部分常駐・統合複数候補/margin sweep・24GiB全生成は未完。旧24GiB DiT成功を全pipelineへ一般化しない。stage別NVML/pin高水位/転送実byte・非隠蔽wait/冷diskロードは未実測。W4/Sparkの仮想gainを追加しない。次段は初回PR準備の範囲/gate整理である。


## Phase 3A — 実sampler live set（2026-12-11 JST）

[3A報告](phase-3a-report.md)、[実trajectory](benchmarks/phase-3a-trajectory.json)、[memory](benchmarks/phase-3a-memory.json)、[CUPTI](benchmarks/phase-3a-streaming.json)。以下は旧段階の履歴。L30801/50block/8stepで一つのscratch7.010664GiBとSlots0.674902GiBを共有し、H/refiner/rope/modulation/latent/noise/headを時系列で配置する。50owner分のscratchを確保しない。通常resident50は実DiT409.708秒、CUDA観測使用27.453GiB/free4.280GiB。47resident/2slot bounded stagingは409.318秒、使用27.094GiB/free4.639GiB、pin128.016MiB。全step出力はbit-exact。clock/少数runの変動を含むため速度優位とはしない。

free起点でmarginを一度控除する。total capは`cap - (total-free) - margin`とfree起点予算の小さい方でexternal/context二重控除を防ぐ。host physical/commit/pin headroomを大きな変換/確保前に確認。Slotsの二つのreserve後commitはallocation故障試験で状態保持を検証する。初回graph context reserve20MiB、warm exact free/pin復帰と長L全step repeatを区別する。追加margin/cap/CUPTI値はartifactへ記録し、単stepを全step実測へ外挿しない。明示stagedで確保失敗ならpageableへ暗黙fallbackせず拒否する。CUPTI overlapはcopy/kernel区間の交差でありlatency短縮率ではない。全engine/TE/VAE容量保証は3B以降。

## Phase 2D — 実caller live setと実weight streaming（2026-12-10 JST）

[報告](phase-2d-report.md)、[binding契約](backend-integration.md)、[実測/容量モデル](benchmarks/phase-2d-model.json)。以下の旧Phase2C以前の式は履歴。今回も容量と必須数値・安全性を満たす候補内で性能を比較する。

### 共通carveとstage lifetime

L30801/H5376/H56/D128/F14336、chunk4096、Lt workspace32MiB、normal。`dense::scratch_bytes` と実forwardは同じCtx carve。owner arena7,527,642,880bytes（7.010664GiB、status/alignment含む）。外部FP32 H=662,344,704bytes（0.616857GiB）。

| stage | 同時live payloadと退役 |
|---|---|
| Norm1/QKV | out0.822475GiB＋raw QKV2.467426GiB＋normalized H0.616857GiB＋一行列snapshot＋A16 chunk/workspace。Norm bufferはQKV後退役 |
| Attention（peak） | out0.822475＋raw QKV2.467426＋LSE0.006426＋Component scratch3.714336GiB。Qは既存in-place overlay、V全有効key peakの共通scale。追加full output無し |
| out/gate | QKV/LSE/component scratch退役後、out＋FP32 delta H＋out一行列snapshot/chunk。FP32直接output、gate後scratchをrewind |
| MLP | 全L中間を作らず4096rowsごとにx/out計0.164062＋dual0.4375＋activated0.21875GiB。snapshotはFC1 half0.287109またはFC2 half0.143555GiBとscale/metadata、同時両方を保持しない |
| weights | 全50圧縮block19,368,012,800bytes＋nonblock1,602,308,864bytes。checkpoint全体をhalf/FP32へ展開しない |
| streaming | offload時だけ最大compressed block387,360,256bytes×slots。2slots=0.721515GiB。resident50時0。copy/consumer eventで次のreuseを許可 |
| graph/外部 | immutable owner graph、CUDA/Lt context/heuristicはactual free-memoryで観測。control約0.011491GiBを別加算。TE/VAE/sampler latent/history/final headの未接続bytesは仮定感度0/1/2GiBとし実測扱いしない |

stage最大を取り、時系列で死んだbufferは加算しない。非同期Ring windowは同時liveとして加算。MLPはchunkごとにFC1/2 snapshotを再decodeする費用を実測に含む。raw QK直接half chunk化や全block高精度fallbackは現段階で追加しない。

CUDA total34,072,559,616bytes（32494.125MiB）を取得。resident50 projection proxyではowned29,160,309,248bytes、実free3,892,576,256bytes。合計usable owned30.782898GiBをfree起点アンカーとし、旧NVML reserved274MiB/external658MiBを再控除しない。context/外部はこの時点の差分に既に含む。各planのfresh cudaMemGetInfo、NVML before/after、RSS/page faultsをJSON保存した。

full weight＋単block live setのprojection proxyowned27.157654GiB、実block反復proxyは検証用original H/FC1 source consumer等を追加して28.094GiB。後者のharness追加領域をfull engineの必須scratchと混同しない。0→1短列は試験上二ownerでarena14.021327GiB。full samplerでは一つのarena/Slotsを共有する配線が3A前gateであり、50owner分の確保を計画しない。

### projection proxy Pareto（実測、50block×FC1 L30801を4回、2反復）

| resident | slots | source | margin GiB | owned GiB | event中央値 ms | submission+wait gap ms | pinned GiB | RSS peak GiB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 2 | pageable | 1.0 | 27.158 | 27652.12 | 0.25 | 0.000 | 20.464 |
| 47 | 1 | pageable | 1.0 | 26.436 | 27896.77 | 102.41 | 0.000 | 20.465 |
| 47 | 2 | pageable | 1.0 | 26.797 | 27944.62 | 101.94 | 0.000 | 20.464 |
| 47 | 2 | pinned tail | 1.0 | 26.797 | 27846.10 | 0.40 | 1.082 | 21.546 |
| 40 | 2 | pinned tail | 1.0 | 24.272 | 27856.30 | 0.41 | 3.608 | 24.072 |
| 40 | 2 | pageable | 1.0 | 24.272 | 28160.51 | 336.04 | 0.000 | 20.464 |
| 0 | 2 | pinned tail | 1.0 | 9.841 | 27820.58 | 29.87 | 18.038 | 38.500 |
| 50 | 2 | pageable | 0.5 | 27.158 | 27839.70 | 0.25 | 0.000 | 20.464 |
| 50 | 2 | pageable | 2.0 | 27.158 | 27860.01 | 0.26 | 0.000 | 20.465 |
| 0 | 1 | pinned tail | 1.0 | 9.481 | 29100.22 | 1476.52 | 18.038 | 38.501 |
| 39 | 2 | pinned tail | 1.0 | 23.911 | 27810.95 | 0.41 | 3.968 | 24.434 |
| 47 | 2 | bounded staging | 1.0 | 26.797 | 27849.13 | 0.38 | 0.125 | 19.508 |
| 47 | 1 | bounded staging | 1.0 | 26.436 | 27906.21 | 66.64 | 0.125 | 19.508 |

24GiB capでresident50（必要27.158GiB）とresident40/2slots（24.272GiB）はbefore execution拒否、resident39/2slots（23.910838GiB）は成立。12GiB capでresident0/1slot（9.481GiB）成立。実driver OOMを発生させずcapの同じcapacity failure classを検査した。margin0.5/1/2GiBでresident50が全てfitし、時間差は測定ばらつきと区別できない。**今回の限定scopeではresident50・1GiB marginを比較の基準**とし、0.5GiBへ下げる利益は確認できず、2GiBでも同scopeはfitする。full sampler最速/安全marginは未確定。

全offload+pinned tailはhost pin18.038GiB/RSS38.5GiBになるため既定として推奨しない。128MiB bounded stagingは既存PinnedUploaderを再利用し、pin不足なら明示拒否してpageableを無言採用しない。ring2slotは1slotより0.360758GiB多い。無圧迫のV100での余裕と、host pin予算の両方を扱う。

### 代表block proxy / DMA（実測）

全50の実圧縮sourceのFC1 M1を各consumerが読んでから、常駐する実block0をreset input・zero-curve全row modality0・RoPE無しで実行する。数値oracle harnessのmodality/RoPE構成とも異なる。全50異blockのDiT forwardではない。同じ構成のresident50/streaming出力を照合した。

| resident / slots / source | owned GiB | event中央値 ms | 追加gap ms | 8scheduleのevent差 感度s |
|---|---:|---:|---:|---:|
| 50 / 2 / pageable | 28.094 | 50054.85 | 0.000 | +0.000 |
| 47 / 1 / pageable | 27.372 | 50521.85 | 101.808 | +3.736 |
| 47 / 2 / pinned | 27.733 | 50318.91 | 0.158 | +2.112 |
| 47 / 2 / staging | 27.733 | 50335.66 | 0.131 | +2.246 |
| 47 / 1 / staging | 27.372 | 50458.22 | 63.805 | +3.227 |
| 47 / 1 / pinned | 27.372 | 50463.42 | 59.344 | +3.499 |

pinned1slotは別のresident50基準50,025.990msに対する差、他は50,054.852ms基準。初回upload約1.94–2.07s、source prepare pin約208–209ms/staging約47msをsteady前に分離。成功trialはend.sync()でconsumerと依存copyの完了を待ち、Ringのcopy streamはdrain-on-destroy RAII（core/cuda_raii.h:48）で全sourceのH2D完了をhost pinned tail解放前に待つ。staged sourceではfeeder停止とcopy/uploader drainも行う。例外時のconsumerはouter StreamSyncGuardがGPU arena解放前にdrainする。CPU drain単体の時間は独立測定しておらず、wall−event残差にhost enqueue等と共に含まれる。

| CUPTI source / slots | H2D GB/s | 実DMA ms | kernel重複% | kernel無しDMA ms | steady CPU H2D API ms |
|---|---:|---:|---:|---:|---:|
| pinned / 1 | 13.079 | 88.851 | 31.198 | 61.131 | 0.203 |
| pinned / 2 | 13.077 | 88.866 | 95.655 | 3.861 | 0.205 |
| staging / 2 | 12.416 | 93.592 | 97.790 | 2.068 | 1.024 |

各profileは1.16207856GB（3block）の実H2D。初回upload/初回staging warmは除外。二slot pinned/stagingの**実重複は95.7/97.8%**で、旧85%隠蔽（15%非隠蔽）の一律仮定とは区別する。一slot pinnedは31.2%に下がる。pageableのCPU同期はbefore/afterwait eventだけだとほぼ0に見えるため、ready_i−前consumer doneのgapも計測した。copy stream event intervalはhost staging/submit gapを含みpure DMAではない。

kernel無しDMA時間にはkernel間gapも含まれ、critical-path stall/帯域競合そのものとは異なる。実end-to-end差をモデルの別感度として採用し、重複率を直接時間短縮係数にしない。47resident2slotsの8schedule差はpinned+2.112s/staging+2.246sで、clock/host/contentionも含む。旧margin差約0.2s推定を保証しない。他Lへは外挿せず旧転送仮定と明示。D2Hは終了後のstatus16B+sample3200B/turnのみ、steadyにfull tensor D2H無し。

### 容量更新とfailure recovery

実carve/weight spans/free anchorとcontrolを使う限定容量モデルでは、margin1GiB・未接続追加bytes0でL30801/31222/34457/34878はresident50、high75626はresident24/2slotsと推定。これはallweight scheduleで各Lのfull所有を実確保した結果ではなく、実carveと測定weight spanを合成した**容量見積もり**。追加sampler0/1/2GiB、margin0.5/1/2の全45候補を[JSON](benchmarks/phase-2d-model.json)に保存し、full engine fit保証はしない。

owner構築失敗はlocal stateをcommitせず、drain→graph破棄→arena解放。`Arena::try_resize`失敗後emptyの仕様を維持する。queued work後のbad_alloc、postallocation constructor failure、small fragments、budget cap、別owner再plan、shape17→129→17、同一Ring FIFOのcancel/unwind/reuseを検査し、warm free delta0。graph存続中の誤reuse/version変更を拒否した。Ctx scopeのrewindはfenceではなく、same stream順序とRing cross-stream eventがlifetimeを規定する。

memory profile repeat2はblock試験RSS409.16/409.23MiB、VRAM leak0、write0、orphan0。実staging stream L17はRSS19364.23/19363.99MiB、minor faults247002/246986、major0、warm write0.02MiB（summary stdout）、VRAM leak0/orphan0/OOM0。longL反復のfinite/graph/arena往復とallweight各fresh processのNVML解放を別に確認。連続full動画生成の安定性は3A/3B承認後のgate。

## Phase 2C.3 — V 復元と head 分離

[scaling設計](attention-scaling.md)、[実測/再計算](phase-2c.3-report.md)。Vを既存output検査でin-place復元し、追加full outputを作らない。staged Q再利用、FP32 GEMM/Attention直接出力、same-stream lifetimeを保持する。

L30801/H56のnormal scratchは3,988,238,080bytes（3.714336GiB）。Q/K flagsと二つのsummaryのpayload456bytesは256-byte carveで512bytesとなり、全policyで旧scalar比+256bytes（0.0000002384GiB）。診断専用scalarはなく、summary ORで旧triggerを再現する。一般shapeの増分はalign境界も含め実carveで計算する。execute時allocator増分は0であり、全head fallbackや生FP32 QKVのlifetime延長は追加していない。

実nativeの全invocationをtransform/range/attend/finishに分け、容量と併記する。peerのallocatorは事前常駐分、incremental peak、返すoutputを分ける。先に測ったpeer outputを保持したharnessの**絶対peak**を、後続peer固有のworkspaceとして比較しない。精度script初回のcapture間参照残りによるOOMは失敗logとして保存し、寿命を修正して9件を再実行した。

限定高精度の追加費用は1側half residualで約0.41124GiB、両側で約0.82248GiB。16/56headなら両側約0.2350GiBに加え、分類・compaction・graph reserve・raw lifetimeが必要。FP32 SDPAの出力だけでも約0.82248GiBを要する。normalへこれらを常時追加しない。

margin0.5/1/2GiB、resident blocks、offload/overlapの既存仮定は[モデル](benchmarks/phase-2c.3-model.json)で再計算する。実L30801の費用を別Lへ外挿しない。全trajectoryはEros/Comfyのcandidate分類であり、未統合tela W8A16の実allocatorや生成成功時間ではない。未測定のSpark効果、過去の1.2/1.3係数、成功したFP32 fallbackを加算しない。

2026-12-10 JST。承認範囲は[Phase 2B改](phase-2b-rework-task.md)。**容量・数値品質を満たす計画の中で最速を選ぶ。VRAM最小化を目的にしない。** 以下は isolated component 実測と統合前の容量・時間推定である。生成成功・full allocator・full scheduler の証明ではない。

## 容量の基準

sweet の NVML total32768MiB、reserved274MiB、既存process658MiB、idle free31837MiB。CUDA認識 total34072559616bytes（32494.125MiB）を保守的に32494MiB（31.732421875GiB）へ切り下げた計画では、NVML reserved274MiBを再控除しない。既存process658MiBを一度だけ含める。free起点なら `free + callerが既に所有する再利用可能bytes` から新規 live set と reserve を引き、external658MiBをもう一度引かない。

旧モデルの CUDA context450MiB と scenario 別 other reserve は実 allocator 計測ではなく推定として残す。旧 safety512MiBは新 margin0.5/1/2GiBに**置換**する。三つは運用感度であり、絶対的な安全保証ではない。初回 Lt algorithm/descriptor、CUDA Graph、allocation granularity、非同期live set、他processの後発確保を統合時に測る。1GiBは暫定の比較点であり固定仕様ではない。

## 実装した lifetime

| 資源 | 生存期間・再利用条件 |
|---|---|
| 圧縮 INT8/BF16 source | prepare の最後の読取り完了まで。同一streamの後続解放、またはevent完了後にoffload可能 |
| prepared half snapshot、FP32 scale/bias、exponent/status | 1行列分。最後のconsumer完了まで immutable。全モデル展開なし |
| A16 scratch | chunk half activation、row exponent/status、Lt workspace。BF16出力時だけ chunk FP32 product追加 |
| FP32 GEMM output | cuBLASLtが最終出力へ直接書き、同じstreamで scale/biasを in place 復元。chunk FP32 productは不要 |
| Attention staged Q | norm/RoPE→half Qと誤差統計確定まで。その後 packed FP32 outputへ上書き |
| caller raw QKV | 今回の保守的モデルではAttention終了まで保持。QKV chunkからhalf Q/K＋full Vへの直結は未実装 |
| Attention V | 全有効keyのhead peak確定後に共通scaleを決定。admissionを省略しない |

`Binding {version,generation,device,stream}` とsnapshot address/layoutを検査する。prepare時にstream ownerとsource/snapshot device、実行時にinput/output/status/scratch/snapshot deviceを検証する。source内容・arena所有権が変わる場合はversion/generationを更新する。consumerはproducerと同じstreamに限定する。

non-owning APIはcallerに代わってleaseを保持しない。`Ctx::scope()` のoffset巻戻し自体もCUDA fenceではない。同一streamで最後のconsumerの後ろへ再利用をenqueueするか、別streamでは完了eventを待ってから再準備する。今回は別stream consumerを拒否する。例外unwind時は `StreamSyncGuard` をarenaより先に破棄する。`WarmShapeKey` / `GraphKey`への統合時はshape/chunk/workspace/dtype/Q配置、全bound pointer、version/generation/device/streamをkeyへ含める。graph生存中のsnapshot/scratch再利用は禁止し、graph破棄→consumer完了→version/generation更新→prepare→warm→captureの順にする。host Binding比較はgraph replay時には再実行されない。

## stage別の統合案

`M=rows, A=heads*head_dim, H=hidden, F=ffn`。共通 state `4M(2H+A)` は一度だけ計上する。norm temporaryは既存state yへ割り当て、別の full `M*H` を暗黙追加しない。

- QKV projection: caller FP32 QKV `12MA` ＋当該1行列のsnapshot＋計測済みchunk scratch。
- QKV prepare / Attention: raw QKV＋実component scratch＋LSE。external outputは共通state内に含むので二重加算しない。
- out projection: Attention scratchを退役し、out snapshot＋chunk scratch。入力と出力は共通state。
- FC1: full FP32 FC1 output `8MF` ＋FC1 snapshot＋scratch。完了後にsnapshotを退役する。
- SwiGLU: FC1 output＋別のFP32 FC2 inputで `12MF`。全rowのSwiGLU完了後にFC1 outputを退役する。並列in-place圧縮の安全性を仮定しない。
- FC2: FP32 input `4MF` ＋FC2 snapshot＋scratch。出力は共通state y。

これらの最大を取り、別stageを加算しない。非同期overlapする資源は重ねて加える。50/50 residentならstreaming Ringは0、それ以外は2×最大compressed行列のwindowを確保する。今回のMLP・norm arena overlayは設計案であり、既存nn/allocatorがこのlifetimeを実行する証明ではない。TE/VAE、prefix/KV、LoRA、CFG/window、host pinned、graphのlive setは2Dで実測する。

## 実測による削減

staged Q再利用はbuffer layoutのみの変更で、norm、RoPE、V peak、半精度変換、QK/softmax guard、leaf、output dtypeを維持する。削減量は `4MA` bytes。transform直後のQはtest-only CUDA Graph D2D snapshotで従来の全channel FP64 oracleを保つ。通常実行にはsnapshot copyを加えない。

| L | 別output scratch GiB | Q再利用scratch GiB | 削減GiB | 別output ms | Q再利用ms | 差ms |
|---|---|---|---|---|---|---|
| 30801 | 4.588217 | 3.765741 | 0.822475 | 620.644 | 618.828 | -1.816 |
| 34457 | 5.132826 | 4.212725 | 0.920101 | 777.261 | 776.620 | -0.641 |
| 31222 | 4.650930 | 3.817212 | 0.833717 | 638.722 | 635.438 | -3.284 |
| 34878 | 5.195539 | 4.264196 | 0.931343 | 795.776 | 793.061 | -2.714 |
| 75626 | 11.265491 | 9.246059 | 2.019432 | 3607.240 | 3621.913 | +14.673 |

56heads/D128、同一binaryの`Request.reuse_staged_q=false/true`を交互測定した。上表は完全invocationの中央値で、leaf単体ではない。7length全て全head oracle合格。highでは再利用が14.673ms遅く、margin1GiBの最速候補は別outputを選ぶ。差はこの測定での観測であり、全hardwareに一般化しない。

block相当385595392bytesの別DMA実測はH2D13.094GB/s、D2H13.560GB/s、host pinned771190784bytes。FC1 M4096とのoverlapで非隠蔽11.339ms、隠蔽18.110msだった。これはfull schedulerの転送隠蔽の証明ではない。初回QKV M128ではsnapshot/scratch/output確保＋prepare2.186ms、最初のLt projection wall30.881ms。M4096の新heuristicは13.399ms。disk/source H2D/contextは先に初期化済みで、全起動時間ではない。

GEMMはFP32出力の直接書込みで `4*min(M,chunk)*N` bytesのproductを除く。BF16境界はそのproductを明示計上する。chunkを小さくすれば必ず速くなるわけではない。snapshot再準備・weight traffic・tail・Lt workspaceを含め同一shapeで比較する。

## Pareto表と推奨の読み方

[再計算入力](../../scripts/volta/phase-2b-rework-input.json)と[モデル](../../scripts/volta/phase2b_rework_model.py)は全候補と不成立理由を保存する。旧2C.1結果は変更しない。chunk1024/2048/4096/8192、両Q配置、resident最大/最大-2/旧値（fit時）/0を意味のある候補として列挙した。各margin内で容量・時間の両方に劣る候補を除き、**列挙した合法候補内**の最短時間を選ぶ。全実装・全候補のglobal optimumという主張はしない。767候補からcold totalの40推奨、load除外の40推奨、5不成立を別保存した。楽観load係数0.3s/GiBでは全offloadの初期load節約が仮定上勝つが、resident0をruntime既定にする根拠にはしない。独立stage中央値を足さず、Attentionは完全invocation timing vectorの中央値から各stageを取り出す。主要4projection合計は4個の測定中央値の和であり、一つの4projection連続event実測ではない。

| workload | chunk | resident/50 | Q配置 | peak GiB | 推定秒 | 最速との差s | 旧peakから削減GiB |
|---|---|---|---|---|---|---|---|
| practical-141 | 4096 | 50 | Q再利用 | 30.443 | 516.736 | +0.000 | 0.033 |
| practical-141 | 4096 | 0 | Q再利用 | 26.643 | 519.973 | +3.237 | 3.833 |
| practical-158 | 4096 | 47 | Q再利用 | 30.646 | 608.593 | +0.000 | 0.561 |
| practical-158 | 4096 | 0 | Q再利用 | 26.643 | 611.636 | +3.043 | 4.565 |
| daily-141 | 4096 | 50 | Q再利用 | 30.556 | 578.761 | +0.000 | 0.044 |
| daily-141 | 4096 | 0 | Q再利用 | 26.643 | 581.998 | +3.237 | 3.958 |
| daily-158 | 4096 | 46 | Q再利用 | 30.401 | 673.639 | +0.000 | 0.572 |
| daily-158 | 4096 | 0 | Q再利用 | 26.643 | 676.617 | +2.978 | 4.331 |
| high | 4096 | 10 | 別output | 30.562 | 2149.290 | +0.000 | 0.359 |
| high | 4096 | 0 | 別output | 26.973 | 2149.937 | +0.647 | 3.948 |
| high | 4096 | 0 | Q再利用 | 26.643 | 2155.806 | +6.517 | 4.278 |

標準・margin1GiBのfrontierから最速と低容量側を抜粋した。peakはmarginを含まない全stage最大、残余は`31.732421875-peak`、旧peakの512MiB safetyも除いて比較する。highの50/50常駐は容量外。全部offloadは日常で約3秒を加え、統合時のPCIe/host容量リスクもあるため容量だけを理由に既定化しない。

margin別の標準最速（resident/50、推定秒）は次の通り。

| workload | margin0.5GiB | margin1GiB | margin2GiB |
|---|---|---|---|
| practical-141 | 50/50・516.736s | 50/50・516.736s | 47/50・516.930s |
| practical-158 | 48/50・608.528s | 47/50・608.593s | 44/50・608.787s |
| daily-141 | 50/50・578.761s | 50/50・578.761s | 46/50・579.020s |
| daily-158 | 48/50・673.509s | 46/50・673.639s | 44/50・673.768s |
| high | 11/50・2149.225s | 10/50・2149.290s | 7/50・2149.484s |

予算の `gemm_s` は新production cold projection全体（prepare/GEMM/epilogue）を含む。旧 conversion費用と追加1.2倍仮定は再適用しない。fixed BF16 projection3%、GEMM高精度退避0/1/10%、TE/VAE、PCIe overlap、loadは感度・推定である。**高精度fallbackは実装されていない。** その費用を仮定した行も成功時間の予測ではない。実activationのAttention拒否も別問題であり、admitted条件付き予算を無条件の生成時間に読み替えない。

悲観TE/VAE peak30GiB＋external0.642578GiB＋2GiB marginは必要32.642578GiBで利用可能31.732422GiBを超え、5workloadとも不成立となる。合法計画がなければ不成立を返し、解像度・frames・steps・量子化・品質を変更しない。未承認のTE evictionやcodec変更で見かけ上成立させない。

## OOM、回復、残gate

事前にchunk/workspace/snapshot/常駐blocks/window/fallback reserveを決め、合法候補を実際に確保してwarmし、初回library費用まで確認してから生成開始する。確保に失敗した場合は古いgraphを無効化し、consumerをdrainしてlocal arenaを解放し、別の合法planを構築してからcommitする。`Arena::try_resize` は旧allocationを先に解放し、失敗時はemptyとなる。旧状態保持を前提にしない。

今回のharnessは `bytes-1`、縮小budget、allocation境界の `bad_alloc` 注入32回、実APIでの32回再実行、shape往復、所有する小allocationの穴、warm free差、event pending/completion、graph poison/replayを対象とする。注入は実driver OOMではなく、穴の試験も共有GPUを実OOMへ追い込むものではない。CUDA contextを壊すillegal address、device assert、ECC等は正常なallocation失敗と区別し、同process内の無条件retryをしない。

初回benchmark harnessで、closureの参照cycleがsnapshot/Torch tensorを保持しM34457でOOMとなった。aborted runは性能採用から除外してhashを保存した。cycle除去とfinite scanのchunk化後、80caseすべてlive allocation差0で完走し、強制GCは使わない。TorchのFP64参照用初回cuBLAS workspace8.125MiBはbaseline前にwarmした。reserved/driver-usedとlive bytesを区別する。この回復確認をfull-model OOM回復の代用にはしない。

2D/3の必須gateは、全schedulerでの実carve/allocator peak、resident/prefetch/graph切替、host pin/commit budget、fallbackの容量・品質・頻度、途中cancel/cleanup→次の実動画、TE/VAE peak、50/50 residentとstreaming、sm86/89 canonical A/B、Windowsである。既存 `vram::pick()` はoption0のfull-fitを即採用するため、一般的な最速Pareto solverの証明にはならない。実測順序に基づく候補選択を統合時に閉じる。

## Phase 2C.2 — 数値policyと診断のlifetime

[数値契約](numeric-contract.md)のnormalはQ/K norm/errorのdouble2配列とV peak診断配列をcarveしない。strict/diagnosticは旧配置を保持する。同じshape・同じstaged-Q再利用での削減は、256-byte alignment込みで `align256(16*B*Lq*Hq)+align256(16*B*Lk*Hkv)+align256(4*B*Hkv)` bytes。prepareの全量FP64 error reductionとsemantic P誤差追跡もnormalから除く。実演算・half復元・outputの非finite検査は保持する。

追加する任意warning scalarはcaller所有4bytes、同streamでreset/ORする。新しいhost同期、N² score、FP32全Attention fallback reserveは追加しない。raw QKV、half QKV、staged-Q/output再利用、GEMM FP32直接output、weight snapshot lifetimeはPhase2B改を維持する。公開capture・独立FP64 oracle・prepared-headコピーは検証processだけの作業領域であり、production常駐予算へ含めない。

[2C.2報告](phase-2c.2-report.md)と[policy別予算](benchmarks/phase-2c.2-model.json)にstage時間・実scratch・resident blocks・Pareto・real semantic頻度の感度を保存する。容量と時間を同時に再計算し、normalの削減GiBをそのまま全体peak削減と呼ばない。未実装fallback成功や退役したGEMM1.2倍／Attention1.3倍を加算しない。

2C.2最終結果: A16の実native過剰拒否の証明後、A16 Planにも3policyと独立warningsを追加した。追加scratchは0、同snapshotを再利用する。実Attentionは9/9でV等のscaleによりsemantic leafを使用し、L30801 median1.898秒。合成full leaf0.559秒を実入力へ無条件適用しない。標準margin1GiBのpractical141は合成条件511.890秒/30.391GiBだが、同Lのsemantic100%費用感度1047.629秒。後段3件の数値gateが未達であり成功生成予算ではない。FP32 prototypeの増分0.822481GiBはTorch returned outputで、native reserve/lease未実装。highの旧最良はQ再利用なしであり、Q再利用あり同士の比較では削減0.126215GiB/16residentを明記する。
