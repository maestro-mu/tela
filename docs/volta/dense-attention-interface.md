# Phase 2Cへ渡すDense Attention境界

## Phase 2D — production caller（2026-12-10 JST）

`models/h3/dense.cpp::Block` が `nn::f32` と既存 Component を接続する。[型・到達表](backend-integration.md)、[結果](phase-2d-report.md)。H3は packed row内 Q plane/K plane/V plane、row stride=3×heads×128、head stride=128。weighted Q/K RMS とRoPEは Component 側で一回だけ適用。V全有効keyの共通head scale、GPU head選択、FP32直接output、staged Q再利用、normal/strict/diagnosticを維持する。`scratch_bytes(Shape,Policy)` は既存carveをmeasureする純粋queryで、独立した容量式を増やさない。

ownerの固定device/stream/address/shape/source/version/generationとscratchは最後のconsumerまで生存する。fatal/warningsは列全体へsticky OR、resetは列の先頭、finishは合法な完了境界。graph replayのhost binding再検証はownerのrun入口で行う。host feederのRing streamingはgraph captureに入れない。borrowed traceはeager限定・byte capacity/device/非aliasをenqueue前検査する。

限定Dense CFG1のみ。CFG2、window/reuse/Spark/DWD/LoRAは中央policyでplan前に拒否。Qwen GQA/prefix/cache/prepare_only、vision D72、image/video FP16 D64、audio FP32 D256は具体的adapter境界として[feature matrix](backend-integration.md)に残す。独自raw/row/LSE未達は承認済み保留で、本家必須契約を緩めない。以下は過去のcomponent段階の履歴。

## Phase 2C.3 — device head 選択と V 復元

Q/K row scaleとV head scaleを分離した。[scaling設計](attention-scaling.md)、[実測](phase-2c.3-report.md)。既存full/MHA/no metadata条件では、GPU上の全row分類によるQ/K flagsでhead単位にQ64/K128またはQ64/K64を選ぶ。GQAのKV mapping、全metadata/emptyの意味論は既存semanticのまま。Q/K温度の変更やscale閾値の引上げはproductionへ追加していない。

flagsはcaller-owned scratchの`B*(Hq+Hkv)+2` unsigned。末尾のany-QK/any-Vをdispatch/V復元と旧共通scale診断triggerへ共用する。全head unscaledでは従来4引数full、mixedでは別のfullがflat batch/head indexを使う。semantic/output側はGQA mappingを共有する。三つの固定launchをdevice flagで選び、診断専用scalarは追加しない。

fastのV exponentは既存output検査で復元する。semanticは自身で復元する。restore後にFP32/BF16 overflowを検査し、finishは従来の丸め/poisonを行う。診断専用semanticはfast-owned output/LSEを書かない。Q/output再利用、非同期stream、measure/execute共通carve、graph binding、N² score禁止、hot allocation/host sync/downloadなしを保持する。

graph replayでflags/診断triggerをresetし、headの移動・scale消失・fatal→成功→fatalを検証する。二つのfull leaf直後のoutput/LSE snapshotで所有者を確認し、後続semanticの上書きで誤dispatchが隠れることを防ぐ。full-model graph/Phase2D接続は未実施。

## Phase 2C.2 — 通常推論とstrict診断の分離

現在の数値契約は[numeric-contract.md](numeric-contract.md)、実native出力・性能・残gateは[Phase 2C.2報告](phase-2c.2-report.md)を参照する。以下の2C.1の拒否条件・旧実activation0/9はstrict policyの履歴として保存する。通常推論は `Request.policy=NumericPolicy::normal` が既定となり、旧bit16/64を一律fatalにしない。

| policy | admission / warnings | callerの扱い |
|---|---|---|
| normal | 有効入力/metadataの非finite、transform、実half表現・演算・出力/LSE overflowをadmissionへ返す。品質診断を省き、任意warningsは0 | admission非zeroなら後段へ渡さず失敗。成功でも任意入力の精度保証ではない |
| strict | 従来の半精度変換・worst-case QK/PV riskをbit16/64でadmissionへ返す。旧保守的range boundのbit32も維持 | 旧oracle/adversarial fixture、旧拒否再現に明示指定する |
| diagnostic | hard failureはadmission、旧品質条件は別のdevice `warnings` へ返す。旧保守的range boundはwarning bit64 | warnings必須。warningだけで出力をpoisonせず、出力oracleと併記する |

admissionと任意warningsは毎invocation・graph replayでresetする。warningsはadmission/出力/LSE/入力/scratchとaliasできない。fatalがある場合は引き続き全出力/LSEをNaNでpoisonし、合法なmask/padding/empty rowのoutput0・LSE−Infは保持する。半精度丸めの診断bitと実overflowのfatal bitは混同しない。

移行時は旧呼出の試験目的に応じてstrictを指定し、通常呼出ではadmissionだけを成功判定に使う。policyとwarnings addressはplan/graph bindingの一部であり、変更時は再planする。normalではQ/K double2 errorとV-peak診断bufferを確保しないため、scratch問い合わせは選択policyの `Component.scratch_bytes()` を使う。外部固定revision、stream/lease、staged-Q再利用、FP32 output、QK scaleのsoftmax前復元と共通V scaleの最終output復元を保持する。実出力の既存FP64 row/head/near-zero/LSE oracleは緩和せず、全面nn/model接続はPhase2D以降に残す。

## Phase 2B改の容量検証と実activation

`Request.reuse_staged_q`で両配置をplan時に選べる。既定trueではstaged FP32 Qがhalf Qとerror budget確定後にdeadとなるため、packed FP32 outputと同一arena領域へ再利用する。falseでは別outputを確保する。measure/executeは同じpolicyを使い、高負荷の最速候補はfalseを選ぶ。`4*batches*queries*heads*128` bytesを削減し、外部alias禁止、V head共通scale、既存admission/leaf/output丸めは維持する。TraceはCUDA event record flagsを明示でき、test-only graph snapshotで変換済みQの全channel FP64 oracleを保持する。通常traceのflags=0と実行経路は同じである。

公開toy boatの新規Eros/ComfyUI forwardから得たpost Norm/RoPE QKVを早期試験した結果、V変換の絶対誤差0.001やQK/output amplification等のguardで拒否した。[実API結果](phase-2b-rework-report.md)を参照。synthetic half-representable長L合格を実モデル通過率に読み替えない。閾値・guardは変更しない。FP32 fallbackとその容量/時間、全head・全query・tela trajectoryは後続の承認gateであり、fallbackが必ず成功する計画を仮定しない。

## Phase 2C.1の確定契約（2026-12-10 JST）

[2C.1報告](phase-2c.1-report.md)が現在の実装範囲である。以降の2C/2B節は履歴として保持する。1Cat由来Q64/K128を長Lの主方式として採用し、短Lの性能上の保留は解除済み。sm70 full model inferenceの早期拒否とmodern既定値は維持する。

### 型、plan、所有権

`kernels/attn/compat.h`の`Component plan(Shape, Request, device, stream)`と`attend(Component, scratch, bytes, stream, Trace)`がproduction component APIである。

- `Shape{queries,keys,heads,batches,kv_heads,dim,value_dim}`。B/Hq/Hkvは正、Hq%Hkv=0。Lq/Lkは0以上。DとDvはそれぞれ64/72/128。D256、その他のD/Dvは明示拒否し、暗黙変換しない。
- `Input`は`Prepared`（const half Q/K/V）、`Raw<float>`、`Raw<__nv_bfloat16>`のvariant。Rawは独立したquery/key `Transform`を持つ。`Output`は`View<float>`または`View<__nv_bfloat16>`。pointerと別のdtype flagは併用しない。
- `View<T>{data,row_stride,head_stride,batch_stride}`のstrideはint64の要素数。最後のD方向は連続。正strideのrow-major/head-major、batch、padding、packed QKV、head-interleaved QKVを受ける。重なるrow/head/batch、負/0 stride、span/index overflowを拒否する。
- planは全binding、shape、host segment/prefix descriptorを検証・固定し、host metadataを所有する。GPU pointerはplanのdeviceにあるdevice allocationだけを受ける。host/managed/別deviceのpointerは拒否する。streamもcold plan時に検証し、execute時の変更を拒否する。CUDA12.9で検証したAPIであり、torch cu126による比較では12.9 libcudartを明示preloadする。
- 出力/LSE/admissionと全入力・norm・RoPE・weight・length metadataのalias、各出力間alias、scratch alias/不足/非整列を拒否する。read同士はpacked QKVのためoverlap可。callerは検証spanを覆うallocationと全buffer/eventの完了までの寿命を保証する。
- `Component`はmove-onlyで、device allocationを所有しない。`scratch_bytes()`は`carve_buffers`のmeasure結果であり、executeも同じcarveを使う。hot pathのdevice allocation、host sync/download、host vector増設はない。空Lでもadmission初期化用scratchは必要。
- 同じoutput/admission/scratchの並行実行は禁止。並列streamには別Componentと別buffer群を用意する。`nn::Ctx`接続時はmeasure/executeとも同じbytesを確保し、最後のfinishまでscopeを保持する。

従来の`DensePlan/Args`は、事前にadmitされたfinite prepared half・D128/MHA/full用の狭いleafとして保持する。現行componentの長L基準でもあり、raw入力をこの低水準APIへ直接迂回させない。

### mask、prefix、weight、LSE

`Segment{query_begin,query_end,key_begin,key_end,prefix_slot,causal_offset}`はhost immutable metadata。Qを順番にpartitionし、current K範囲は順番・非重複。空segment/空Kを許す。省略時は全Q/全Kの1segment。segment数はLq+1以下、prefix slot数は65535以下。変更には再planが必要で、GPU contentsを書き換えるlength/weightとは区別する。

causalのcurrent可視条件は`key-key_begin <= query-query_begin + causal_offset`。既存callerに合うtop-leftがoffset0である。Lk-Lqのbottom-right offsetを自動で挿入しない。prefixはcausal offsetに含めず全体を可視とする。別segmentのcurrent KVは不可視。

`Prefix`は既にNorm/RoPE済みのBF16 K/V viewとrowsを持つ。既存`[K heads][V heads]`、head間`prefix_stride*D`のcacheをそのまま表現でき、再度Norm/RoPEしない。複数slotをsegmentから選択できる。GQA mappingは`kv_head=q_head/(Hq/Hkv)`。

`query_lengths/key_lengths`はdevice int32 `[B]`のglobal有効行数、prefixの`lengths`はslotごとの`[B]`。host segment boundsと組み合わせる。無効lengthはdevice admission error。metadataはgraph replayごとに再検証する。per-segment/per-batchの可変length配列は独立APIとして提供していない。

current `weights`はFP32 `[B,Lk]`、prefix weightはslotごとの`[B,prefix.rows]`。添字はglobal current Kまたはそのslot内Kであり、segmentごとに曖昧に連結しない。0はmask、有限正値は自然対数をlogitへ加える。負、NaN、±Infは有効length内で入力エラー。padding weightは読まない。

可視keyがないqueryはprepare/range判定の対象からも外す。padding、weight0、unused prefix、causalで全queryから不可視のK/Vはpeakへ寄与せず、未使用payloadのNaN/巨大値を計算に混ぜない。all-masked/empty rowは厳密にoutput0、LSE−Inf。Lq0は空出力で成功し、B0/H0などの不正shapeとは区別する。

LSEは自然対数FP32、連続`[B,Hq,Lq]`。prefix/currentを同じonline FP32 max/sum/outputへ順番に取り込む。独立partial/LSE merge APIやN² score allocationを追加せず、空prefixの後に有効currentが来る場合も同じ経路で扱う。

### Prepare、RoPE、scale

Rawはcallerのfull FP32/BF16 QKVを保持し、別のFP32 staging Q/K/Vへ変換する。Q/KはFP32 weighted RMSNorm→RoPEの順。epsilon0はNormなし、weighted Normには有限正epsilonが必要。重みはcheckpointと同じBF16 `[D]`。

RMSNormは`peak=max(max_abs(x),sqrt(eps))`、`denominator=mean((x/peak)^2)+(eps/peak)/peak`で計算する。varianceだけを見て極小入力を0にしない。hidden-state AdaLNのmodulationはQKV投影前の既存callerの責務であり、Q/Kへ二重適用しない。

- `SplitRope`はfloat2 cosine/sineのprecomputed table。前半pと次のpをpairにし、2p以降は変更しない。Qwen64/36 pairs、Video VAE24、Image VAE16などを同じ型で渡す。
- `MatrixRope`はBF16 2×2 matrix table。H3の独立に丸めた`c,-s,s,c`、48 pairs/先頭96chを保持する。
- tableはQ/K別、row/batch stride別。軸、mRoPE section、global/local position、identity suffixの生成はモデル側に残す。今回位置生成や全model forwardを移植しない。

D/Dv64/72は128へzero-padしてTC operandを作る。logit scaleは元Dのcaller指定値をそのまま使い、出力は元Dvへtruncateする。

Q/Kはrow×head別のint exponent、Vはbatch×KV head共通のint exponentを使う。peakが32超、または非zeroで2^-10未満なら`frexp(peak).exponent-5`を選び、`ldexpf(value,-e)`でhalf化する。floatの`2^-e`を先に作らない。

QKはsoftmax前に`ldexp(dot*frexp(scale).mantissa, eq+ek+scale_exponent)`で復元し、その後にln(weight)を加える。Vのpeakは全有効・可視current/prefixについて確定してからhalf化する。共通KV head scaleを最後のFP32 outputへ復元するため、異なるscaleのpartialを未復元のままmergeしない。

### admissionと数値契約

caller-owned device `unsigned* admission`を毎回0へresetする。hostで検出できる不正binding/shape/scale/streamは例外、GPU contentsによる異常は非同期bitsetで返す。

| bit | 意味 |
|---:|---|
| 1 | invalid length metadata |
| 2 | invalid weight |
| 4 | nonfinite input/Norm/RoPE payload |
| 8 | transform後の非finite（入力bit4との併発も許す） |
| 16 | Vのhalf復元の相対損失>2^-10、またはhalf復元overflow |
| 32 | FP32 arithmetic overflow/range risk、非finite output/LSE、BF16 output overflow |
| 64 | cancellation/quantization/probability lossの保守的risk guard |

Q/Kのhalf復元L2 normと変換誤差をdoubleで記録し、全可視Kの最大norm/error、FP32 dot/restoreの丸め項を含むlogit error指標を検査する。logit error>0.01、またはV peakを掛けた指標>0.05はbit64。V変換の最大absolute loss>0.001もbit64。semantic leafではonlineでhalf P丸めとexpf誤差指標を追跡し、V peakで復元した指標>0.01を拒否する。これらの値は再現試験とともに固定する。

**admissionは特定の変換・数値risk検出であり、任意FP32入力についてFP64誤差barやゼロ近傍relative accuracyを数学的に保証する証明ではない。** half QK/PV operand、half probability、FP32 accumulationの近似を維持する。危険例を全体平均へ埋めず、head/row別・near-zero absolute・LSEを独立oracleで検証する。大値をclampしない。

K norm/errorとV peakはbatch/KV head内の全有効keyの最大値を使うため、別segmentだけから可視の大値により、有効queryを保守的に拒否する場合がある。all-masked queryはこの判定から除外する。

非zero admissionでは出力とLSEを全てNaNでpoisonし、0成功に偽装しない。bitの重複を許す。無言fallback、FP32 reference実行、hot host同期はない。callerは通常の結果待ち境界でstatusを読み、非zeroなら後段へ使わず失敗を返す。CUDA API/launch errorは即時例外である。実activationの失敗率/高精度fallback必要率はPhase3Aの未測定gate。

### leaf選択と後続接続

full/MHA/no metadata/no scalingでは既存1Cat Q64/K128を使用する。mask/GQA/segments/prefix/weighted/scale復元は同じSm70 primitivesによるQ64/K64 semantic leafで扱う。追加stateを持ちながら0 spillを満たすための分離であり、L閾値によるshort-L backendではない。FP32 max/sum/output/LSE、half Pを両経路で維持する。

全raw/staged QKV、half、packed FP32 output、scale/error/visibility metadataはfinishまでlive。容量は[性能モデル](performance-model.md)へ実carveで反映した。Q/K chunk化、FP32 Vだけを保持する容量改善、fused producer接続は未実装であり、今回の予算へ加算しない。

cache/graph keyにはbackend+固定外部revision、device/stream、B/Lq/Lk/Hq/Hkv/D/Dv、入力/出力型、全stride/alignment、Transform/epsilon/RoPE型とpairs、mask、segment bounds/offset/prefix slot、prefix rows/strides、全binding/scratch/status addressを含める。length/weight等のGPU contentsはaddress/lifetimeを固定し、毎replay admissionする。topology/address/precision変更時は再plan・graph破棄が必要。

Audio VAE D256、Image VAE既存FP16 raw→FP32 adapter/FP16 output、prefix cache writer/kv_out/prepare_only、full engine/model graph、real checkpoint portは未接続。対応済みなのはtyped componentであり全model対応とは称さない。C ABI/checkpoint、既定sm86/89/120 hot path、sm70 model capabilityは変更しない。

> The Volta dense-attention backend targets long-sequence video workloads. Sequences of 128 tokens or fewer have not been specifically optimized. Short-sequence correctness is tested; performance may be lower than other implementations.

L128の既測tlsneo0.087ms/native0.114msはPhase2Cの同一V100・H56/D128・QKV-strided・FP32 output/LSE比較値。差は承認済みである。[2C.1性能表](phase-2c.1-report.md)には今回のpaired値を別に記録し、将来のupstream PRにも上記制約を残す。

## Phase 2Cの実装済み境界（2026-12-10 JST）

Phase 2B.5のW8A16＋FP32状態は承認済みの主候補。[今回の報告](phase-2c-report.md)が現状であり、以下の2B/2B.5節は設計履歴である。全semantic adapterの完成とは区別する。

`kernels/attn/compat.h` は **finite prepared half / full noncausal / D=Dv128 / MHA** に限定した内部API。`Shape{queries,keys,heads,batches,kv_heads,dim,value_dim}`（後3値を省略すると拒否）、要素単位int64 `View<T>{data,row_stride,head_stride,batch_stride}`、FP32 outputと自然対数LSE `[B,H,Lq]` を受ける。QK/PV、online max/sum/output状態はFP32、PV operand Pはhalf丸め。FP16出力のcastではない。入力scaleは有限・正のFP32値。FP32 QK自体のoverflowを防ぐrange admissionはまだない。

- BLHD、BHLD、fused QKV-strided、head/row方向のpadding、batch、rectangular fullを処理する。重ならないrow-major/head-major viewだけを受け、それ以外のstrideはhostで拒否する。strideの型はint64だが、選択CUTLASS kernelのint32 index上限も検査する。
- 16-byte aligned contiguous BLHDは直接実行する。その他はcaller-owned scratchへpackし、必要ならFP32出力をunpackする。`DensePlan`がdevice・shape・pack policy・scratch bytesを持つ。measure/executeは同じ`carve`を使う。scratch上限の保守的問い合わせは`bytes(shape)`、実際の必要量は`plan(...).scratch_bytes`。directの場合は0。非contiguous QKV・contiguous outputのsquare形では `6*B*L*H*128` bytes（256-byte carve alignmentを加算）。
- plan時だけdevice/architecture照合とkernel attributeを設定する。executeはDeviceGuard、入力/出力/LSE/scratchのspan・alignment・alias検査とlaunchのみ。hot allocation、host sync/download、ATen/Python runtimeは0。任意streamでの同時使用には各呼出専用のscratch/output/LSEが必要。
- payloadのfinite/admitted-rangeはcaller前提であり、GPU値をhostへ戻して検査しない。`scale`のNaN/Inf/0/負値はhostで拒否する。null/misaligned LSE、入力/出力alias、scratch alias、不足scratch、plan作成後のalignment/pack-policy変更も拒否する。
- zero keys/queriesは明示エラー。all-maskedの0/−Inf、causal、GQA、D64/72、異なるDv、segments、prefix、weighted-keyはこの型では提供しない。呼出adapterをまだ接続していないため、既存modelをfull計算へ黙って置き換えない。FP32/BF16 raw QKV→weighted RMSNorm→RoPE→range guard→half、head共通V scaleと復元も **C1未完了gate**。

固定外部sourceは1Cat H3 `d02a050666497ba88c9c048f656f46ae544fc170` とCUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`。CMakeの明示した2 rootが一致・cleanのときだけsm70 allowlistへ追加する。外部コードはrepositoryへ転載しない。必要BSD noticeはbuildの`notices/`へコピーする。modern targetから新TUを除外し、sm70 model capabilityはfalseのまま。

Phase 2Dのcache/graph keyは固定backend＋外部revision、B/Lq/Lk/H/D/Dv、stride/alignment/pack policy、operand/state/output precision、mask topology、device、全binding/scratch addressを含める必要がある。値を書き換えるbufferはaddress/lifetimeを固定する。今回のplanはcacheやmodel graphを実装しない。

## Phase 2B/2B.5の設計履歴

**Phase 2B.5追記:** [同一sweet比較](phase-2b.5-report.md)で長Lの先行WMMAと既存Sm70 CUTLASSを評価した。下記の現行設計契約は保持し、production leaf/adapterは未追加。新しいhalf→FP32 outputとQKV/V lifetimeの提案は末尾へ区別して追記する。[Prior Art](prior-art.md)を2C開始・方式確定の必須gateにする。

2026-12-10 JST、Phase 2Bの設計成果。**この文書は実装契約であり、Phase 2Cのkernel・adapterは追加していない。** sm70 capabilityは全Attentionを未実装として拒否する。

## 現在の接続点

| 所有箇所 | 実際の入力・役割 | Phase 2Cで必要な境界 |
|---|---|---|
| `kernels/attn/attn.{h,cu}` `source` | DiT QKV `[L,3,H,D=128]`、Q/K/V offset `0/HD/2HD`、row stride `3HD`、head stride `D` | BF16 QKVから独立prepare、Dense専用leaf。既存INT8/FP8 prepareを流用しない |
| `kernels/attn/phases.h` `Source` | qkv/normed/centred、QK norm、rope、reuse | semanticな情報は参照可。quantized operands/modern ISAは不採用 |
| `nn/flash.h` `packed_qkv` | `[L,(Hq+2Hkv)D]`、Q/K/V offset `0/HqD/(Hq+Hkv)D`、head stride `D` | Qwen GQAのHq/Hkvを維持 |
| `nn/flash.h` `interleaved_qkv` | `[L,H,3,D]`、Q/K/V offset `0/D/2D`、row stride `3HD`、head stride `3D` | DiTの並びと混同しない。Video/Image VAE用 |
| `kernels/flash/flash.h` `Args` | causal/full、norm、RoPE、segments、prefix、weighted key、kv_out、prepare_only | public引数を保ち、型付き内部adapterへ。`.as_fp16()`だけではsm70対応にならない |
| `models/qwen3vl/qwen3vl.cpp` `attend_lm` | prefixを先にcausal処理しKV保存、その後clip segmentsへprefixを供給 | prefixは全clipから参照可能、clip同士は隔離。cacheの層/slotを保持 |
| `models/h3/video_vae.cpp` / `image_vae.cpp` | segment付きfull、独自norm/RoPE、非128 head dimあり | dimensionはmodel configから渡す。sm70でのlegal tileを事前検証 |

## 内部leafの固定契約

NVCC-free headerに、非所有の `View<T>{data,row_stride,head_stride,batch_stride}`（strideは**要素単位のint64**）、`Shape{batch,q_rows,k_rows,q_heads,kv_heads,q_dim,v_dim}`、`Mask{full,causal}`、segment/prefix descriptor、FP32 logit scale、FP32 key bias、typed BF16 output、workspace pointer/bytesを持つflat引数を置く。dtypeとpointer型を別々の矛盾するflagにしない。half operand leafとFP32 operand leafを別signatureにし、未実装dtypeを明示拒否する。推論専用dropout=0、backwardなし。

Q/K/Vの準備はFP32 norm→RoPE→range判定→layout変換。既存storageとprefix保存はBF16。入力QKVをin-place更新せず、prepare済みbufferを同じstream上に生成する。prefix KVは `[2,Hkv,prefix_stride,D]`、`prefix_stride>=prefix_rows`。GQA mappingは `kv_head=q_head/(Hq/Hkv)`、HqがHkvで割り切れない場合は拒否する。

Q/Kを `Q'=Q·2^-eq`, `K'=K·2^-ek` へscaleしたら、**各QK tileのlogitをsoftmax max/expより前に** `2^(eq+ek)/sqrt(D)` で復元する。head/row/tileごとの指数を明示的に持ち、全行で一定と仮定しない。key bias `ln(weight)` は復元後に加える。QKのscaleをsoftmax後に掛け戻すことは禁止。FP32 logit/softmaxのoverflowや失われる小値が許容契約を外れる入力は、明示FP32計算またはfailとし、clampや無言half化は禁止。

VのscaleはPVの**部分outputの合算前**に復元する。オンラインsoftmaxのrunning max/sum、output accumulatorはFP32。重みPをhalfへ丸める場合は独立の精度barで評価する。BF16 bridgeの「入力をFP32へ展開できる」ことだけでQK/PVの全値域を保証しない。

maskはsoftmax前の `-Inf`。causalは各segment内のquery位置に対しcurrent keys `k_local<=q_local`、prefix全体は可視。異なるsegmentのcurrent KVは不可視。paddingを確率に混ぜず、all-masked queryのoutput=0、LSE=`-Inf`、NaN=0件を独立oracleで固定する。ゼロkey/空segmentは定義済みall-maskedとして処理するか、adapter検証で拒否し、未初期化outputを返さない。weighted keyの0はmask、負値/NaN weightは入力エラー。正の重みはFP32 lnを事前計算する。

## layoutとworkspace

候補Aはstrided BLHDを直接受けるleaf。candidate BはBHLD contiguousへ一度prepareしてから呼ぶ。まず同じprepared値を両方へ渡してkernel差を測る。copy-onlyはidentity layout copyを単独計測し、packed kernel全時間−contiguous kernel全時間をcopy時間と呼ばない。既存Phase 2A値はFP16でnorm/RoPEを含まないのでadapter込みの目標値ではない。

全score N²のallocationは不可。prepared halfの基本容量は `2B·(Lq·Hq·D + Lk·Hkv·(D+Dv))` bytes、FP32はその2倍。別途FP32 output accumulator `4B·Lq·Hq·Dv`、必要ならLSE `4B·Hq·round_up(Lq,alignment)`、row/tile scale、segment/prefix metadata、選択kernelのbounded workspaceを加算する。tile scoreはshared memory/registerだけに置く。workspace上限は選択kernelとshapeから計算し、512MB等の固定成功保証は設けない。

`measure` と実行で同じcarve関数を使い、Ctx scopeをquery出力の最終利用まで保つ。ring由来重み/入力はeventでconsumer完了までleaseを維持する。prefix cacheはadapter scratchと別寿命。streamを跨ぐ共有にはeventが必要。

Phase 2DのWarmShapeKey/GraphKeyにはbackend・dtype・tile/layout・batch/Lq/Lk/Hq/Hkv/D/Dv・mask・segment/prefix topology・prepare precisionを含める。GraphKeyにはstreamと全binding address、scale/metadata address、prefix/cache version、workspaceも含め、shape/precision/residency変更時にgraph/cacheを無効化する。値の可変bufferをkeyから省略する場合はアドレスが安定し内容更新がcapture順に保証されることを明示する。

## 独立Sm70候補と依存

Phase 2A環境と同じ [PyTorch `449b1768`](https://github.com/pytorch/pytorch/tree/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention) を固定してsourceを確認した。`kernel_forward.h`、`gemm_kernel_utils.h`の `DefaultGemmType<Sm70,half_t>` は `8x8x4` Volta MMAを選ぶ。PyTorchのCUTLASS submoduleは `f88806b1e31dfa579842638740216dd41fc6c588`。repo内CUTLASSとの同一性は未確認で、混在を既定にしない。

直接headerをincludeするだけでは独立しない。`kernel_forward.h` は `ATen/cuda/PhiloxUtils.cuh`、`c10/util/Exception.h`、curand、`at::PhiloxCudaState`、`TORCH_CHECK`に依存する。関連headerは `epilogue/{epilogue_pipelined,epilogue_rescale_output}.h`、`gemm/{custom_mma,find_default_mma,mma_from_smem}.h`、`transform/tile_smem_loader.h`、`debug_utils.h`、`gemm_kernel_utils.h` とその推移的iterator依存。`pytorch_utils.h`のdtype→ATen変換とhost dispatch macroは不要候補。

Phase 2Cではdropoutなしのcompile-time specializationからPhilox state/curandを除去し、host検証をtelaのruntime_errorへ移す最小leafをまず別targetでcompileする。license/noticeを残し、必要header閉包をmanifest化してから採用する。PyTorch全体やATen ABIをtelaの依存にしない。BSD-styleのPyTorch LICENSEとBSD-3-Clause CUTLASSの原文を保持する。今回外部sourceのvendoring・旧forkからのcopyは0件で、CLA署名やupstream投稿もしていない。

## 次の限定実装とoracle順

1. `kernels/attn/compat.{h,cu}` と独立source targetでhalf full attention、最小strided view、FP32 softmax/output、no dropoutを実装。ここで初めてkernel候補のheader閉包・sm70 SASS・zero spillsを検証。
2. 小shape FP64 scalar oracleでtail/partial warp、full、causal、GQA、segments、prefix、weighted key、padding/all-masked、head dimsを通す。scale復元忘れとmask方向をmutationで検出。
3. `attn::Source`、`flash::Args`のBF16 prepare adapterを接続。QK norm/RoPEを元の順序で比較し、極端値・相殺を含むFP32 referenceを固定。
4. Phase 2Aと同じL=30801/34457/75626、H=56、D=128、packed/contiguousでwarmup3/5、layout copyとkernelを分離する。TE/VAEの実config形状は別系列。clock/power/ECC・GPU競合・全workspaceを記録。
5. 全model/fusion/graph接続はPhase 2D以降。sm86/89のcanonical品質/graph gateを維持する。Spark/reuse最適化は今回追加しない。

上記は次フェーズの作業提案であり、開始には別途承認が必要。

## Phase 2B.5の見直し案（未承認）

long-LではSM70 WMMAの直接BLHD/QKV-strided入力＋FP32 outputを有力候補とし、short-LのCUTLASS優位を残す。候補選択はshape/layout/precisionを持つ一つのtyped planへ集約し、GPU/モデル判定を各callerへ散在させない。FP32出力のflat signatureをhalf/BF16出力と区別し、dtype flagとpointer型の矛盾を許さない。Qwen/VAE固有shape・任意batch/Dv・weighted-keyを旧forkが全対応しているとは仮定しない。

Vをhead共通scaleでhalf化する場合、全有効keyのpeak確定まで値を保存する。初期候補はfull FP32 packed QKVを保持してprepare後に解放する。容量改善候補はQKVのM chunk出力からQ/K norm/RoPEを直接halfへ書き、**全行のFP32 Vだけ保持**して最後にpeak/castする。単一passで未確定のV scaleを使わない。K chunk別scaleを採るなら、各PV partialを復元してからonline/LSE mergeする別契約・別oracleが必要。

FP32 h/attn/y、prepared QKV、packed QKV/V、GEMM/MLP scratch、prefixのlive setを既存VRAM plannerで計算する。prepare測定のRoPE有無とoutput precisionをmanifestで区別する。GraphKeyには実行precision/layout、scale buffer、prepared weight versionとaddress/lifetimeも含める。

元forkのSm70 kernel、依存を切ったCUTLASS、peisuke Sm70 FA2を同じ測定境界で比較してから2Cのproduction方式を決める。今回はATen/外部kernelをvendoringしていない。license/notice/header閉包、全mask、LSE/all-masked、GQA/prefix/segments、scale復元、spills/3 sanitizers/graphを承認後に検証する。
