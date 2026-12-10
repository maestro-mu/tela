# Phase 2B.5 完了報告 — Prior Art Firstと方式の再選択

2026-12-10 JST。依頼書: [phase-2b.5-task.md](phase-2b.5-task.md)。測定値・gateの確定表は本書末尾の集計、[比較manifest](benchmarks/phase-2b.5-comparison.json)、[候補別性能モデル](benchmarks/phase-2b.5-model.json)。Phase 2A/2Bの入力・結果を保存した。

## 結論と採用提案

**Phase 2BのK分割＋INT64経路を最終方式に固定しない。W8A16＋FP32 hidden/residual/norm/epilogueを主候補に変更することを推奨する。** 同じsweet、同じ公開H3重みと合成activationで、先行tlsneo方式を直接実行し、独立prototypeと比較した。独自GEMMを書き続けることを目的にせず、既存cuBLASLtのFP16/FP32経路を使う。Phase 2BのBF16/整数厳密leafはreferenceとして保持する。

M30801の主要4投影は2B基準674.292ms、独立W8A16 cold357.865ms、先行cold362.844ms。W8A16は先行と同等域に到達した。更新した標準予算は141/158 frameで初期619.424/734.849秒、最適化仮説518.648/611.561秒。**158 frameの600秒達成と同等品質は未実証**である。

**Denseは長LのWMMAを有力候補に追加し、短LはCUTLASSを残す。** 単にPython SDPAをBLHD viewで呼ぶ時間だけを基準にするとlayout側の損失をkernel性能と混同する。BHLDへprepareしたCUTLASS、直接BLHD/QKV-strideを読むWMMAを同じ値で比較し、copy-only、FP32出力化を分離した。WMMAをすべての長さ・モデルへ一律適用する提案ではない。

**高速方式は全BF16/FP32値域を保存しない。** 通常分布・外れ値・wide row gains・±200000で有望だが、極小値、同一row内の大きい相殺、小項の消失は別gateである。W8A16がW8A8よりweight-only参照に近いことは、生成品質が同じことの証明ではない。FP32退避率を実activationで測定しておらず、性能モデルの0/1/10%はprojection呼出し単位の感度仮定である。未実装のrow compaction/分類/graph分岐の費用を測定済みとしない。

**今回の成果は比較・実証・設計変更案である。** production backend、nn/model ABI、generic dispatchは変更0。Phase 2C本実装、full engine port、canonical生成、Spark移植は行っていない。方式の最終採用は依頼者の承認事項とする。

## 調査と再現性

開始branchはcleanな `daa3d3b`、originの依頼書commit **`3f34517469d18dd4e145662f12e7fb217dd8f3f6`**へfast-forwardした。mandarin/sweetを同じbranchへ同期した。開始時upstream **`080be7e550db5153d0600aa87cbd686491402f99`**、終了前 **`88fe0a5d284ffb1b165908f72ae4e12779c58545`**と関連Issue/PR・forkを調べたが、merge/rebaseしなかった。途中の追加差分と後続portへの影響も[台帳](prior-art.md)に記録した。

独立比較コードは **`e82ac9cc1366d93575829f5ebc229b291abbb75a`**。LSE reference分類を厳密化する後続commitは `45dbe8c`。後者はAttention測定開始前にsweetへ同期した。各componentの実行時HEAD、script hash、adapter/kernel/library hash、原始ログhashをmanifestに保持する。ソースの現在のSHAと過去の測定SHAを混同しない。

先行技術の固定SHA・調査範囲・license・実装根拠・採否は[台帳](prior-art.md)。tlsneo HEADは既知の `b61a7fbb425650accaa0a1021a055ed4b0e5dd17`から進んでいなかった。sweetの別clone `~/tela-prior-tlsneo`で実装を変えず構築し、repo内にはC ABI adapterだけを追加した。外部sourceのcopy/cherry-pick、重みdownload/書換え、既存ComfyUI/venv/service/Toolkit/driverの変更は0。

環境はV100-PCIE-32GB、driver580.196.07、CUDA12.9/GCC14、ECC有効、250W、既存PyTorch2.10.0+cu126。PCIeの112 TFLOP/sと先行SXM2の125 TFLOP/sは仕様値としてのみ併記する。SXM2の報告値をpeak比で補正したものを実測とは呼ばない。clock/powerを固定せず、同じGPUでlockにより自分の測定を直列化し、1Hz telemetry/pmonを保存した。共有サービスは止めておらず、外部負荷の完全排除は保証しない。

compilerはnvcc12.9.86/GCC14.3。調査中に、Python wheelが既定でcuBLASLt12.6.4を先にloadすることを検出した。最終GEMM/storage比較とsanitizer/memory gateはprocess限定の`LD_PRELOAD=/usr/local/cuda/lib64/libcublasLt.so.12`で**実loadしたcuBLASLt12.9.2（120902）**を確認して再実行した。初期12.6結果は公開集計から外した。Torchのbuild表示cu126、probeのruntime API12.9、実際にloadしたLtのversionを別々にinventoryへ記録する。Attention/normはLtを呼ばない。既存venvやsystem libraryは変更していない。

## GEMMの数学・精度と測定範囲

ConvRotは `R=(B⊗B⊗B⊗B)/16, B[i,j]=(i+j==3?-1:1)`。Rは対称直交。row-majorでは `W_hat=diag(s_w) q_w R`、`y=(xR)q_wᵀdiag(s_w)+b`。既存canonical helperを使うGPU prepareと、符号行列から構成するFP64 original-domain/rotated-domain oracleを独立に照合した。標準Walshの符号規約でcheckpointを解釈しない。

W8A16は元のFP32またはBF16 activationをFP32で行単位power-of-two scale・H256回転し、最後にhalfへ丸める。重みcodeのhalf化は-128を含めて正確で、row scaleとBF16 biasはFP32 epilogueで復元する。元activationのINT8量子化を省く。K%256でないConvRotは拒否し、M chunk4096と実tailを処理する。N tail、M=1/128/1024/2048/4096と全日常・high Mを区別した。

公開 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20,970,379,616 bytes）のSHA256をread-onlyで再計算し、既存の `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779`と一致した。block0のQKV/out/FC1/FC2を1行列ずつ読み、全モデルをhalfへ展開しなかった。実activationの固定tensorは利用しておらず、通常分布に8種類のrow gainを与えた合成入力である。

ComfyUIのEros141/158 baselineとはcheckpointも異なる。候補モデルへの反映は同architecture・同M/N/Kのコスト校正であり、Erosの品質・実activation一致や同条件tela E2E実測ではない。

二つの数値軸を分離した。

1. 量子化済み重みをFP64で元基底へ復元したweight-only参照。別にactivationをFP64回転した参照と一致を確認する。
2. **同じ入力・重みから作る実Phase2B leafのBF16出力**。INT8 activationの整数dotをCPU INT64で確認し、FP32 row/column scale＋bias＋BF16 RNEと一致させる。FP64でactivationまで量子化した診断は別名で保持し、この軸の代用にしない。

production oracleは全K、全出力finite scan、8 gainを先頭/中央/tailで層別sampleした最大24行×16列。全出力FP64 oracleとは呼ばない。max abs、p99 abs、relative L2、row別relative L2、BF16出力、ゼロ近傍absを記録する。さらに元forkの全50blocks×4行列・12800 sample cellsの試験をsweetで再実行した。

timingは同一streamのCUDA eventとsync込みwall。通常10 warmup/30反復、production3/5、median/min/max/p10/p90を記録する。warm projectionはactivation prepare→全M GEMM→scale/bias/output。cold projectionはW snapshot作成も含むが、disk/H2D/allocator/初回heuristicは含まない。GEMM-only、activation-only、W prepare、epilogueは別測定で、個別中央値の和をprojectionの実測値とはしない。GEMM-onlyはprepared chunkを再利用して全M相当のGEMMとtailを実行するもので、全Mの入力を保持したprojectionとは分ける。

Phase2B baselineも同じ実重み・入力に由来するINT8 codeを使い、W/X cast・K≤1024・INT64合算・BF16 epilogueを含めて再測定した。このleaf境界には元activationのConvRot/INT8量子化が入らず、W8A16 projectionにはConvRotが入る。baselineに有利な差を明記し、既存約35.2 TFLOP/sとの再現性と、候補間の総時間を示す。

## FP32内部状態・normの判断

FP32にするのはhidden/residual/norm/epilogueであり、全weightではない。BF16 storageからの変換を繰り返す案、BF16入力＋FP32出力、FP32状態を保持する案を同じnorm kernelと独立prototypeで比較した。H5376とH56×d128、代表M、QK normとKV head単位scaled Vを測定する。minimum HBM trafficは理想下限で、複数pass・cache・実際のHBM byte counterではない。

先行normは1e30の二乗overflowをpeak scalingで避ける。一方、`variance==0`でinverseを0にするとepsilonが有効な極小RMS入力も0になることを独立FP64 oracleで検出した。候補はepsilon込み分母で判定し、centered normの定数rowはanchorからの差で平均を計算する。旧経路の失敗を隠さず、修正版のoracle・sanitizerと併記する。

Q/K weighted norm→split-half RoPE→half、VのKV head共通scale→PV出力での復元は、先行実コードと既存独立FP64 suiteで確認した。自作のprepare timingはQK norm＋V peak/castまででRoPEを含まない。元forkのweighted norm/RoPE・LoRA・gate・SwiGLU・residual順序と限定NN blockは別の実テストで確認した。FP32を保持してもtrue FP32 overflowや極端な相殺まで解決するわけではない。

## Dense Attentionの判断

同一half Q/K/V・H56/d128、同一full maskで、L4096/16384/30801/34457/75626を全head比較した。BHLD、別bufferのBLHD、fused QKVのstrided viewを分ける。小shapeはtail/causal/GQA/D64/D72/valid keys/all-maskedを独立参照で確認し、output誤差だけでなくLSEと空行output=0/LSE=-Infを合否へ含める。

tlsneoはBM128/BN64・8warp、FP16 QK/PVとFP32 accumulator/softmax/output。PyTorch CUTLASSはFP16 outputなので、FP16→FP32を含む追加timingを用意した。全L² scoreを確保せず、production参照は3 query行×全Kを計算した。FP32-input AttentionのPhase2A時間は別の低速referenceとして保持する。

長LでWMMAを推奨する根拠は同一sweetでの測定であり、先行forkのM4096統合67.17msをAttention単体の値としていない。元forkの限定blockもsweetで再実行し、71.3254msを観測したが、synthetic modulation/RoPE、weight prepare込みの別境界である。full modelの時間ではない。

短Lで速いCUTLASSを理由なく外さない。将来のtyped DensePlanでshape・layout・output precisionに対応する候補を選び、Qwen/VAE固有shapeと完全なmask/prefix/segments/weighted-key契約は別gateにする。SM70固有WMMA fragment配置をTuringへguard変更だけで使わない。

追加でpeisukeの実Sm70 FA2、FasterTransformerのSm70 fused weight decode、llama.cppのVolta schedulingも発見した。今回の同shape実測は欠測である。これらを遅い/不可能と判定せず、2C方式確定前の限定比較候補として台帳と計画へ残した。rwashyの主要Windows `.pyd`はLinux sweetで直接実行できず、再build source閉包も未確認。標準Spark-H3の公開dispatchはsm80以上であり、今回sm70 production実装は確認できなかった。

## 容量、保守性、必要な手戻り

FP32化だけで `h/attn/y` に `2M(2H+A)` bytesが追加され、M30801では約1.028GiB増える。これにQKV/V、prepared half、weight snapshots、GEMM/MLP chunk、LSEとprefix cacheが加わる。全keyのV peakが確定する前に全Vをhalfへ確定する設計は成立しない。

モデルには二つの明示lifetime案を置いた。第一はfull FP32 packed QKV＋half QKVをprepare時に保持する保守的な案。第二はchunkごとにQ/Kをprepareし、full FP32 Vだけ保持して最後にpeak/castする案である。後者のscatter/prepare lifetimeは未実装で、モデル上の改善仮説とする。QKV/Attention/MLPの独立phaseは容量を単純加算せず、実live setの最大で計算する。既存INT64 sum reserveを退役し、compressed重みの常駐block数とRing/H2Dも容量から再計算した。これらはallocator実測の代用ではない。

`Tensor<T>`/`Ctx::alloc<T>`は既にfloatを扱うのでallocatorの新設は不要。手戻りはtyped Linear/Mlp/AdaNorm/GateとDiT buffer/graph/VRAM planが中心になる。current `row_mod`、LoRA row offset/Kronecker/swap、CFG/window/rebindを旧forkの狭いAPIで置き換えない。Qwen visionのFAST_TF32とLM prefix/GQA、Video/Image VAEのhalf、Audio VAEのfloatを別々に扱い、全codecを一律にFP32化しない。C ABIとcheckpointは保てる。

## 比較による意思決定

| 候補 | 性能・数値 | メモリ・実装 | 判断 |
|---|---|---|---|
| W8A8 K≤1024＋INT64 | 整数dot厳密。A16より遅いが既存referenceとして有用 | sum/product scratch、分割GEMM。新しく整数精度研究を最優先にしない | 基準/予備経路として保持。最終高速backendの既定採用は推奨しない |
| 一括FP16 code-dot W8A8 | Phase2Aで速いが極端値整数誤差11216。W8A16とは異なる方式 | 実model品質は未検証 | 速度上限参考。未合格を既定採用しない |
| W8A16＋FP32状態 | 先行そのものと独立prototypeのsweet比較で有望。weight-onlyとW8A8差を分離 | FP32 state/V lifetimeとtyped model変更が必要。32GiBは常駐率を含め計画 | **主候補として採用推奨**。実activation/品質/guardが承認gate |
| W8A16＋BF16 storage | state容量と現ABI変更量を抑える。出力roundingと再変換が増える | Phase2Bに近い段階的導入。QKV prepareの一時FP32は必要 | 移行案/容量予備経路。FP32状態との品質差をPhase3Aで確認 |
| range-aware W16A16 | 固定BF16投影の高速候補。synthetic square shapeの測定は実全projection分布ではない | 単一half scaleで全値域は保存できない。guardとFP32 referenceを残す | guarded候補。無条件置換は不採用 |
| 長L WMMA Dense | 直接strided入力とFP32出力が有利。短LではCUTLASSに負ける | 小さい独立leaf。SM70座標・mask完全化が必要 | 長Lの主候補。短L・別modelは実測別選択 |
| Sm70 CUTLASS FMHA | 既存実機基準。layoutを揃えるとpacked値より速い | BSD notice、ATen/Philox等のheader閉包除去が必要 | 短L/比較基準と予備候補。性能で劣るshapeへ無条件固定しない |
| fused decode/FA2/低bit/Spark | 有望な公開実装あり。今回は主要比較外の欠測あり | format/precision/依存/品質の追加gate | 台帳へ保留。未測定の改善率を実測に含めない |

性能で負ける整数経路を残す理由は独立oracle・互換基準であり、速度の最終仕様として採用する理由ではない。短Lで負けるWMMAを一律採用することも提案しない。新しい候補より遅いproduction方式を選ぶ必要が出た場合は、差、品質/容量/権利/保守の根拠と代替案を示して改めて承認を得る。

## 後続計画

1. **Phase 2C（承認後）:** 台帳を更新し、Sm70 FA2等の追加候補と短/長Lを比較してtyped Dense leafを選ぶ。half→FP32/BF16 output、softmax/LSE、GQA、segments/prefix/weighted key、tailsを独立oracle→mutation→sanitizer→production shapeの順で実装する。
2. **Phase 2B差分の再設計（承認後）:** A16/FP32 typed overload、immutable prepared W、range admissionとreference経路を設計する。FasterTransformer型fused decodeはFP32 output/ConvRot/scale境界を揃えた限定leafで評価する。旧forkのnn一括移植はしない。
3. **Phase 2D:** current row_mod/LoRAを保ったnorm/epilogue/SwiGLU/residual、QKV/V lifetime、既存VRAM/Ring、graph/cache keyへ接続。分類/退避頻度と実費、実peak、reload/offloadを測る。既存modern GPUのcanonical/graph gateを維持する。
4. **Phase 3A:** 正規に得た固定activation/conditioning/latentで50block・全step、W8A8との差、FP32/BF16 storage差、相殺/音声を評価。量子化モデルに整数厳密性が必要かはこの品質gateで判断する。
5. **Phase 3B:** 承認canonicalと同一Comfy条件でfull engine/E2E品質・2倍・500–600秒を判定。Sparseを使うならexact/summary/routing/reblock/warmupを含める。

今回の本実装開始提案はここまでであり、Phase 2Cへ自動的に進まない。

## 確定実測・性能モデル・gate集計

### 同一sweetのGEMM（ms）

主要4行列の中央値を合計したprojection群の値。各行列は全M・tailまで実行する。FP32入力/FP32出力のA16と、同じ入力に由来するW8A8/BF16出力を示す。baselineにactivation量子化費が入らない差は前述の通り。4行列を連続した一つのeventで測った値ではない。

| M | GEMMのみ | 候補warm | 候補cold | 先行warm | 先行cold | 2B W8A8 | 候補cold TFLOP/s |
|---|---|---|---|---|---|---|---|
| 4096 | 40.635 | 47.253 | 49.034 | 47.763 | 49.869 | 91.349 | 64.380 |
| 30801 | 306.909 | 356.028 | 357.865 | 360.834 | 362.844 | 674.292 | 66.333 |
| 34457 | 344.185 | 400.007 | 400.666 | 404.367 | 407.120 | 753.536 | 66.280 |
| 75626 | 755.146 | 878.032 | 878.465 | 889.093 | 888.634 | 1652.699 | 66.349 |

独立prototypeと先行は同等域で、サンプル出力差は全84ケースで0。先行coldに対して候補coldはM30801で約1.4%、M34457で約1.6%短い程度であり、別アルゴリズムによる大幅改善と主張しない。2B基準より日常Mのcold projectionは約1.88倍速い。M4096の先行SXM2報告66.8–76.6 TFLOP/sはwarm/別GPUであり、このcold値と直接順位を付けない。

| M | activation準備 | W snapshot | FP32 epilogue | BF16入力/出力 cold |
|---|---|---|---|---|
| 30801 | 33.157 | 2.197 | 23.369 | 357.456 |
| 34457 | 37.140 | 2.234 | 26.335 | 400.720 |

stage単独中央値は独立採取である。モデルはcold総時間−GEMM単体を変換/epilogueに置き、上表のstageをもう一度加えない。W snapshotの約2.2msだけを見てfused decodeの余地が小さいと断定しない。GEMM内部のweight trafficも変わるためである。

| 数値軸（各caseの最大） | cases | relative L2 | max abs | p99 abs |
|---|---|---|---|---|
| W8A16 FP32 | 80 | 0.000500181 | 781.511 | 505.666 |
| W8A16 BF16 round | 80 | 0.00327312 | 8192 | 1024 |
| range W16A16 FP32 | 4 | 0.000250712 | 62.7943 | 39.378 |

FP32行はweight-only FP64への誤差。BF16 round行は候補出力と参照をそれぞれBF16へ丸めた後の差であり、FP64そのものへの誤差と混同しない。

absolute errorはrow gain/重みscaleに依存し、単独の無劣化barではない。W8A16と実W8A8出力のrelative L2は約0.00646–0.01403。これは方式変更差であり整数dotの実装不一致とは別である。先行200行列/12800点はworst layer relative L2=0.000571791、worst row=0.000825714、max abs=503.743で元報告と一致した。

adversarial 28記録ではsubnormalのK256/512/5376の3例がfiniteのままrelative L2=1（max absは1e-34未満）になった。全ケース無条件合格ではない。NaN/Infのrow伝播と他rowのfinite性、±200000、zero、相殺、outlier、invalid Kを別々に記録し、subnormal 3例だけを明示除外した。

range-aware W16A16はBF16 weight/FP32 activationをそれぞれ行別にscaleしてhalfへ変換し、FP32 epilogueで両exponentを復元する。下表はN=K=5376の合成square、FP32出力（ms）。固定BF16投影全shapeの実測ではない。最大値をscaleしてもrow内の小項が保存されるとは限らず、FP32基準とguardを残す。

| M | 候補warm | 候補cold | 先行cold |
|---|---:|---:|---:|
| 1024 | 1.086 | 1.278 | 1.374 |
| 4096 | 3.745 | 3.888 | 4.001 |
| 30801 | 28.126 | 28.209 | 28.685 |
| 34457 | 31.481 | 31.648 | 32.116 |

GEMM workspaceは32MiB、M chunkは最大4096。ベンチは全M出力を保持し、同時に候補と先行のweight snapshotも確保するため、manifestのlive tensor/allocator peakは比較processの値である。統合後のstate/lifetime容量は別途下記モデルで見積もり、測定済みfull-model peakとはしない。

### Dense Attention（同一入力、FP32出力、ms）

CUTLASS列はFP16出力からFP32への変換を含む。WMMAはnative FP32出力。全H56/d128。両者のoutput oracleと、WMMAのLSE oracleに合格した値を表示する。PyTorch SDPA APIはLSEを返さないため、そのLSE自体は今回の比較で直接検証していない。

| L | WMMA BHLD | CUTLASS BHLD | WMMA BLHD | CUTLASS BLHD | WMMA QKV-stride | CUTLASS QKV-stride |
|---|---|---|---|---|---|---|
| 4096 | 16.236 | 14.311 | 16.326 | 14.868 | 16.378 | 15.099 |
| 16384 | 248.707 | 244.796 | 249.084 | 259.162 | 250.407 | 260.747 |
| 30801 | 871.849 | 901.004 | 872.302 | 1036.471 | 878.811 | 978.349 |
| 34457 | 1090.111 | 1134.533 | 1089.521 | 1317.185 | 1098.013 | 1247.882 |
| 75626 | 5215.184 | 5828.558 | 5241.477 | 8622.241 | 5260.853 | 7601.398 |

BHLDで比べても長LはWMMAが有利だが、L4096はCUTLASSが速い。L75626のBLHD同士の約1.65倍差にはlayout効率差も含まれる。これを最善layoutのCUTLASSに対する純kernel倍率とは呼ばない。

| L | BLHD copyのみ | copy＋CUTLASS FP16出力 | QKV-stride copyのみ | copy＋CUTLASS FP16出力 |
|---|---|---|---|---|
| 30801 | 4.784 | 904.131 | 4.786 | 903.638 |
| 34457 | 5.344 | 1137.162 | 5.359 | 1137.187 |
| 75626 | 11.462 | 5838.195 | 11.534 | 5898.393 |

prepare-inclusive列は連続BHLDへ3本copyしてCUTLASSを実行した実測で、FP32出力化は含まない。最終FP32出力には別castが必要。生成時から適切なQKV layoutを出す案は今後のintegration gateであり、copy costを測定済み0にしない。

### FP32 normとbridge（ms）

下表は**同じ修正版**、H5376、weightなしhidden RMSNormの比較。BF16列は明示widen、最後の列はBF16 storeまで含む。実AdaLN/weighted norm/RoPE全体の時間ではない。

| M | FP32保持 | BF16入力→FP32出力 | BF16 storage往復 |
|---|---|---|---|
| 4096 | 0.446 | 0.637 | 0.801 |
| 30801 | 3.319 | 4.832 | 6.104 |
| 34457 | 3.706 | 5.403 | 6.832 |
| 75626 | 8.076 | 11.783 | 14.924 |

別のweighted norm比較では、M30801の先行FP32=2.931ms、修正版=3.160ms、M34457は3.471/3.719ms。修正版は通常入力で約8%遅いが、極小RMS入力のゼロ化を修正する合理的な代償である。2回×400 blocks相当の差は約0.18/0.20秒。先行のsubnormal RMS失敗を保持し、修正版は16 oracleケースに合格した。

QK norm＋V peak/cast準備はM30801=8.442ms、M34457=9.384ms（RoPEなし）。Vを0/1e-18/1/1e18倍した56 headを個別にFP64参照し、QKに1e30を含めてprepareとPV scale復元を検証した。全head合算L2で小さいheadの誤りを隠さない。

### 候補別の全体予算（秒、実測leafで校正した推定）

FP32状態＋W8A16、full FP32 QKV案。各セルは**初期 / 最適化仮説**。最適化のGEMM1.2倍・Attention1.3倍はまだ実測していない。実activationのFP32退避率0/1/10%、未知統合reserve3/10/30秒を各シナリオへ置き、旧TE/VAE/PCIe/HBMの仮定も残す。

| workload | 楽観 | 標準 | 悲観 |
|---|---|---|---|
| practical-141 | 574.393 / 473.412 | 619.424 / 518.648 | 778.462 / 679.527 |
| practical-158 | 686.448 / 562.931 | 734.849 / 611.561 | 908.032 / 786.809 |
| daily-141 | 674.078 / 556.601 | 746.516 / 629.246 | 1111.689 / 996.285 |
| daily-158 | 838.399 / 686.489 | 916.337 / 764.658 | 1316.354 / 1166.764 |
| high | 2664.851 / 2130.680 | 2804.769 / 2271.101 | 3592.789 / 3063.652 |

practicalはComfy baselineとMが一致するEros系列のコスト校正。dailyはtext512を含むM31222/34878で、Attentionは新shape未測定のため旧校正を保持する。品質/checkpoint条件の一致は未実証。Comfy実測1569.344/1939.469秒に対し、新標準初期619.424/734.849秒は2倍予算の内側だが、**tela実測speedupは欠測**。141の最適化仮説518.648秒は500–600秒内、158の611.561秒は600秒へ11.561秒不足する。初期値を600秒達成としない。highは別負荷で目標外。

| 候補（標準） | workload | 初期 s | 最適化仮説 s | 推定peak GiB | 常駐 /50 |
|---|---|---|---|---|---|
| BF16 storage | practical-141 | 621.698 | 520.919 | 26.000 | 47 |
| BF16 storage | practical-158 | 737.653 | 614.363 | 26.514 | 47 |
| BF16 storage | high | 2809.046 | 2275.339 | 31.845 | 44 |
| FP32状態 | practical-141 | 619.424 | 518.648 | 26.973 | 47 |
| FP32状態 | practical-158 | 734.849 | 611.561 | 27.664 | 47 |
| FP32状態 | high | 2804.769 | 2271.101 | 31.857 | 37 |
| FP32＋guarded W16＋V-only | practical-141 | 602.981 | 502.205 | 26.000 | 47 |
| FP32＋guarded W16＋V-only | practical-158 | 716.386 | 593.099 | 26.000 | 47 |
| FP32＋guarded W16＋V-only | high | 2720.154 | 2186.485 | 31.407 | 47 |

BF16 storageとFP32の速度差は小さい。FP32推奨の主根拠は余計なroundtrip/丸めを減らし、先行のFP32状態設計と揃えること。mixedの158=593.099秒は固定投影3%のW16 rate外挿とV-only lifetimeに依存する未実装仮説。full FP32 highの31.857GiB/37常駐は容量式上のfitにすぎず、実allocator fitの保証ではない。Phase2B sum reserveと新scratchを二重加算しない。

| 標準 FP32 | GEMM | Attention | 準備/epilogue | Attn cast | norm/prepare | 残traffic | 未知reserve | 未隠蔽転送 | load/非DiT等 | 合計 |
|---|---|---|---|---|---|---|---|---|---|---|
| practical-141/initial | 149.699 | 348.921 | 20.179 | 0.000 | 6.032 | 6.071 | 10.000 | 0.283 | 78.241 | 619.424 |
| practical-141/optimized | 129.443 | 268.400 | 20.179 | 0.000 | 6.032 | 6.071 | 10.000 | 0.283 | 78.241 | 518.648 |
| practical-158/initial | 167.914 | 435.808 | 22.366 | 0.000 | 6.718 | 6.792 | 11.187 | 0.283 | 83.781 | 734.849 |
| practical-158/optimized | 145.198 | 335.237 | 22.366 | 0.000 | 6.718 | 6.792 | 11.187 | 0.283 | 83.781 | 611.561 |
| high/initial | 432.261 | 2096.591 | 48.834 | 0.000 | 14.699 | 14.906 | 24.553 | 1.224 | 171.700 | 2804.769 |
| high/optimized | 382.421 | 1612.762 | 48.834 | 0.000 | 14.699 | 14.906 | 24.553 | 1.224 | 171.700 | 2271.101 |

GEMMには主projectionの退避感度と固定BF16投影proxyを含む。不一致shape、固定投影比率、非DiT、fusion/graph/LoRA費は依然不確か。モデルは不合格leaf・不一致Attention scope・重複shape・非有限/非正時間を拒否し、全stageの和と容量を再計算する。

### Sparkの将来感度（未測定）

更新Dense予算Aに、2/8回Dense warmup、Sparse相対効率0.8、仕事率r、全render追加cost Oを置く。`T_sparse = T_dense - A + A*(0.25 + 0.75*r/0.8) + O`。rはretention率ではなく実計算仕事率。下表は標準初期FP32、O=30秒であり、sm70実装・品質の実証値ではない。Oを10/100秒にするには表から20秒引く/70秒加える。

| workload | 仕事率100% | 75% | 50% | 25% |
|---|---|---|---|---|
| practical-141 | 714.847 | 633.068 | 551.290 | 469.512 |
| practical-158 | 846.563 | 744.420 | 642.278 | 540.135 |
| high | 3227.880 | 2736.492 | 2245.103 | 1753.715 |

Dense自体を改善するとSparseによる絶対削減幅も小さくなる。routing/summary/reblock/scale/LSE/exact分岐と時系列・音声品質を測る前にSparkを必須にしない。

### 検証結果と残るgate

| gate | 実行結果・範囲 |
|---|---|
| sweetの先行無変更suite | 11/11、failed0 / skipped0。200実行列・12800点、限定NN blockを含む |
| 通常実測 | GEMM84、BF16 storage48、Attention5長×3 layout×3経路、norm8＋prepare4、cast/修正版bridge各6。合格点のみモデルへ |
| CUDA C ABI / oracle | invalid入力9、ConvRot基底65536 cells、small projection4、norm16、Attention3、scaled-V head56、free bytes差0 |
| compute-sanitizer | memcheck / racecheck / synccheckすべて0。小shape validation scope |
| sm70 SASS/spill | 独立9 entries＋先行44 entries。STACK/local spill0、strict-all合格 |
| profile_mem 2回 | VRAM leak0、orphan0、warm write0MiB、warm major faults7、peak RSS1572.96MiB以下。小validation scope |
| CPU regression | ctest -L cpu:54/54、failed0 / skipped0 |
| model/collector regression | 標準library32tests合格。旧入力/結果保持、失敗/欠測/重複/数値分類、時間/容量、gateログ破損を検査 |
| 数値policy mutation | 4tests合格。NaN/Inf、LSE破損・reference異常・空行、gain/tail sampling、微小値を検査 |
| repo-local hygiene | style_scan --include-tests --strict、perf_lint --strict合格 |
| 未実施 | full model CUDA Graph、real activation品質、E2E render、sm86+89 canonical A/B、Windows build、5× TSan。production native変更0 |

1Hz telemetry計1919点で使用VRAM最大27474MiB、SM clock930–1380MHz、温度49–78℃、uncorrected ECC増加0。電力sample最大306.56Wを観測した。250Wは設定limitであり全sampleが下回ったという意味ではない。pilot/validationを含む期間の範囲で、full model peakや各leaf専用値ではない。終了時GPUは既存サービス分658MiB、利用率0%へ戻った。

3 auditorの指摘によりW8A8実出力reference、gain層別sampling、fail-closed finite/LSE、実C ABI unhappy paths、cold W16予算、Attention出力cast、一時buffer lifetime、実行source hash、実suite/gateログ照合を修正した。公開するのは集計・hash・独立sourceであり、巨大raw log/tensor、外部source/binary、重みはcommitしない。再現コマンドは[benchmarks/README.md](benchmarks/README.md)。採用・本実装開始は依頼者の判断に委ね、ここでPhase2Cへ進まない。
