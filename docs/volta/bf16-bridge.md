# Phase 2B BF16 bridge の契約

## Phase 2D — storage と state の接続（2026-12-10 JST）

[実装範囲](backend-integration.md)、[数値/実測](phase-2d-report.md)。BF16保存weight/normとFP32 hidden/residual/modulationを別の型で扱う。`nn::f32::Linear` はINT8 ConvRot W8A16/BF16 W16A16、FP32またはBF16入力、FP32直接outputを選ぶ。prepared half snapshotは一行列だけで、checkpoint全体を展開しない。LoRA/rank/group/smooth/hadamard等の未対応metadataは両保存形式でallocation前に拒否する。

FP32 AdaNorm、row_mod、attention/MLP gate、SwiGLU、residualを実H3 block意味論で接続した。範囲外row_modはOOBせずsticky fatal、後続演算の成功で消さない。modern BF16 fused dispatchとpublic C ABIは維持する。W16 final-head実入力は Not runであり、blockでのW16対応をfull head検証済みとしない。Qwen visionは現行FP32 hidden＋BF16 QKV/Attention outputで、3Bにはこのadapter境界を保つ。

独自Attention raw/row/LSE未達は承認済み保留。本家必須oracle、実overflow、semantic、strict/diagnosticは従来基準のまま。以下は過去段階の履歴。

**Phase 2C.2追記:** [数値契約台帳](numeric-contract.md)で、upstreamのFP64/FP32 oracle・量子化floor・graph/生成品質gateと、このfork独自のruntime guardを区別した。Attentionの通常呼出は `NumericPolicy::normal`、旧拒否再現はstrict、quality warningと実出力の同時診断はdiagnosticを明示する。warningsはadmissionと別のdevice unsignedで毎回resetし、fatal admissionだけを通常推論の失敗判定にする。[Dense契約](dense-attention-interface.md)に移行方法を記載する。

A16の `.001` 相対変換guardはupstream共通の公式閾値ではなく、Phase2B改で追加した独自range_loss2の一部である。実FP32/BF16 activation・実weightで通常丸めによる過剰拒否を確認したため、A16のPlanにもnormal/strict/diagnosticを追加した。quality bit2はstrictでstatus、diagnosticでwarnings、normalでは拒否せず、実pack/output非finiteはfatalとする。prepared weight lifetime・FP32直接output・scratch、pedantic FP32/BF16 referenceと整数厳密referenceは保持する。根拠と旧新結果は[Phase2C.2報告](phase-2c.2-report.md)を参照。以下のPhase2B/2B.5記述は各経路の歴史的契約であり、全生成品質合格を意味しない。

**Phase 2B改追記:** [A16 production component](phase-2b-rework-report.md)を追加した。旧BF16→pedantic FP32→BF16と整数厳密referenceは保持する。FP32/BF16 input→row-scaled half TC→FP32 scale/bias/output、明示BF16丸めを区別し、negative exponentでtinyを扱う。全BF16値域の無条件保存は主張しない。nonfinite/range loss/invalid scale/overflowはstatus＋NaNで拒否する。全checkpointのFP32/FP16常駐化、暗黙fallback、全nn/model接続は行わない。snapshot/lifetimeと容量計上は[memory-performance.md](memory-performance.md)。

**Phase 2B.5追記:** 以下は実装済みreferenceの現行契約。W8A16＋FP32 hidden/residual/norm/epilogueとguarded W16A16を[比較評価](phase-2b.5-report.md)したが、無条件の置換やruntime自動選択は追加していない。FP32/half bridgeの先行方式、subnormal・相殺の限界と採否は[台帳](prior-art.md)を参照。

2026-12-10 JST。実装: `native/src/kernels/linear/compat.{h,cpp,cu}`、scratch の唯一の定義: `compat/layout.h`。**sm70 compile/link、V100数値・production測定・sanitizerを検証済み。FP32相殺とモデル品質には下記の制約がある。** [gate一覧](phase-2b-report.md)を先に参照する。

## 選択

BF16 storage → FP32 → `DenseGemm` (`CUBLAS_COMPUTE_32F_PEDANTIC`) → FP32 bias → BF16 RNE を最初の明示経路とする。FP16 TC を使う自動選択は実装しない。FP32 leaf の比率は100%であり、モデル全体の FP32 比率の測定値ではない。norm/residual/LoRA をここへ融合しない。checkpoint は変更しない。

既存 Phase 2A fixture を CPU の IEEE half 演算で再現した[解析](benchmarks/phase-2b-bridge-cpu.json)では、直接 half 化で有限値6件が overflow、4件がゼロになる。power-of-two `2^3` で復元すると overflow は0になるが、小値4件を失う。BF16 最大有限値と最小 subnormal を同じ行に置くと `2^113` でも最小値を失う。相対L2が小さくても意味ある小値・相殺の保証にはならない。

tensor単位のscaleは全体の外れ値に支配される。row単位は別行の外れ値を分離できるが同じ行の広い値域を解決しない。tile単位も同一tile内では同じ問題を持ち、K方向scaleの復元は各部分積の合算前に必要。単一scaleの可逆性は「scaled halfから戻した全有限値が元のBF16展開と一致する」で判定すべきで、amaxだけでは不十分。今回はscale探索・動的同期・証明されていないlossy選択を導入せず、FP32を安全側の基準に固定する。

## 数値境界

| 境界 | 契約 |
|---|---|
| `widen` | BF16有限値を正確にFP32へ展開。subnormal・signed zeroを含む。NaNはNaN、Infは符号を保持 |
| `round` | FP32→BF16 round-to-nearest ties-to-even。NaN payloadの保存は約束しない。BF16表現範囲を超える丸めはInf。clampしない |
| BF16 GEMM | FP32入力・FP32 accumulation。TF32/BF16高速演算をpedantic指定で禁止。FP32でbiasを加え、BF16へ一度丸める |
| FP32限界 | 入力値域の維持は実数GEMMの完全性を意味しない。積・途中和のFP32 overflow/underflow、演算順による相殺誤差は残る。最大BF16×最大BF16が有限に収まる約束はしない |
| 非有限値 | conversionはIEEE分類を保持。GEMMのNaN/Infは伝播する。モデル内部で非有限値を許容する仕様は別gate |

人工fixtureだけを使用し、既存モデル・中間tensorは読んでいない。実モデルactivationの分布と相殺影響はPhase 3Aで継続評価する。V100の全65536 encodingのidentity GEMMで最小subnormal〜最大有限値を検証した。広値域GEMMでは最大absolute差125952、relative L2約3.34e-26を観測した。大きい項の相殺で小さい項を失い得るため、これを全値域の厳密GEMMまたは品質合格とはしない。

## API・scratch・寿命

`Shape{m,n,k,chunk_rows}`、`Bf16{x,w,bias,y}` を渡す独立production leaf。X `[M,K]`、W `[N,K]`、Y `[M,N]` のcontiguous row-majorのみ。任意strideを暗黙に受け付けない。BF16は2-byte、scale/FP32は4-byte、diagnostic INT64は8-byte整列。入力・output・scratchの重なり、null、非正寸法、size/address overflowをlaunch前に拒否する。read-only X/W同士の共有は許す。

`bf16_bytes(shape)` と実行は同じ `carve<float>` を使う。`C=min(M,chunk_rows)` とすると、個別256-byte整列前の容量は `4NK + 4CK + 4CN + 32MiB`。全モデルのFP32化ではなく、1行列Wを呼出中だけ展開し、X/productはM chunk間で再利用する。行列が終了したらscratchは解放・再利用可能。callerがArena/Ctxとstreamを所有し、同一streamの完了まで入力・出力・scratchを生存させる。複数streamの共有scratchは不可。

leaf内のGPU allocation、host download、stream/device synchronizeは0。cuBLASLtの既存algorithm cacheを再利用する。初回algorithm選択とcache構築はwarmup扱いで、graph captureはwarm後に別途検証が必要。`[tela:perf]`のnoteで明示FP32経路を記録する。`nn::Ctx`への接続・GraphKey/WarmShapeKey・融合はPhase 2D以降。

## 試験と性能

`tests/volta/leaf.cpp` がproduction入口を呼ぶ。全65536 BF16 encodingの展開/復元、196608件の丸め境界、全encodingを通すK=N=1 identity GEMM、広値域・通常・M chunk/tail、INT8 code-dotを用意した。identityは孤立した小値の消失を直接検出し、広値域fixtureの大きい相対許容差に隠さない。

一般GEMMのbarは最適化前に `gamma_K * sum_abs_products + BF16 half-ULP`（`gamma_K=K·2^-24/(1-K·2^-24)`）とする。FP64 oracleをBF16へ丸めた値との差もmax abs/relative L2/p99/zero近傍absで出力する。このbarは最悪誤差上限であり、model品質barではない。INT8 code-dotはINT64参照との差0、scale/bias/BF16はFP32参照に一致を要求する。production形状では全出力finite確認＋先頭/中間/末尾3行×3列の全K oracleで、全出力FP64比較とは称さない。

代表M=2049（2048+tail1）および実ワークロードM=30801/34457、H3主要N/Kの4組を測定した。[数値・時間・環境manifest](benchmarks/phase-2b-leaf.json)に全結果を保存した。通常warmup10/30、production3/5、CUDA event中央値と同期を含むwall平均、scratchを記録する。warmupの完了eventを待ってからwall計測を開始する。optional caller-owned event tripletでcast、dot+sum、epilogueを一度のwarm callで分離し、total中央値とは区別する。sm70/89/120の6 kernel entriesでspills0、memcheck/racecheck/synccheckも問題0。FP32 leafは常時100%で、未検証half pathへの自動fallbackはない。

## 暫定INT8

`compat::int8(Shape,Coded,Weight,...)` は既存plain ConvRot codeとrow scaleを読み、必要なX/Wだけhalfへ展開する。回転基底の逆変換はしない。code生成とConvRotそのものは既存側の契約であり、このleafでは再量子化しない。LoRA/INT4/group scale/融合入口は明示拒否する。generic `linear::multiply`への接続は未実施。

K≤1024ごとのhalf入力/FP32部分積をINT64へ変換・合算し、最後に `float(sum) * x_scale * w_scale + BF16_bias` をFP32で評価してBF16 RNEへ丸める。積和・scale・biasの演算順を固定し、scale乗算とbias加算をFMAに融合しない。`-128`を含む1部分和の絶対値上限は2^24、全Kがint最大でもINT64に収まる。ただし上限だけではcuBLASの整数厳密性を証明できないため、実GPU oracleを必須とする。

`int8_bytes` は `2NK + 2CK + 4CN + 8CN + 32MiB`（整列前）。INT64はchunk内だけ保持する。optional `dots` は検証時だけ全Mの整数結果を取得し、そのコピーは性能測定で無効にする。実際の整数合算・変換込み時間を性能モデルへ反映した。Kサイズ探索、独自融合、誤差許容による一括K採用、実モデル品質研究はbacklog。

Phase2C.2のpolicy移行詳細は[数値契約](numeric-contract.md)を参照。旧guard・fixtureはstrictに保持し、warning scalarは毎invocation/graph replayでresetする。
