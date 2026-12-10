# 実 Activation の Attention scaling

Phase 2C.3、2026-12-10 JST。[報告](phase-2c.3-report.md)、[数値契約](numeric-contract.md)、[固定 source](prior-art.md)。対象は公開 Eros の post Norm/RoPE FP32 QKV、L30801/H56/D128。実モデルへの接続と生成品質の判定は行っていない。

## 数学と実行経路を分ける

`A = softmax(s Q Kᵀ + b)`、`O = A V`、`LSE = logsumexp(s Q Kᵀ + b)` とする。V の head 共通 exponent を `ev` とすると、`Vh = half(V 2^-ev)`、`O ≈ 2^ev (A Vh)`。V は softmax の外にあるので、V の exponent は QK tile の選択条件ではない。LSE に V の倍率を掛けてはいけない。

旧実装は Q/K の row scale と V の head scale を一つの invocation flag に OR し、一つでも非zeroなら全headを Q64/K64 semantic leaf へ送っていた。9件中6件はQ/Kの全rowが unscaledで、Vだけが障害だった。残3件も Q/K union は14/16/16headであり、全56headを退避する必要はなかった。

採用した処理は以下のとおり。

1. 全有効keyのV peakと既存power-of-two scaleを保持する。
2. Q-head flags `B*Hq` と K-head flags `B*Hkv` をGPU上で作る。各head内の**全row**のORであり、sampled rowの判定ではない。
3. 既存 full/MHA/no metadata 条件では、対応するQ/K両flagが0のheadだけ Q64/K128 を実行する。他headは既存Q64/K64でrow exponentをscoreごとに戻す。全head unscaledなら従来の4引数full、Q/K mixedなら別のhead-mask fullを使い、semanticとの所有を相補的にする。三つの固定gridでcompactionやhost downloadを加えない。
4. fast leafのFP32出力を既存 `check_output` 内で `ldexp` 復元する。semantic leafは従来どおり自身で復元する。復元後のFP32/BF16 overflowを検査し、最後のfinishが丸め・statusに応じた全出力/LSE poisonを行う。

mixed fullはMHA限定なので、Q/K flagの同じflat `batch*heads+head` を直接参照する。全head unscaledのfullはinvocation summary一つだけを読み、従来カーネルの本体と引数を保持する。semantic/output側の共有predicateは `kv_head = head/(Hq/Hkv)` を使う。GQA、prefix、segments、causal、weights、lengths、emptyの対象は引き続きsemanticである。

追加full output bufferはない。staged Qはhalf pack後に死ぬため、FP32出力として再使用する。fastとsemanticは出力/LSEの一意な所有者になり、診断だけの実行は両方へのstoreを抑止する。

## Strict の診断も保持する

単にVをflagから外すA1には、旧semanticのP-half誤差診断を飛ばす副作用があった。実9件のstrictはprepare中に拒否されるため、その一致だけではこの欠落を検出できない。

最終版はhead flagsの末尾にany-QK/any-Vの二つのinvocation summaryを置く。そのORが旧Q/K/V共通triggerを再現する。旧経路でsemanticへ進んだ入力では、fast-owned headについても旧semanticのP診断とarithmetic overflow検査を行う。その計算はfast出力/LSEを上書きしない。normalは追加診断計算を行わない。summaryは全policyでdispatch/V復元にも使い、診断専用scalarは確保しない。診断時の費用をnormalの高速化へ混ぜない。

回帰例は Q第一channel=`2^-9`、Kの2行=`32,0`、V=`2^14,-2^14`、scale1。他channelは0。変換は正確でQK事前予算も通るが、`exp(-.0625)` のhalf丸めをVが増幅し、旧P診断だけがprecision_lossを立てる。strict64、diagnostic warning64、normal0、normal/diagnostic output・LSE bit-exactを実kernelで確認する。非一定logitも加え、LSEの二重storeをmutationで検出する。

## 全rowの実分布

[A1の分布](benchmarks/phase-2c.3-a1.json)は9captureのhashを旧manifestと照合し、各headのfull peak、row exponent histogram、scaled row/tile数、half非finite・zero loss・direct half subnormal数を保存する。Vのhistogramにはrow別scaleではなくhead共通scaleを使う。

| step/block | Q scaled rows | K scaled rows | Q/K union heads | V peak最大 |
|---|---:|---:|---:|---:|
| 0/0 | 0 | 0 | 0 | 86.627 |
| 0/24 | 0 | 0 | 0 | 104.188 |
| 0/49 | 187933 | 310097 | 14 | 788.311 |
| 3/0 | 0 | 0 | 0 | 53.864 |
| 3/24 | 0 | 0 | 0 | 142.912 |
| 3/49 | 183937 | 309336 | 16 | 943.417 |
| 7/0 | 0 | 0 | 0 | 46.182 |
| 7/24 | 0 | 0 | 0 | 134.284 |
| 7/49 | 180502 | 309671 | 16 | 787.378 |

Q/Kのfull peak最大は326.931/385.015。全9件でprepared/direct halfのoverflowは0だが、微小値のzero lossは0ではない。Q/K/V合計のprepared zero lossは3–20要素/capture。Block49ではprepared18/20/19要素に対しdirect4/3/4要素で、正のscaleが微小項の消失を増やしている。正規範囲で指数を移すだけでは相対仮数精度は増えない。これらの消失と大きいrow/headのrelative errorを区別して保存する。

9件はtrajectory頻度を代表しない。[全8step×50blockの候補統計](benchmarks/phase-2c.3-trajectory.json)を別に採取する。生QKVを400回分保存せず、1024-row chunkのamaxとhead集計だけを保持する。この統計はComfy/Erosの実入力であり、将来のtela W8A16 trajectoryの頻度を保証しない。

## Q/K の代案と採否

| 方式 | 数学・値域 | 精度/速度/容量の判断 |
|---|---|---|
| A1 V分離 | softmax外の線形scale | 最優先で単独測定。V-only6件を高速化。最終版ではhead選択とlegacy診断を加える |
| B head別選択 | Q/K row scaleをそのまま保持し、head内全rowのORで選ぶ | **採用**。追加full tensorなし。14/16headの例外で残42/40headを救う。混合gridの実測を使い、head率に比例した時間とは仮定しない |
| A2 直接half | Q/K peakが`[2^-10,2048]`ならrow scaleを0にする隔離probe | 9件の全headをfast化。最大unscaled absolute dot上界は`128*2048² = 2^29`、今回scaleはFP32(1/√128)。正常範囲のhalf仮数は増えずBlock49のraw誤差も改善しない。一般Request.scaleとの積、legacy診断の同一性を含む新契約は未確立で、production閾値は変更しない |
| A3 head共通Q/K scale | `Qh=Q2^-eq, Kh=K2^-ek, s'=s2^(eq+ek)` | 一つのCTA温度へ吸収可能。ただし全row共通であることが必要。現K row scaleをそのまま温度へ置換するのは誤り。head共通化は小値の消失を増やし得るうえ、今回の仮数誤差を解消しない。Bの有効性とA2の結果からproduction追加は見送る。native A3性能はNot run |
| 限定FP32/高低分割 | Q/K residualを追加し2/3 QK product、または例外head/queryだけFP32 | 精度が必要ならK側を先に検討。全headへの既定適用はしない。後述の容量・演算費と品質判断を先に確定する |

A2は「32を65504へ置き換えた」変更ではない。small/tiny値の既存scaleを残し、real maximum、half変換、FP32 dot上界と測定済み温度を限定した実験である。任意scaleの安全性まで証明した新production契約とはしていない。V scaleも削除しない。現値943以下でも、Pとの積・online accumulator・極小値・極端fixtureの保証を一括して外す根拠にはならない。

weighted keyの`ln(weight)`は、QKの元logitを復元してから加える。K row別scaleは各scoreの復元が必要で、softmax後の補正では代用できない。LSEは自然対数であり、full leaf内部のexp2表現からは`max*ln2 + ln(sum)`へ戻す。head共通Q/K scaleの温度を先にfloatで乗算してoverflowさせる案は採らない。

## Block49 の精度を分けて考える

独立FP64のQのみ/Kのみ/Vのみ/全組合せを、native scratchから取得した実half/exponentで作る。[精度分解](benchmarks/phase-2c.3-precision.json)では、Block49のhead最大relative L2はKのみ1.708/3.299/2.048%、Qのみ0.0574/0.0378/0.0586%、Vのみ約0.021%。QK全体で1.712/3.302/2.017%となる。Pだけをnormalized probabilityからhalf化した別probeは最大約0.0184%。これはnativeのonline unnormalized-Pと同じ計算とは称さない。

prepared LSEの最大差は0.008574/0.011804/0.010851。相対最大は約4.1e-6以下だが、head内最大ULP差は約48/49/50であり「1ULP程度」とは言えない。worst row、最大scoreの順位、top2 gap、softmax concentration、FP32 SIMT QKとscore castだけの差を保存する。実Sm70 QK accumulatorの限定probeは[QK証拠](benchmarks/phase-2c.3-qk.json)に分ける。異なるaccumulation順序のSIMT結果をnative HMMAのbit-exact代用にしない。

実MMA probeはexact dyadic partial tile40/40でbit-exactを確認した。Block49ではMMA scoreからのFP64 LSEが最大誤差をほぼ再現し、QK後の残差最大は0.000242/0.000442/0.000482、全headで約2ULP以内だった。worst rowのnative差はほぼQKだけで説明できる。fast側の残差にはlog2 scale/base変換も含め、内部rounding modeの断定や全有限入力の保証を行わない。

現compatのLSEにnn/model consumerはない。上流Denseの出力APIもLSEを返さない。一方、このcomponentの自然対数LSE API、weights/empty/mergeの意味論は保持する。consumerがまだないことを理由に旧独自LSE不合格を合格へ書き換えない。

本家Denseのper-head Sage error＋BF16 output floorという式に合わせた独立数学比較を、測定前に固定した二つのtierで調べる。一方はnative/参照とも同じ明示BF16・centered K入力、もう一方は元FP32入力に対するSage量子化アルゴリズムの数学的外挿である。Sage実kernel、公式fixture、row/LSE基準と区別する。[数値契約](numeric-contract.md)に式・dtype・省いた丸め・承認状態を記載する。

## メモリと精度改善の費用

L30801/H56/D128でnormal scratchは3,988,238,080bytes（3.714336GiB）。normal/strict/diagnosticとも旧版比+256bytes（このH56 shape）。head flagsとsummaryのpayload456bytesは512bytesへalignされる。一般shapeの増分はcarveで計算し、常にこの値とはしない。Q再利用による約0.82248GiB削減とFP32直接出力を保持し、execute中のallocator増分は0。診断時の旧semantic追加走査だけに時間を使い、normalへ高精度用の全tensorコピーを追加しない。

高低分割は`x = x_hi + 2^-11 x_lo`等とし、3 productなら`Qhi Khi + 2^-11(Qlo Khi + Qhi Klo)`を計算してlow×lowを落とす。1側residualで+0.41124GiB、Q/K両側で+0.82248GiB。例えば16/56headに限定できれば両側約0.2350GiBだが、compaction/graph reserve/元FP32 lifetimeは別に必要となる。QKが3回でもPVは1回なので理論仕事率は通常のQK+PVの約2倍、実時間は未測定であり、この係数を実測として加算しない。

同一実入力のFP32 SDPAは約3.05秒/回で、元の出力基準を満たす比較基準だが、LSEを公開しない。常時全FP32 fallback、常時residual、追加full outputは採用しない。通常精度の内容を独立に記録し、本家の必須基準・実モデルの品質に必要な限定改善だけを追加する方針を推奨する。
