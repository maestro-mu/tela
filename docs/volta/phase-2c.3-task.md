# Phase 2C.3 作業依頼書 — 実Activation向け高速Attentionの確立

承認日: 2026-12-10 JST
対象: maestro-mu/tela / feature/volta-sm70
前提: [Phase 2C.2報告](phase-2c.2-report.md)、[数値契約](numeric-contract.md)、[Attention契約](dense-attention-interface.md)、[Phase 2B改](phase-2b-rework-report.md)、[メモリ・性能](memory-performance.md)、[Prior Art](prior-art.md)。

## 1. 目的・承認範囲

実Activationで高速Attentionが使用されない問題は今回の最大の性能課題である。Phase 2C.3で回避策を十分に調査・比較し、実用的な高速経路を確立する。既存W8A16 production、normal/strict/diagnostic、FP32状態、Q再利用、メモリと性能の同時最適化を維持する。短L専用最適化、全面model統合、Spark、upstream PRは範囲外。

本家メンテナーの明示条件と既存upstream oracleを厳守する。我々独自の閾値は実測・品質に基づく見直しを許容する。今回の数値問題を隠さず、過度な厳密性のためだけに高速化を放棄しない。全有限入力のFP64級精度保証は要求しない。最終動画・音声品質はPhase 3の必須gateとする。

## 2. 実測から分かったこと（出発点）

Phase 2C.2の実全56head、L30801、step0/3/7×block0/24/49 captureはnormalで9/9有限出力、既存raw/ prepared LSE基準は6/9。全9件でscaled semantic Q64/K64を選択した。合成unscaled Q64/K128 558.732msに対し実semantic中央値1898.080ms、FP32 SDPA約3030ms（同L、入力条件は区別）。

phase-2c.2-attention.jsonのnormal.headsのq_exponent/k_exponent（各headの最小・最大）、v_exponentを集計した結果:

| step/block | Q非zero head数 | K非zero head数 | V非zero head数 |
|---|---:|---:|---:|
| 0/0 | 0 | 0 | 6 |
| 0/24 | 0 | 0 | 56 |
| 0/49 | 10 | 14 | 56 |
| 3/0 | 0 | 0 | 6 |
| 3/24 | 0 | 0 | 56 |
| 3/49 | 10 | 16 | 56 |
| 7/0 | 0 | 0 | 3 |
| 7/24 | 0 | 0 | 56 |
| 7/49 | 10 | 16 | 56 |

6/9はVだけが原因。残3件もQ/Kの非zero exponentは一部head。V最大peakは各capture最大46.18〜943.42程度でhalf最大65504より十分小さいが、累積・Pとの積・極小値・精度も検証してからscale不要と判断する。現exponentはpeak>32または0<peak<2^-10で設定、Q/K/V共通scaled flagで全headをsemanticへ送る。これは我々独自の実装である。上記は9件の代表captureの観察であり、400回全trajectoryの頻度ではない。

目標は高速経路を実入力に取り戻すこと。従来標準511.890sにsemantic100%の費用だけを当てると1047.629s。600sとの差88.110s、400回で約220ms/回の余裕（他費用一定という仮定）。既存semantic頻度16.45%程度が600s境界だが、head単位mixではこのinvocation比率をそのまま適用しない。平均実測時間・選択頻度で再計算する。

## 3. Prior Art First — 回避策を先に調査する

開始時・採用判断時に公開sourceと固定SHAを確認し、prior-art.mdに具体的な実コードのfile:line、数値契約、HW制約、license、採否を記録する。先行実装を単なる文献紹介で終わらせず、同じ実QKVで比較可能なものは隔離実行する。

- tlsneo/tela-v100のVolta prepare、V head共通scale、Q/K Norm→half、WMMA online softmax、FP32出力。実QKVでの速度・誤差・LSEを測る。既存別clone利用、権利未確認のcopy禁止。
- 1Cat H3 Sm70 Q64/K128のdefault_fmha.h/fmha.h/prefetch_mma.h、CUTLASSのepilogue・head indexing・QK scale、FP32 accumulatorとP half変換。必要な最小変更でscaled V、head単位scale、head選択を扱えるか。
- PyTorch Sm70 CUTLASS efficient SDPA（half/float）、CUTLASS standalone FMHA、関連FA2/Volta実装、llama.cpp Volta、上流tela Dense/Sage/Flash。入力値域の対策、softmax温度、scale/biasの配置、FP32 QK/PVの費用、精度と性能の実証を調べる。新しい有力候補があれば限定probe。
- BF16/FP32値をFP16 Tensor Coreで扱う既存研究・実装（high/low split、FP16x2/x3、block scaling等）。精度向上が必要な場合の候補とし、Voltaで使えるISAと実際のMMA回数・memory traffic・ライセンスを確認する。
- upstreamの同一activation golden（Sage error＋BF16 output floor等）と実際の量子化方式を調査。利用可能な同一QKVに対する上流相当の独立数学参照、または合法な実kernel結果を比較。別checkpoint、別dtype、別maskの値を同条件と呼ばない。V100で実行不能なAmpere以降のnative kernelを無理に実装しない。上流公式fixtureで未実施のものは残gate。

固定版1Cat/CUTLASSの既存notice・clean root検査を維持。外部sourceを無断転載せず、native本体にTorch/ATenを追加しない。比較候補が実行不能なら理由と最小再現を残す。特にtlsneoは過去合成実測だけで今回の採否を決めない。

## 4. 回避策の優先順 — 一段ずつ評価

### A. 原因分離・最小変更（最優先）

既存9captureをhash照合して再利用。各headのQ/K/V peak、exponent min/max/histogram、half overflow/underflow、値域・誤差分布、Q/K nonzero headのunion、同一head内row/tile分布を取得する。sampled rowのpeakと全rowのpeakを混同しない。Vだけ、Qだけ、Kだけ、複合を分け、dispatchと実時間を確認する。

A1: **V scaleをfast dispatchから分離**。head共通V'=V/2^e、out=2^e*(softmax(scale*QK^T)V')。LSEはV scaleに依存しない。Q/K unscaled、既存full/MHA/no metadata条件ではV exponentが非zeroでも高速Q64/K128へ。FP32出力epilogueまたは既存finishで復元し、追加full output bufferは作らない。GQAではKV head mappingを保持。全有効keyのV peakを確定する既存契約、同一head共通scale、FP32 overflow検査、BF16出力丸め、strict診断を保持する。Vのみの6件を最初の実用gateとする。

A2: **不要なQ/K/V scaleを見直す**。通常実入力の値域を基に、halfに安全に収まる値は直接変換する候補、適切なpower-of-two scale範囲を比較する。32という閾値を根拠なく65504へ変更するだけで済ませない。normalized halfの最大値、subnormal/FTZ挙動、変換誤差、TC QK accumulation、PV/softmax rescale、最終FP32復元をoracleで確認。halfは指数をずらしても通常の正規範囲の相対仮数精度が増えるわけではない。値域対策と仮数精度対策を区別する。極端値fixtureのhard failureを守り、旧strictを同一契約で再現する。

A3: **Q/K head共通scaleとlogit scaleへの吸収**。Q'=Q/2^eq、K'=K/2^ekならsoftmax前のscale'=scale*2^(eq+ek)。各head内でeq/ekが共通である場合に限る。LSEは元logitの自然対数で復元、weighted keyのln(weight)はlogit復元後に加える。row別exponentのKを単一logit scaleに置き換えない。Q row別scaleは必要ならquery単位softmax前に適用する候補を評価。K row別scaleは各scoreでの復元が必要で、softmax後の補正で代用できない。scale乗算の中間overflow/underflow、exp2内部表現と自然対数を検査。head共通scaleによる極小値消失・精度も比較する。

### B. Head/Tileごとの高速・高精度経路分離

Aで全headを高速化できなければ、GPU上のhead単位（必要ならquery tile単位）admission/dispatchを検討。全tensor共通flagによる全headの低速化を避ける。固定graphでのdevice flag、compacted head list、head mask付きgrid、複数leafのlaunch費用を比較し、head出力/LSEの重複書込みや未書込みを防ぐ。GQA shared KVのmapping、prefix/segment/causal/weights/padding/emptyの意味論を壊さない。通常H3 full fast pathに不要なsemantic処理を持ち込まない。

全head×全Kを同一inputで計算し、fast/semantic混合の実時間を測る。head割合に単純比例するとは仮定しない（CTA occupancy、load balance、launch、packを計測）。全headがscale不要な場合の既存fast性能を維持。通常範囲と例外範囲のselectが正しいことをmutation/graph試験する。

### C. Block49の精度問題（A/Bと並行して原因分離）

Phase 2C.2でraw max head 1.714/3.304/1.994%、max row 7.935/8.085/12.880%、prepared出力max headは0.066%以下、prepared LSEは43head/438rowで不合格、max abs約0.011804。別BF16 QKV比較tierはhead504/504、row11件/8head不合格。これらの旧不合格は保存する。

- Qのみ/Kのみ/Vのみのhalf化と組合せ、P half化、FP32 QK accumulation、max/subtract/exp/online merge、LSE復元の誤差を独立FP64で分解。worst rows/headを対応付け、logit差、softmax concentration、score順位・最大値近傍の変化、output誤差とLSE誤差の関連を調べる。
- LSEは絶対値・相対値・ULP、FP32 accumulatorの丸め/順序、実際のconsumer（merge/cache等）を調査する。単に独自の厳格なLSE閾値を超えたことと、数値バグ/機能上の問題を区別。誤ったlog base/scale/mergeを放置しない。LSEがfull pathの最終出力に使われない場合もAPI契約は保持。
- upstream相当INT8/Sage/BF16、tlsneo/SDPA半精度の同QKV誤差を比較。必要に応じ上流の量子化方式/基準に即した新しい独自の比較tierを実験前に固定する。既存0.4%/LSE等の独自barが本家必須ではないことを明示し、旧結果の上書きは禁止。
- 精度上の改善が実際に必要なら限定head/queryのFP32 QK、half高低分割（Q/K residualを使う2/3 MMA等）、Q/Kの一方だけ高精度、tile scale等を比較する。高低分割ではcross termを落とす場合の誤差、FP32 accumulatorとP/Vの契約を独立に評価する。N² score allocation禁止。全Attention FP32退避は最後の候補。過剰な精度保証のため全入力に2〜3倍のMMAを課すことを既定にしない。
- 本家相当精度比較が妥当で、残る失敗が我々独自のbarのみの場合、誤差の内容・実測・後段影響・生成品質gateを明示し、実モデル統合後の品質判定まで保留する案も提示する。勝手に数値合格と書き換えない。正式なbar変更/保留は依頼者の承認事項。既知の計算破綻や本家の必須基準の不合格は保留扱いにしない。

## 5. 比較実験・性能gate

同一実QKVの9captureを基本とし、既存strict/normal/diagnostic、旧semantic、1Cat高速候補、tlsneo、PyTorch half/FP32 SDPA、必要な高精度候補を比較。PyTorch functional SDPAなどLSE非公開の場合はLSEを測定不能とする。既存合成unscaledを実入力との速度比較の唯一の基準にしない。

1. まずA1のみの実装・計測。A2/A3は別variant。B/Cも段階的に測定して原因と利益を分離し、改善の重複計上を避ける。
2. 旧9件すべてのnative全出力finite scan、従来20,169 query/head rows×全keyの独立FP64 raw/prepared reference、worst rowsの追加診断を行う。scaleを変えた候補は実half/exponentに合わせたprepared referenceを作る。
3. 実全長・全headのkernel-onlyと全invocation（transform、pack、range、dispatch、output scale/cast、LSE、finish、必要なfallback）を測る。中央値・分散、warmup、反復、交互実行順、clock/ECC、scratch/actual allocator peakを記録。A/Bの共通アドレス比較を必要に応じ実施。
4. 可能な範囲で公開fixtureの全50block×8stepのQ/K/V値域/scale/選択候補統計を、巨大captureを保存せず採取する。代表9件を400回の頻度にそのまま外挿しない。追加step/blockの実QKVは少数の層別sampleを選ぶ。全trajectory統計の費用が過大なら範囲と理由を示す。
5. 日常4L＋highの合成回帰、実L30801、可能な代表追加実shapeについて性能・容量を比較。600s目標に対する寄与を示す。まず実scaled V-onlyの6件でfast Q64/K128に近い性能を狙う。558.732msは既測leaf参考、同入力のnative A/Bを最終根拠とする。block49を含む実測加重平均と感度で600s・Comfy比2倍の見込みを提示。無条件の511.890秒予測を復活させない。
6. 既存短L非最適化を維持。未測定のSpark効果や過去に退役した1.2/1.3係数を加算しない。性能目標を達成できない場合、最も有効な残策と根拠を提示して判断を求める。

## 6. メモリ・安全性・統合契約

Memory–Performance Co-optimizationを必須とする。Q再利用とFP32 output直接書込みを保持し、V scale復元を既存finishに融合できるか検討。high/low補正やhead分類用scratch、raw FP32 Q/K/Vのlifetime延長、fallback用出力、graph reserveを計上する。常時full FP32コピー/全head fallbackを安易に追加しない。追加/削減GiBと追加/削減秒を同時に報告。安全margin0.5/1/2GiB感度、常駐blocks、offload/overlap未測定事項を残す。

caller-owned scratch/status/stream、measure/execute共通carve、非同期lease、graph binding、source/version、hot allocation/host sync/downloadなし、N² score禁止。GPU側のhead選択をgraph replayで更新できること、全出力/LSEの一意な所有、poisonからの正しい上書きを確認する。hard failureはnormalでもfatal、strict/diagnosticの旧fixture・warning契約を保持する。scaleが必要なのにfast側で無視するmutation、V scale復元漏れ、wrong head mapping、QK logit scale復元漏れ、LSE base/scale、head選択漏れ/二重書き込み、failure→success→failureを検査。

既存CPU54、Volta CTest5、Python75、mutation32を出発点とし、追加oracle、memcheck/racecheck/synccheck、ASan/UBSan/LSan、sm70 SASS/spill、modern build、memory profileを適用scopeで実施。modern既存spillと新規退行を区別。全model graph/dual GPU canonical/Windowsは未実施なら残gate。

## 7. 完了判定・成果物

| Gate | 判定条件 |
|---|---|
| P1 prior art | sourceと同一実QKV比較、回避方式の根拠・権利・採否 |
| P2 scale | Q/K/Vの発生箇所と頻度、V-only fast、QK scale候補、head分離の採否 |
| P3 precision | Block49 raw/prepared/LSE原因分離、同上流相当比較、精度改善または明示的保留案 |
| P4 performance | 実入力9件の全invocation、fast維持、実選択頻度/感度、目標までの差 |
| P5 safety/memory | 数値・semantic・graph・mutation・sanitizer・容量、既存回帰 |
| P6 decision | 実測ベースの推奨plan、残問題、2Dへの移行可否 |

成果物:
- docs/volta/phase-2c.3-report.md
- docs/volta/attention-scaling.md（各scaleの数学、値域、実分布、回避策比較、精度/性能/容量、採用/不採用）
- numeric-contract.md、dense-attention-interface.md、prior-art.md、memory-performance.md、performance-model.md、implementation-plan.md、test-plan.md、README.mdの必要な追記。
- 最小production変更と回帰試験、再現script、docs/volta/benchmarks/manifest、phase-2c.3-input.json等の再計算可能なモデル。旧実測・不合格・strict結果は保存する。

Pass/Fail/Blocked/Not runを区別する。全部の改善案を実装する必要はない。先行方式と数学から有望な少数案を優先し、実測で十分な方式を採用する。数値上の重大な残問題や性能不足がある場合は明示して次の判断を求める。Phase 2Dを自動開始しない。

## 8. 環境・Git

mandarin編集、sweet V100-PCIE-32GB、CUDA12.9/GCC14、既存GPU lockと専用build/process。公開固定toy boat/Eros fixture、既存captureをhash照合。再取得は専用環境。既存ComfyUI/llama.cpp/venv/OS/driver/モデルを変更せず、サービス停止、clock固定、RunPod課金、新規大容量モデル取得、私的output/workflow/history/chat/認証情報閲覧は禁止。公開repoへの生tensor/外部source/binary/巨大log転載は禁止。main/upstream merge/rebase/force-push/外部投稿は行わない。

feature/volta-sm70へreview可能な単位でcommit/push。開始・終了SHA、source/model/capture/log hash、再現commands、全試験数・失敗・skipを報告する。

完了報告冒頭に(1)何が高速経路を阻害していたか、(2)採用した回避策と先行比較、(3)実9件の旧新時間・精度・head選択、(4)Block49/LSEの残問題と判断、(5)容量・性能予算、(6)Phase 2Dへの推奨判断を記載する。

以上。
