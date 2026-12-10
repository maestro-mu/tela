# Volta 数値契約 — Phase 2C.2

## Phase 3B.2 — TE/VAE境界（2026-12-11 JST）

[同一入力oracle](benchmarks/phase-3b.2-quality.json) / [報告](phase-3b.2-report.md)。W8A16/W16A16＋FP32 state・現Volta full/semantic Attention・DiT演算順を維持。TEの確定positive91×5120はrelL2.0001254834/cos.99999999257。実stock MiniMaxH3Tokenizerとの91 IDs/native positionsもpure-text arange契約に全一致。新tiny2-layer real TEはW8/W16・QKV/MLP融合・GQA・3-axis RoPEを独立FP64全出力で検査する。prefix無しをprefix対応と称さない。

Videoは固定FP16 storage/activation・FP32 GEMM accumulation、D64 interleaved QKV/partial24RoPE・stock overlap64。modern既定32は維持。同一3A native latentで全141frame PSNR74.13dB/SSIM.9999875、FP32 audio relL2約1.13e-6。clamp前finiteとhalf実overflowをfatalにする。既存Audio /4はDiT exportで一回、既存保存latentに二重適用しない。

これらは新公式barではない。公式VAE/Sage/golden/canonical/dualGPUと新native人間視聴は未完。依頼者が3B.1 toy boatの映像/音声を承認したため旧独自Block49 raw/row/LSE改造は保留維持、全model品質や新nativeへ承認を転用しない。


## Phase 3B.1 — latent差と生成品質の分離（2026-12-11 JST）

[報告](phase-3b.1-report.md)、[全量比較](benchmarks/phase-3b.1-comparison.json)、[実VAE境界](benchmarks/phase-3b.1-boundary.json)。既存全8step最終latentを同一stock ComfyUI VAEへscale1で渡した。audio carry4はexportで除去済み。実process_latent_out/inの保存carried/final roundtripと、同一latentの再decodeがbit一致した。数値合わせのscale/crop/gain調整はない。

frame平均PSNR25.4245dB/SSIM0.912076、PCM relL2 .257426/correlation .979823を差の記述として保存する。異なるDiT出力なので同一latent VAE実装比較のbarを強制せず、latent誤差15.75%/12.16%も品質劣化率に読み替えない。静止画と正常性は確認済み、最終視聴品質はQ6保留。runtime guard、本家必須oracle、旧独自barの承認済み保留と未実施modern/公式fixture gateを変更しない。

## Phase 3A — 同一checkpoint全trajectory（2026-12-11 JST）

[3A報告](phase-3a-report.md)、[実数値](benchmarks/phase-3a-numerics.json)、[入力契約](dit-trajectory.md)を現行状態とする。2Dのcheckpoint混在/reinterpreted residualは今回のgoldenに使用しない。実Erosの同じpositive text、initial latent/noise、exact sigmas/times/row_mod/positionsから50block×8を実行した。取得textのnegative上書きを修復し、positiveを元Comfy refinerへ通して実参照境界とbit-exact確認した。

全step両modalityはfinite、status全0。元A16 gateを変更せず、実head16件・fixed embedding2件の独立FP64全K/全column検査を通過。最大head relL2は1.971e-6未満。実LCMの独立FP64との差はrelL2 3.740e-8未満でerror recurrenceも検査する。巨大finite RMS overflow、nonfinite、modality/sigma/time不整合、pin/cap不足は成功出力にしない。

同一Comfy最終latentとの差はVideo15.754896%/Audio12.158109% relL2で、trajectory一致・品質合格とは認定しない。native W8A16/FP32/BF16 RoPEとComfy activation INT8/FP32 manual castの精度差を局所oracleで区別したが、最終差の原因すべてを解明済みとはしない。旧Block49 raw/row/LSE Failは承認済み保留のまま。bar/公式gateは緩和しない。公式Sage/modern golden、dual sm86/89 canonical、full-model CFG1/2、Windows、decode/品質はNot run。

## Phase 2D — caller 数値契約（2026-12-10 JST）

[統合報告](phase-2d-report.md)、[block証拠](benchmarks/phase-2d-blocks.json)、[短列](benchmarks/phase-2d-sequence.json)。Phase2C.3 の独自 raw/row/LSE 未達は**承認済み保留**。以下の過去の「承認待ち／2D停止」は履歴であり、本節を現行状態とする。本家必須 oracle・semantic・overflow・strict/diagnostic の基準は変更していない。

独立 FP64 block oracle は Norm/AdaNorm→QKV→weighted Q/K Norm→48-pair MatrixRoPE→Attention→out/bias→gate/residual→Norm2→FC1/SwiGLU/FC2→gate/residual を検査する。native 小shapeは全row/column/key、公開実重み L17 は全stage、L30801 は24 query（modality境界を含む）×56head×全30801key、GEMM全K/全column。局所A16基準は従来通り global relL2≤0.002、row≤0.004、cell≤0.002×absdot+1e-6×abs(reference)。Norm bound 5e-6×(1+abs(reference))、gate 4ε×operand sum、MLP composite relL2≤0.004 を実行時に assert する。値がfiniteだけでは合格にしない。

実 Ref2VA 重みと Eros capture は異なるcheckpoint。capture は pre-linear の正規化済み入力で、今回 residual として再解釈した。AdaLN は Ref2VA 実biasを zero curve で使い、position は合成。**実際の同一checkpoint block境界goldenではない**。Block49のAttention→out→残差への誤差とLSE非consumerを記録し、独自未達をPassへ変更しない。局所semantic/数値不合格をこの保留へ混ぜない。`phase2d_model.py` は局所gate失敗・短列失敗・未検証shapeによる上書きを拒否する。

Sage実kernel/modern golden、full-model CFG1/2、canonical生成品質は Not run。旧数学比較504/504を公式fixture合格と読み替えない。これらの残gateと実conditioning/latentの取得は3A/3B承認後に閉じる。

2026-12-10 JST。[依頼書](phase-2c.2-task.md)、[実測・判定](phase-2c.2-report.md)。調査開始の feature HEAD は `969f720`。この台帳は upstream の既存合格条件と、この fork が追加した runtime admission を区別する。Phase 2D の全面接続、全 DiT trajectory、生成品質の合格は含まない。

## 固定 source と更新確認

開始時に公開 Git metadata、PR/Issue、実 source を read-only で照合した。main の merge/rebase、外部投稿は行わない。

| source | 今回確認した revision / 状態 | 比較した実 source |
|---|---|---|
| upstream tela main | `6e629214acb5a4af14f38e0318350225467aea68`、前回から更新なし | `native/tests/l0`、`l1`、oracle headers、`docs/CODING_STYLE.md`、`PERF_ENGINEERING.md`、HOUSE |
| [PR #235](https://github.com/sfumato-ai/tela/pull/235) | open、head `99b976103656b84790ab405c3598e399ec191043`、更新なし | `common/mma.cuh`、`linear/blas_sm75.cu`、BF16 wide-range test、PR本文と全コメント |
| [tlsneo](https://github.com/tlsneo/tela-v100/tree/b61a7fbb425650accaa0a1021a055ed4b0e5dd17) | `feature/ac922-sm70` は `b61a7fbb425650accaa0a1021a055ed4b0e5dd17`、main は `c032807c53bf0157a551e53007405aa0be8c554e`、既知 revision と同じ | A16、FP32 norm、Volta prepare/WMMA と対応テスト |
| [1Cat](https://github.com/1CatAI/1Cat-vLLM/tree/d02a050666497ba88c9c048f656f46ae544fc170) | 使用固定版 `d02a050666497ba88c9c048f656f46ae544fc170`、main `d04898a6d08f47b35424c79612845780c9133550` | H3 `default_fmha.h`、`fmha.h`、`prefetch_mma.h`。使用 H3 subtree の差分は前回確認どおり0 |
| [PyTorch](https://github.com/pytorch/pytorch/tree/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0) | sweet の既存 `2.10.0+cu126`、git `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0` | `mem_eff_attention/kernel_forward.h`、`test/test_transformers.py`。CUTLASS submodule `f88806b1e31dfa579842638740216dd41fc6c588` |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac) | sweet 既存 source `9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac` | `comfy/ldm/minimax/model.py`、`comfy/ldm/modules/attention.py`、`comfy/ops.py`。当該3ファイルの変更なし |

PR #235 の [maintainer 発言](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7560683729)は ROOFLINE_WARLORD subagent と HBM/SOL 報告を要求する。[#71](https://github.com/sfumato-ai/tela/issues/71#issuecomment-7457341218) は最小・保守可能な port と性能確認、[後続コメント](https://github.com/sfumato-ai/tela/issues/71#issuecomment-7481390975)は BIG_CHIEF_UNSLOP を要求する。この会話で新しい数値閾値を指定した maintainer 発言は確認していない。PR作者の ±200000 fixture、RTX2060 の誤差・無劣化・性能報告は作者の証拠であり、V100 への公式閾値や実測値に置き換えない。

## 要求・先行例・独自条件の対応表

`U` は上表 upstream SHA、`T` は tlsneo feature SHA、`C` は1Cat固定SHA、`P` はPyTorch SHA。リンクは固定 tree の実コードを指す。upstream必須はその演算・fixture・dtype に対する既存 test 条件であり、異なる演算の一律 runtime 拒否条件ではない。

| 項目 | 根拠（repo/SHA/file:line） | 適用対象 | upstream必須 / 先行例 / 我々独自 | runtime拒否 / test oracle / 診断 | 今回の扱い |
|---|---|---|---|---|---|
| 独立 Attention oracle の一致 `relL2<=1e-12` | [U:tests/l0/kernels_attn_oracle.cpp:15,33–55][u-oracle] | 保存された FP64/BF16 QKV から host FP64 oracle と torch FP64 golden の一致 | upstream必須 | test oracle 自体の検証 | half kernel の許容誤差ではない。変更なし |
| quantized Dense は各headで `ours<=Sage error+BF16 rounding floor` | [U:tests/l0/kernels_attn_dense.cpp:136–155][u-dense] | D128、実 step0 block0/1/24/49 と long_real/long_noise/sink12。INT8/FP8/PV別の reference arm | upstream必須 | FP64 oracle＋同量子化 reference 比較 | `.001` absolute guard の根拠ではない。該当goldenは残gate、Volta halfとSage量子化を同一扱いしない |
| tile違いの出力 bit一致 | [U:tests/l0/kernels_attn_dense.cpp:124–133][u-dense] | 同quantized Denseの4 warp/stage shapes | upstream必須 | bit-exact regression | 同契約・同演算の決定性を維持。別方式/別dtype間のbit一致要求にしない |
| Flash builtin FP64 bar `max_head_relL2<=.015`、finite | [U:tests/l0/kernels_flash.cpp:348–399][u-flash] | Gaussian、LM GQA/prefix/segments、vision D72、VAE D64、raw norm/RoPEを含む | upstream必須 | FP64 oracle | 既存test保存。bias/stride専用の `<.006` 条件も保存 |
| Flash golden `median/max<=1.10*SDPA_error+1e-6` | [U:tests/l0/kernels_flash.cpp:739–751][u-flash-golden] | golden caseごとのFP32 oracle、同precision SDPA誤差 | upstream必須 | test oracle / baseline比較 | 同等fixture gateをPhase3へ。global `.015` だけでgolden合格としない |
| FP16 Flash `max_head_relL2<=.005`、RMS ratio `.99..1.01` | [U:tests/l0/kernels_flash.cpp:810–870][u-f16] | Gaussian half、D64、RMS/RoPE、261/350等のsegment、multi-CTA | upstream必須 | 独立FP64 QK/softmax/PV | half計算の先行根拠。既存Volta `.004` oracleを緩和する理由に使わない |
| GQA Flash 各成分 `abs<=max(.002,.015*abs(ref))` | [U:tests/l0/kernels_gqa_flash.cu:56–126][u-gqa] | sample query×全key、BF16 GQA/window/causal/softcap、zero empty output | upstream必須 | FP64 oracle | operation固有のbarを保存。Sage専用 `.005` 等と区別 |
| BF16 GEMM `ours<=correct_BF16_floor+group_spread` | [U:tests/l0/kernels_linear_bf16.cu:31–80][u-bf16], [linear_oracle.cuh:14–68][u-linear-oracle] | uniform系、condition/qkv/out/fc1/fc2、M2462/37/1、全K、4行ごと・8列群FP64 dots | upstream必須 | FP64＋BF16 output floor | FP32出力W8A16へBF16 rounding floorをそのまま強制しない。別weight-only oracleを使う |
| INT8 GEMM `ours<=1.02*INT8_floor` | [U:tests/l0/kernels_linear_int8.cpp:27–108][u-int8] | W code Gaussian clamp、scale `.5..1.5e-3`、outlier/zero rows、M1/64/4096、4投影 | upstream必須 | 元activationに対するFP64、ConvRot＋A8 quant＋BF16出力floor | W8A16は同じweight-only exact参照とW8A8実誤差を別々に報告。整数dot一致をhalf方式のbarにしない |
| quantizer code/scale と RNE/seeded誤差 | [U:tests/l0/kernels_linear_int8.cpp:131–185][u-int8-quant], [BF16:112–141][u-bf16-convert] | weight quant/dequant、INT8 `.5/1.0+0.002` step、scale相対`1e-6`、BF16 RNE bits | upstream必須 | test oracle・bit/seed再現 | canonical quantizer・metadata維持。今回のpolicy変更対象外 |
| normは `ours<=1.02*rounding_floor`、row方式変更はbit一致 | [U:tests/l0/kernels_norm.cpp:22–60][u-norm], [同:264–273][u-norm-row] | BF16 norm/mod/gate、outlier40倍、幅/大row/row_mod | upstream必須 | FP64 oracleと同dtype丸め | FP32 NormはFP32/FP64専用barで独立検証、既存BF16 bar変更なし |
| 実activation goldenよりoracleに遠くならない | [U:tests/l1/kernels_linear_int8_golden.cpp:93–106][u-golden-int8], [kernels_norm_golden.cpp:52–56][u-golden-norm] | block別公開spread・dump、weight-only FP64、同量子化golden | upstream必須 | L1 baseline＋oracle | Phase3に残す。同じweightとinputがない場合「合格」としない |
| Graph/eager CFG1/2 bit-exact | [U:tests/l0/model_cuda_graph.cpp:452–490][u-graph] | 同precision・同synthetic DiT eager/captured/replay、後続cache hotswap/gate | upstream必須 | `max_abs_diff==0` / SHA | component graph mutationは追加してもfull model graphの代用合格にしない |
| dual sm86/sm89 canonical PSNR/SSIM・visual | [U:docs/CODING_STYLE.md:162–176][u-style] | precision/attention/quant/LoRA/sampler変更のmerge gate | upstream必須 | same seed生成品質 | 今回full render範囲外・hardware未取得。未実施gateとして保持。共通数値PSNR thresholdの明示はなし |
| VAE出力専用PSNR/SSIM | [U:tests/l1/vae_decode.cpp:379–381][u-vae] | INT8 `(44dB,.995)`、INT8:BF16 `(54dB,.999)`、INT4 `(38dB,.980)` vsFP16 decode | upstream必須 | 復号画像のtest oracle | Attentionの閾値に転用しない。全生成の一律品質barとも称さない |
| power-of-two A16 row scale、FP32 restore | [T:linear/a16.cu:83–145,191–206][t-a16] | FP32/BF16入力、ConvRot等、half TC/FP32状態 | 先行例 | finite peak・scale guard、test oracle | 元half範囲をscaleで避ける設計を保持。通常half丸めの一律`.001` runtime拒否はこの先行にはない |
| A16 sampled FP64 `<.001`（rotation）、`<1e-5`（none） | [T:tests/l0/nn_linear_a16.cu:87–100][t-a16-test] | 合成activation、全K、64 output samples（小shape全量）、prepared source | 先行例 | test oracle | runtime拒否とは分ける。実モデルtrajectoryの品質証明ではない |
| FP32 norm、WMMA online softmax/half P、V scale | [T:norm/f32.cu:59–77][t-norm], [attn/volta_prepare.cu:27–97][t-prepare], [attn/volta.cu:112–144][t-attn] | D64/72/128、V peak/32768、QK FP32 norm→half、FP32 max/sum/acc | 先行例 | range設計、oracleはdense rel`<.003`/LSE`<.002` | 先行normのvariance==0でepsilonを無視する挙動は採用しない。QK half overflowを安全と仮定しない |
| H3 FMHA half operand/P、FP32 accumulation/output state | [C:h3/default_fmha.h:78–85][c-types], [h3/fmha.h:846–880][c-softmax] | Sm70 Q64/K64または128、元API output_t=scalar_t | 先行例 | kernel計算方式 | FP32 native output適応を維持。任意raw FP32の精度保証・runtime oracle閾値は元leafにない |
| CUTLASS SDPA half/FP32 state、max-subtract exp2 | [P:kernel_forward.h:98–105,1182–1317][p-kernel] | mem-efficient Sm70、strided half/float、元output scalar_t | 先行例 | stable softmax、shape/backend検査 | full FP64 runtime guardなし。別source/dtypeのtest誤差をnative精度実測と混同しない |
| PyTorch SDPAの比較基準 | [P:test/test_transformers.py:92–174][p-test], [同:2976–3006][p-test-packed] | highest precision対同precision math reference、packed FP16例`atol=.002,rtol=.01` | 先行例 | reference誤差倍率とabsolute floor、NaN検査 | blanket runtime拒否ではない。dtype/shape/backend依存barをそのまま転用しない |
| Comfy H3 post Norm/RoPE→SDPA | [Comfy:model.py:183–208][comfy-h3], [attention.py:594–635][comfy-attn], [ops.py:58–103][comfy-ops] | 既存公開fixture、FP32 post norm/rope capture、SDPA dispatcher | 先行例 | model dtype/FP32 islands、backend dispatch | 捕捉済みに再norm/RoPEしない。当該Python経路に出力FP64 oracleや`.001` admissionはない。別comfy-kitchen内部kernelの全値域仕様は未確認 |
| Volta component旧bit16/64と数値risk | [fork `7c664aea4e3df380c29a8690080d745747cae446`:prepare.cu:125–199][own-prepare], [leaf.cu:20–73,158–159][own-leaf] | raw/prepared/prefix全量、half変換・conservative bound・P rounding | 我々独自 | runtime拒否、strict診断 | 以下のpolicyでstrictに保存、通常失敗と分離 |
| A16旧range_loss2、half化relative`.001` | [fork `77de96d7c6aba61bc92ba97b1f29a20bfcfa0c58`:a16.cu:75–124,148–163][own-a16] | 全input row、ConvRot後含む全K、snapshot weightとfinish | 我々独自 | runtime拒否 | Attentionと同じ問題の有無を実activationで検査。必要性の実証前に削除・大規模fallbackしない |

## fork独自 guard の来歴と費用

Attention の bit は `1 invalid_metadata`、`2 invalid_weight`、`4 nonfinite_input`、`8 transform_overflow`、`16 conversion_loss`、`32 arithmetic_overflow`、`64 precision_loss`。bit1/2 の device payload 検査と host shape/stride/alias/capacity 拒否は別経路である。mask/padding/unreferenced prefix は有効入力ではなく、合法なempty rowは output0/LSE−Inf。

旧 `narrow` は `half=RNE(value*2^-e)` と `restored=half*2^e` を作り、Vは非finite復元または `abs((restored-value)/value)>2^-10` でbit16。Q/Kはこのrelative判定を無効にし、代わりに行別FP64 norm/errorを保存する。V全有効key/headの最大absolute復元誤差`.001`超はbit64。scale exponentはamaxが32超または`(0,2^-10)`なら`frexp(amax).exp-5`、それ以外0。大値clampはしない。

旧QK guardは `nq=||restored_q||2, eq=||raw_q-restored_q||2`、head内のK最大 `nk=max(||restored_k||2+ek)` と `ek=max(||raw_k-restored_k||2)` を用いる。`gamma=D*2^-24/(1-D*2^-24)`、`bound=(eq*nk+nq*ek+(gamma+2^-22)*nq*nk)*scale`。`bound>.01` または `bound*Vpeak>.05` がbit64。`(nq+eq)*nk*scale>FLT_MAX` の保守的range拒否はbit32だった。これは実dotのoverflowを観測した値とは異なる。

semantic leafはonline rescale込みの `sum(abs(p-RNE_half(p))+p*2^-22)` を追跡する。第2項はsoftmaxのdeltaが有限・非zeroでp>0の場合だけ加える。`probability_error/sum_p*Vpeak>.01` がbit64。通常のhalf P丸めと大Vの組合せでも越える。bit16/64と実出力reference誤差は同じ量ではない。

旧A16はrow peak、`frexp(peak).exp-11` によるpower-of-two scale、ConvRot、half化の際に、非zero項のscale後0化とhalf相対誤差`.001`超・非finite復元を同じrange_loss2へまとめた。row status、snapshot column status、invalid scale、finish overflowをORし該当出力をpoisonする。これも`.001`をupstream共通runtime契約にしたものではない。

旧strictではQ/K各rowのdouble2 norm/error scratchが `16*(B*Lq*Hq+B*Lk*Hkv)` bytes（256-byte carve境界加算）、Q/K全量double reduction、V全量誤差走査、QK head reduction、semantic P error累積を必要とする。host downloadはない。通常経路は品質診断用の全量double作業とbufferを要求せず、実行時間・scratch差は[実測報告](phase-2c.2-report.md)で分離する。診断用captureとFP64参照bufferは検証processだけの寿命であり、productionの常駐モデル予算へ混ぜない。

## Phase 2C.2 の policy

`Request::policy` は `NumericPolicy::{normal,strict,diagnostic}`、既定はnormal。`admission` は従来どおりdevice unsigned。`warnings` は別device unsignedで、diagnosticでは必須、他policyでは任意。mode/addressはplan・graph bindingの一部であり、変更時に再planする。admissionと任意warningsを各invocation/replayでresetし、GPU上でORする。callerは通常の結果待ち境界でadmissionを読み、非zeroなら後段へ渡さず失敗を返す。warningsは成功可否と分けて扱う。

| policy | quality bit16/64 | 異常検出・output poison | 用途 |
|---|---|---|---|
| normal | 保守的quality診断を実行せず、任意warningsは0 | 有効入力/metadata非finite、実half表現overflow、transform/演算/output/LSE overflowをfatal admission。合法mask/empty rowは保持 | 通常のcomponent呼出。任意有限入力の精度保証ではない |
| strict | 従来条件をadmissionへOR | 従来quality拒否・poisonとhard failureを保存 | 旧adversarial/reference fixture、旧0/9拒否の再現 |
| diagnostic | 同じquality条件をwarningsへOR | hard failureだけadmission/poison、quality warningだけでpoisonしない | 実activationの拒否理由と正常出力誤差を同時測定 |

finite raw値からhalf/復元値がInf/NaNになる場合はnormal/diagnosticでもfatal。finiteの小項が丸めで0になること、相殺、P underflow、保守的worst-case bound超過はそれだけで「実演算overflow」と呼ばない。strictのみのrange bound拒否と実dot/復元overflow検出は区別して試験する。fatalとwarningが同時発生した場合もfatalを降格しない。失敗→成功→失敗、graph replay、aliasやcapacity、scaleを含む異常系は[試験計画](test-plan.md)の対象とする。

normalとdiagnosticは同じprepare、QK scale復元、softmax/PV、output precisionを使い、成功時の計算結果bitを変えない。scaled fullはfast unscaled leafへ入れず、既存semantic leafでQK scaleをsoftmax前、共通KV-headのV scaleをPV累積・正規化後のFP32 output時に復元する。constant FP64全量oracle、host sync、大きいN² score workspace、clamp、NaN→0置換は導入しない。

## 実測前に固定する出力 oracle

runtime admissionを分けても、既存Voltaの出力test barは維持する。独立FP64 QK/softmax/PVと、実prepare-halfを復元したFP64参照を分け、入力変換誤差とkernel演算誤差を報告する。raw post Norm/RoPE capturesではtransformをidentityにする。

- raw: 各headおよび各rowで `relL2<=.004`、ゼロ近傍は `max_abs<=1e-6` を代替条件とする。全体absoluteは `.004*max(1,headのVpeak)` 以下、全体relL2も `.004` 以下または全体 `max_abs<=1e-6`。大headが小headの失敗を隠さない。
- prepared: 各row `relL2<=.004 OR max_abs<=1e-6`、absolute `.002*max(1,headのVpeak)` 以下。existing synthetic oracleの `.004` relL2も保存する。
- LSE: rawは `abs_error<=.005+.002*abs(ref)`、preparedは `abs_error<=.0001+2^-20*abs(ref)`。empty rowはLSE−Inf/output0を厳密検査。
- 全native出力のfinite/NaN/Inf、relative L2/max abs/p99、head/row分布、`abs(ref)<.001` のabsolute誤差を記録する。finite全量scanと層別referenceは別coverageとして明示する。

根拠は `7c664aea4e3df380c29a8690080d745747cae446` [component_oracle.h:168–192][own-oracle]。実captureではこれをhead別に適用し、事後の閾値変更で失敗を隠さない。この検査は本モデル・本fixtureの成分受入れであり、upstreamのSage golden、FP16 D64、全生成trajectoryの同一試験を実施したという意味ではない。

## 残る品質・統合 gate

### 追加実験の事前固定 — BF16 QKV比較 tier v1

全56headの追加実captureでは、旧raw `.004` 基準を越えるlate-block出力を観測した。実prepared-halfに対するkernel基準は別判定として保持する。以下はBF16比較を測定する**前**に固定する新しいfork独自のcomponent比較基準であり、旧raw不合格を合格へ書き換えない。`scripts/volta/benchmarks/numeric_comparison.py` の `bf16-qkv-comparison-v1` と、実行前に保存する `.contract.json` に式・source/binary/元report/capture/選択rowのhashを固定する。

`R` はraw FP32 post Norm/RoPE QKVのFP64 QK/softmax/PV、`B` は同QKVをBF16 RNEしてから全演算をFP64で行った結果、`N` は実native output。`B` にPやoutputの追加丸めは入れない。各headの全選択row集合、および各選択rowを独立の群 `G` として、両方を要求する。

- `||N−R||₂ <= max(.004*||R||₂, ||B−R||₂)`、または従来の群全体 `max_abs(N−R)<=1e-6`。
- `||N−R||∞ <= max(.004*max(1,Vpeak_head), ||B−R||∞)`。
- raw LSEの旧bar `.005+.002*abs(R_lse)`、actual prepared-halfに対する既存 `.004/.002/LSE` kernel bar、全native output/LSEのfiniteとfatal admission0は変更しない。

BF16 QKV比較誤差は数学的な誤差floorでも上流公式のVolta閾値でもない。upstream DenseのSage誤差＋BF16 **output** rounding floorという比較原則を参考にした、別の実測tierである。新旧のhead/row/capture合否、raw誤差、BF16比較誤差自身、両誤差の比を併記する。3つのblock49 captureでは既存PyTorch FP32 EFFICIENT_ATTENTIONの全長・全56head outputも同じ選択row×全keyのFP64参照と比較し、時間とallocator peakを測る。この診断経路はproduction fallback、graph/lease対応、全生成品質合格を実装・保証するものではない。

ComfyUI Erosのpost Norm/RoPE captureはtela W8A16 trajectoryそのものではない。実測が正常でも全step/model/seedや動画・音声品質を保証しない。upstreamの利用可能なgolden、full model CUDA Graph CFG1/2、sm86/sm89 canonical A/B PSNR/SSIM・visualは引き続き統合/merge前のgate。最終生成品質はPhase3A/3Bで評価する。特定のcomponent `.004` 合格をこれらの代替にしない。

実activationの通常policy出力が不良であれば、その成分をadmitしただけで合格にしない。限定fallbackを測定した場合だけ追加GiB・時間・適用率を予算へ反映し、未実装fallbackの成功を仮定しない。通常入力の精度が満たされる場合、本フェーズで全Attention FP32化を実装することは完了条件ではない。

[u-oracle]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_attn_oracle.cpp#L15
[u-dense]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_attn_dense.cpp#L136
[u-flash]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_flash.cpp#L348
[u-flash-golden]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_flash.cpp#L739
[u-f16]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_flash.cpp#L810
[u-gqa]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_gqa_flash.cu#L56
[u-bf16]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_linear_bf16.cu#L31
[u-linear-oracle]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/linear_oracle.cuh#L14
[u-int8]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_linear_int8.cpp#L27
[u-int8-quant]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_linear_int8.cpp#L131
[u-bf16-convert]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_linear_bf16.cu#L112
[u-norm]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_norm.cpp#L22
[u-norm-row]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/kernels_norm.cpp#L264
[u-golden-int8]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l1/kernels_linear_int8_golden.cpp#L93
[u-golden-norm]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l1/kernels_norm_golden.cpp#L52
[u-graph]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l0/model_cuda_graph.cpp#L452
[u-style]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/docs/CODING_STYLE.md#L162
[u-vae]: https://github.com/sfumato-ai/tela/blob/6e629214acb5a4af14f38e0318350225467aea68/native/tests/l1/vae_decode.cpp#L379
[t-a16]: https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/src/kernels/linear/a16.cu#L83
[t-a16-test]: https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/tests/l0/nn_linear_a16.cu#L87
[t-norm]: https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/src/kernels/norm/f32.cu#L59
[t-prepare]: https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/src/kernels/attn/volta_prepare.cu#L27
[t-attn]: https://github.com/tlsneo/tela-v100/blob/b61a7fbb425650accaa0a1021a055ed4b0e5dd17/native/src/kernels/attn/volta.cu#L112
[c-types]: https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/default_fmha.h#L78
[c-softmax]: https://github.com/1CatAI/1Cat-vLLM/blob/d02a050666497ba88c9c048f656f46ae544fc170/flash-attention-v100/kernel/h3/fmha.h#L846
[p-kernel]: https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h#L98
[p-test]: https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/test/test_transformers.py#L92
[p-test-packed]: https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/test/test_transformers.py#L2976
[comfy-h3]: https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/ldm/minimax/model.py#L183
[comfy-attn]: https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/ldm/modules/attention.py#L594
[comfy-ops]: https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy/ops.py#L58
[own-prepare]: https://github.com/maestro-mu/tela/blob/7c664aea4e3df380c29a8690080d745747cae446/native/src/kernels/attn/compat/prepare.cu#L125
[own-leaf]: https://github.com/maestro-mu/tela/blob/7c664aea4e3df380c29a8690080d745747cae446/native/src/kernels/attn/compat/leaf.cu#L20
[own-a16]: https://github.com/maestro-mu/tela/blob/77de96d7c6aba61bc92ba97b1f29a20bfcfa0c58/native/src/kernels/linear/compat/a16.cu#L75
[own-oracle]: https://github.com/maestro-mu/tela/blob/7c664aea4e3df380c29a8690080d745747cae446/native/tests/volta/component_oracle.h#L168

## A16の実証された過剰拒否と限定分離

旧production A16は追加採取のstep7/block49 FC1、FP32入力のtext row34をbit2で拒否し、28,672出力をNaNにした。入力amax93.0307、scale16、入力は全finite。実際のnative packed-half・weight snapshotを使った診断ではhalf非finite/zero lossはいずれも0、同じGEMM＋finishの出力は有限で、当該rowの独立FP64 relative L2は0.000236042、旧per-cell boundにも合格した。診断経路はproduction fallbackとして実装・採用していない。[報告](phase-2c.2-report.md)に旧strict失敗と新policy結果を併記する。

この実証に基づき、`a16::Plan`にも共有enumの`NumericPolicy policy`（既定normal）と任意device `warnings`を追加した。diagnosticではwarning pointer必須。prepared snapshotのrow/column bit2はquality記録として保持し、strictでは従来どおりstatus/poison、diagnosticではwarnings、normalでは拒否しない。normalのactivation packはquality判定を省く。真のpack非finiteはoverflow8へ区別し、最終FP32/BF16 outputの非finiteはquality warningがあっても必ずfatalとする。nonfinite1/invalid_scale4/overflow8などはbitwise ORなので同時発生し得る。未知bitをqualityとして無視しない。

shape/alias/capacity/source version/generation/device/stream、weight metadataの検証、caller-owned snapshot、same-stream lifetime、FP32 product/output直接書込みとscratchサイズは維持する。warningsは各invocation/graph replayでresetする。新しいPlan policy/warningsを将来caller graph keyへ含める。通常計算のoperand/output bitsは診断の有無で変えない。

## Phase 2C.3 — scaling と比較 tier

V scaleをfast admissionから分離し、Q/Kの全rowをhead単位に分類する。Q/K row exponent、極端入力のhard failure、FP32/BF16丸め・overflow・poisonを保持する。head flagはprecision合格を示すものではない。

strict/diagnosticには旧Q/K/V共通scale ORを診断専用に残す。fast headのoutput/LSEはfull leafだけが所有し、追加semantic走査は旧P-half診断とhard checkだけを行う。normalはこの走査をしない。exact変換fixture（Q=`2^-9`、K=`32,0`、V=`2^14,-2^14`、scale1）でstrict64/diagnostic warning64を維持し、二重storeをmutationで検出する。

旧 `.004` head/row、raw/prepared absolute、prepared LSE `1e-4+2^-20*abs(ref)`、Phase2C.2 BF16-QKV v1は変更しない。旧不合格を新比較で上書きしない。

上流Denseの式は`native/tests/l0/kernels_attn_dense.cpp:136–151`の `relL2(N_BF16,R_FP64) <= relL2(Sage_BF16,R_FP64) + relL2(BF16(FP32(R_FP64)),R_FP64)`、**per-head**である。row/LSE閾値をこの式に含めない。公式capture `native/tools/capture/attn_goldens.py:192–204`はBF16・centered K・Q128/K64 INT8・smooth_k=Falseを使う。参照SHA`6e629214...`から判断時の`4de9be300...`まで、このコードに差分はない。

追加実験はそれぞれ実行前にcontract JSONへ固定する。

| tier | 入力/参照/比較 | 意味と制限 |
|---|---|---|
| `same-bf16-centred-qkv-sage-math-v1` | nativeとFP64参照の双方へ`BF16(rawQ), BF16(BF16(rawK)-mean_fp32(BF16(rawK))), BF16(rawV)`。SageのQ128/K64 block量子化、Q温度/log2e、sign-half-away roundingを独立実装し、FP64 softmax/PV、half V、BF16 outputで比較 | 同じBF16入力で上流と同じper-head式を使う**fork独自数学比較**。実SageのP-half、tilewise half PV、online FP32丸めを省く。元FP32 nativeの精度合格とはしない |
| `raw-fp32-sage-algorithm-v1` | 元FP32 captureをnative/FP64参照へそのまま渡す。centerせず同じINT8 block algorithmを数学的に外挿。native/baselineをBF16出力へ丸め、同じper-head式で比較 | Sage APIはFP32を受け付けない。合法な実kernel結果ではなく元FP32精度の比較診断。公式合格・旧row/LSE barの変更/保留を承認するものではない |

実Sage kernelと公式fixtureは未実施。sm70にnative INT8 TCがなく、modern kernelを無理に移植しない。[precision](benchmarks/phase-2c.3-precision.json)、[raw tier](benchmarks/phase-2c.3-raw-tier.json)に入力・式・省略・contract hashを保存する。

LSEの約48–50ULP差とoutput誤差を別に記録する。自然対数、元logit、weighted bias、emptyの意味論を維持する。compat LSEには現nn/model consumerがなく、上流Dense出力barにもLSE条件はないが、旧prepared LSEを合格にしない。正式な独自bar変更/保留は依頼者の承認事項で、[報告](phase-2c.3-report.md)は保留**案**を提示する。Phase3の動画/音声品質gateは必須のまま。
