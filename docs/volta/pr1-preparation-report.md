# PR1準備報告 — Native SM70 Dense T2VA

2026-12-11 JST。提出候補・英語本文・検証資料・視聴素材を準備した。
**レビュー開始を判断できる提出パッケージであり、merge-readyではない。**
本家へのPR投稿、コメント、CLA署名、公開メディアuploadは実施していない。

PR title案: `Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference`

## ブランチと差分

| 項目 | 固定値 |
|---|---|
| 作業開始時に確認した最新upstream | `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` |
| 提出候補 `pr/volta-sm70-t2va` | `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3` |
| 保存点 `feature/volta-sm70` | `38a2566ca4577f383fe3019eaaa85592d1e5df2f`、変更なし |
| `feature/volta-ref2va` | 同じ保存点、変更・開発開始なし |
| 準備ブランチ開始点 | `feature/volta-t2va-pr` / `8324b5460d144141c42f51b24373baea581b2c11` |
| 提出候補の差分 | 106 files、+8,943/-816、4 commits |

準備ブランチの最終SHAは自己参照になるため本文には埋め込まず、push後の
remote照合結果と最終応答、local `work/volta/pr1/git-result.json` に記録する。
[ブランチ対応表](pr1-branch-map.md)、[全ファイル対応表](pr1-results/source-map.json)、
[コミット一覧](pr1-results/commits.json)を参照。

元開発差分はローカルGitで全取得した462 files、+220,148/-856。
GitHub compare APIのファイル上限には依存していない。全log/stat/numstat/
name-statusは `work/volta/pr1/original-*` に保持した。候補にはproduction依存
closure、関連テスト、最小英語docs/notice/CC0 fixtureを移植し、内部docs/volta、
大量のbenchmark JSON、個人workflow/.vscode、raw log、tensor、動画、重み、
binaryを含めていない。60ファイルは保存版とblobが完全一致する。

候補は固定upstreamから専用worktreeで作成した。保存・Ref2VAブランチへ
upstreamをmerge/rebaseしていない。未公開の移植・修正をローカルで3論理
コミットにまとめ、その後test fixtureだけの修正1コミットを追加した。
既存remoteの履歴を書き換えていない。

最終照合では上流が `d8f1785f81b0cfaa34056107552168c5566c66bc` へ2コミット
進んでいた（preset replay修正、latent upscaler/SelfLift）。依頼書の「開始時に
再確認して固定」に従い、今回の候補・実測baseは33e2ec1を保持する。
read-only `git merge-tree` では `native/src/models/h3/options.h` と
`pipeline.cpp` の2か所が競合する。新API/exportとoption admissionを含めた
base更新・再検証はmerge前の追加残ゲートであり、新上流を検証済みとはしない。
保存・Ref2VAブランチを追従mergeすることもない。
なお中間のb96b9b5は固定baseとtreeが完全一致し、net code差分はd8のみ。
既存のpreset replay/dedup修正はすでに保持しており、二重移植しない。

## 上流要求と先行実装

実際に現行CONTRIBUTING、AGENTS、CODING_STYLE、PERF_ENGINEERING、
PR template、CLA、LICENSE、THIRD_PARTY_NOTICES、House、canonical scenes、
READMEのbuild節を確認した。独立BUILD文書はこの版には存在しない。
固定版のblob/SHA256は[requirements.json](pr1-results/requirements.json)。
**CONTRIBUTINGはDraftでも適用pre-PRゲートを免除していない。**

[issue #71](https://github.com/sfumato-ai/tela/issues/71)はclosed。
[SM75 PR #235](https://github.com/sfumato-ai/tela/pull/235)はopenで、メンテナーは
最小のisolated legacy backend、Unslop監査、HBM/SOL実測、sm86/sm89検証を
要求している。今回もlegacy専用source closureを採用するが、SM75実装を
流用したと称さない。tlsneo SM70 fork、1Cat現行mainと固定production版を
確認し、tlsneoのsource-available実装は転載していない。検索結果、各revisionと
制約は[upstream.json](pr1-results/upstream.json)。検索で見つからないことを
競合不存在の証明とはしていない。外部への問い合わせ・コメントは行っていない。

## 移植とコード監査

共有owner抽出、SM70実装・回帰、docs/notices、最終test fixture修正の4コミットとした。
移植時の上流変更（tokenizer load分割、audio conv1d所有先など）を現行callerに
合わせ、modernの既存parser/registry/精度選択を保持した。
通常engine/CLI/ABI v5とメモリownerを共有し、SM70固有のFP32 state、A16 GEMM、
Dense attention、trajectory、TE、FP16 video decoderを別closureに置いた。
modernとSM70の混在fatbinは拒否する。Ref2VA等の追加機能は実装していない。

監査により退役direct-leaf/probe等1,087行を除去し、以下を修正した。

- FP32 normのbyte overflow、read/write/status/metadata overlapをCPUで事前拒否。
- 大きなFP16 decoder geometryをTE開始前に拒否。8192/16384 squareの回帰で
  encode eventが発生しないことを確認する。
- 未対応の明示qkv chunk、swiglu quant offを黙って無視せず実C APIで拒否。
- ModelSpecのspatial multiple/image support、installed library aliasと依存license。
- modernのvectorized AdaLNを保持し、丸め選択をhostのtemplate dispatchに限定。
- racecheck対象6 binaryの欠落をエラーにする。従来の不完全suiteのfalse greenを
  再現し、新しいshell回帰で検出する。

Simplicity、Maintainability、Extensibilityを並列で実施し、BIG_CHIEF_UNSLOPで
106ファイル全体を確認した。具体的source指摘は修正済み。現行の監査本文は
[audits](pr1-results/audits/unslop.md)に保持した。source上の承認と、未実施hardware
ゲートによるmerge REQUEST_CHANGESは別判定である。

実測build時のsource `f0a96dd0db002b396234f011c3c82c7bb6d3484a` と最終候補は
production・modern CPU test・`scripts/` が完全一致することをGitと独立監査で
検証した。nativeの差はSM70 component fixtureの出力確保範囲1行だけで、
このGPU testは再build・再検証した。他の内容差はREADMEリンクと依存取得の説明。
full inference binaryは変わらず、別revisionの実測を無根拠に流用していない。

追加initcheckでは初回526,792件の未初期化DtoHアクセスを検出した。
テストがlogical outputの3倍を確保し、未使用の末尾までdownloadしていた。
出力layoutはtightな2種類だけと全callerを確認し、`55bb9b5` で確保を正しい
extentへ絞った。logical outputをゼロ埋めしてmissing writeを隠す修正ではない。
初回Failと修正後のsanitizer/mutation再検証を双方保持する。

## 実行済み検証

最終の機械可読結果、構成ごとのsanitizer/mutation数、raw logのhashは
[verification.json](pr1-results/verification.json)、英語添付用の数値表は
[pr1-evidence-en.md](pr1-evidence-en.md)にまとめた。

| 項目 | 今回の結果 |
|---|---|
| 独立modern Release build | base/headともCUDA12.9/GCC14、sm86/89/120 fatbin成功 |
| CPU Release | base 66/66、head 67/67、skip 0 |
| SM70 fresh Release | build/install/CLI/shared成功、CTest 8/8、skip 0 |
| ABI | C ABI v5、20 exports・4 public struct size一致、libtela alias確認 |
| strict style/perf | base/headとも0 issues |
| SM70 spills | hot 0、既存allowlisted cold 1、198 entries、Pass |
| modern spills | **base/headともFail**。hot 17/cold 18の全record一致、追加hot 0 |
| SM70 ASan/UBSan/LSan | default 8/8と実caller request-only成功。最終追加結果はmanifest |
| GPU memcheck/initcheck/racecheck/synccheck | 各6 suite Pass、error/hazard/skip 0。初回fixture不備のFailを保存 |
| Mutation | 既存85＋新guard5、90/90検出。fixture修正後のcomponent33件も再実行 |
| CPU TSan | base66/head67全通過、4種類各5回stress通過、診断・skip 0 |
| CPU ASan/UBSan/LSan (Linux) | base66/head67、pure subset双方4/4全通過、診断・skip 0、抑制なし |
| CPU ASan/UBSan/LSan (WSL) | base56/66・head57/67。共通10件がstartup LSan Fail、追加Fail/skip 0 |
| full native CLI | fresh 452.096秒、TE 2.907/DiT 414.064/decode 32.337秒 |
| CLI peak memory | PID VRAM 27,454 MiB、RSS 19,991.98 MiB、swap/leak/orphan 0 |
| profile_mem repeat2 | 各processで全生成2回、計4本。64GiB cap、warm write 12.68/12.71 MiB、Pass |
| 同一入力TE | relL2 .00012548343594、cosine .99999999257 |
| 同一latent video/audio VAE | PSNR 74.13001647 dB、SSIM .99998751176、audio relL2 1.1310e-6 |
| 保存版との一致 | TE states、decoder raw files、全CLI decoded RGB24/PCM-f32がbit一致 |

SM70 GPU作業はexclusive lockで直列化した。CPU build/CPU-only分析は一部並行し、
host全体のCPU noiseまで隔離した測定ではない。OS cache warmでありcold SSDとは
称さない。旧450.6637秒やComfyUI 1569.344秒を新候補の実測とはしていない。
ComfyとはRNG・算術・境界が異なるため3.48倍等の主張をせず、upstreamのBeforeは
V100 unsupportedとする。VAE比較は同一latentのdecoder-only精度であり、
full-pipeline Comfy一致や公式goldenの代用ではない。

modern strict spillは今回の実baselineでhot17件（旧記録の4件ではない）。
file/arch/symbol/register/stack/local/load/store/allowlistを全件照合し、増分0を
確認したが、既存FailをPassに置き換えていない。Release host warningは双方2行、
sanitizer buildも各構成で一致するwarningを記録し、zero-warning達成と称さない。

WSLの共通10件は各49,785 bytes/4 allocationsのLSan Failで、260+56+40 bytesの
direct allocationと49,429 bytesのindirect allocation、libcuda相対offsetが一致する。
model/kernelを使わないcudaGetDeviceCountだけの独立reproducerでも同じsignatureを
再現した。ASan memory error/UBSan runtime errorの追加はなく、新CPU
volta_contractもPass。初回のPATHに不足した `/usr/lib/wsl/lib` を戻して双方を
再実行し、nvidia-smi warningは消え、全status/signatureは不変だった。
Linuxは双方全Pass、WSLは双方同じFailとして分離し、抑制・ゲート免除はしない。

## ライセンス・依存関係・秘密監査

BUSL-1.1/LICENSEを保持。1Cat `d02a050...` とCUTLASS `da5e086...` はBSD-3-Clause、
configure/build時の自動fetchはない。手動の固定revision/sparse checkout手順を
英語docsへ明記した。実際のNinja header依存902件を調べ、外部closureは1Catの
tracked 3 headers、CUTLASS tracked 260 headers、untracked混入0。
両rootのclean状態と固定SHA、notice/full licenseのinstallを確認した。
新しいGPL/LGPL static依存、tlsneo転載、weight同梱はない。

候補の全changed path/content、file size、binary/secret/absolute home path、
workflow/local設定を監査し、結果をmanifestに記録した。内部の準備資料には
再現用の実環境情報があるが、本家提出候補には持ち込まない。CLAは要件を
確認しただけで、本人の確認・署名を残す。

## 未実施の検証と判定

所有実機はmandarinのGTX1050Ti SM61とsweetのV100 SM70。
sm86/sm89/sm120 GPUはなく、公式H3_DATAと必須Pika/Realism LoRAも不足する。
Windows cmd.exeはあるがcl.exe/nvcc.exeおよび標準MSVC/CUDA12.9環境はない。
sweetのPATHにnsysはない。課金GPU、新しいweight/LoRA、永続toolchain/venv変更は
実施していない。

- **Draft判断用パッケージ:** source、本文案、証拠、視聴媒体が揃う。
  未達を明記した早期Draftの可否を依頼者が判断できる。
- **上流pre-PRゲート完全準拠:** 未達。Draftによる自動免除はない。
- **Merge-ready:** いいえ。sm86+sm89同一canonical A/B、modern L0/official golden、
  full-model CFG1/2 graph bit-exact、Windows、spill/warning gate、本人視聴・CLA等が残る。

SM70のsynthetic/safety sanitizerが通ってもfull50blocks×8steps sanitizer済みとは
しない。旧開発のBlock49 real-activation raw/LSE探索基準も未閉鎖として開示する。
維持すべきoracle誤差基準やspill許容値を勝手に緩和していない。
SOL/Nsightの追加測定は必要な環境・maintainer要求に従う。

不足hardware/assets、exact base/head、canonical原文のref/seed/size/LoRAを保持した
4 Dense variantのcommand、Windows手順・判定値を[pr1-gates.md](pr1-gates.md)に記載。
ref/LoRAを抜いたtoy boatで公式gateを満たしたとはしていない。
追加機能の開発はこれらの検証不足を解消しないため、開始しない。

## 成果物と次の最小作業

- [本家template準拠の英語PR本文案](pr1-draft-en.md)
- [添付用英語性能・品質資料](pr1-evidence-en.md)
- [ゲートと未実施項目の再現手順](pr1-gates.md)
- [ブランチ・コミット対応とRef2VAへの将来反映方針](pr1-branch-map.md)
- [bounded検証manifest](pr1-results/verification.json)

視聴素材はmandarinの `work/volta/pr1/review/index.html` に保存した。
fresh MP4、全音声、5frame strip、1:1 crop、保存版との左右比較、同一latentの
stock/native/diff plateを含む。静止画を確認済みだが、新full-nativeの本人による
全映像・音声の視聴承認はまだない。媒体はGit/外部へuploadしていない。

次の最小作業は本人視聴、必要な実機/assetsで列挙済みゲートを埋めること、
早期Draft開示方針・CLAの本人判断である。Ref2VAブランチへは今回一切変更せず、
将来必要な小さなreview修正だけを回帰と共に移植する。保存済み実装と実験履歴を
破棄せず、PR1からRef2VA/LoRA/W4A16/Sparkの完成を待つ条件も作らない。
