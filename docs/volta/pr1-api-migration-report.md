# PR1 Namespace・公開API移行報告

2026-12-11 JST。固定 `857a995` への投稿前最後の互換性作業を完了した。準備branchを `879e0ec` にfast-forward同期し、旧候補を保存して通常mergeした。本家へのPR投稿・コメント・CLA署名・公開媒体uploadは行っていない。

PRタイトル案は従来どおり `Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference` とする。

## 固定点・競合・提出範囲

| 項目 | Identity |
|---|---|
| 固定base | `857a995cb65c48ee4844c1ce7ee79fb9facc63ad` |
| 提出branch / head | `pr/volta-sm70-t2va` / `6b3d9166bce353e1746ba210826c9a701accc5b6` |
| candidate tree / native tree | `8b6cce6b9647501f5bb6ae23fccfa06e53d718bc` / `7fad3cf156af81b74f253e47bbf6a7a92963f0dd` |
| 旧候補 / base | `1c02110bad18a7e6bd49c61b697b4c7642a7779b` / `78240f65a14f3ca046b8333a3e483870b4f462c7` |
| 旧候補保存 | local `backup/volta-pr1-before-api-migration` と既存fork履歴 |
| 提出差分 | 106 files、+8,987/-816、baseに対してPR側7 commits |
| 準備記録 | `feature/volta-t2va-pr`。実装提出branchとは分離 |
| 変更禁止ref | `feature/volta-sm70` / `feature/volta-ref2va` とも `38a2566ca4577f383fe3019eaaa85592d1e5df2f` を保持 |

旧baseからの本家3 commits / 515 pathsを固定して統合した。実競合6ownerは CMakeLists、doctor、codecs、dit_embed.cu/.h、core_arena。競合だけに限定せず、旧独自差分106path全件を明示的rename mapで正規化し、旧base・旧候補・固定新baseの3way比較を行った。rebase、force push、候補置換は行っていない。

本家のroot namespace、`include/tela/engine.h`、`tela_*`、`TELA_*`、`tela-cli`、shared `tela` / static `tela_engine`、`libtela`、export mapを正本にした。旧API aliasやABI bumpは追加しない。既存の `H3_DATA`・環境互換alias、モデルfamily `h3`、checkpoint schema、`kernel/h3` の固定外部pathは維持した。`TELA_VOLTA_*` も一貫して更新。旧shared alias作成を削除し、本家と同じinstall構成にした。static consumerはbuild-treeのarchiveを使用する。

codecsのtokenizer探索は前回抽出済みの単一ownerに保持した。dit_embedは前回FP32 overload/rounding選択を保ち、本家のControlNet関数を固定baseのまま残した。core_arenaは前回のtransaction/overflow回帰と新namespaceを両立した。本家の新ControlNet付きpacked requestがSM70で黙って無視される経路を確認し、単一の既存request検証で拒否した。通常control/controlnet optionは本家の共有capability gateを再利用し、独自の分散条件を増やしていない。

## 計算非変更・旧証拠の継承

106file中92fileは明示的rename正規化後に旧候補と一致する。残り14fileを全件確認し、本家追加context・build/install owner・説明・入力拒否1条件・その実API回帰に分類した。独立Extensibility監査ではさらに9fileの正規化PR patchが一致し、残り5ownerを個別確認した。raw source hashがrenameで変わることを隠さない。

FP32 state、W8A16/W16A16、head別Dense、Arena/Slots/Ring、TE・video/audio VAE、samplerの式・layout・launch形状・丸め・precision・memory policyは今回変更していない。DensePipeline class全体とfamilyはrename正規化後に一致する。共通engineの旧版からの非機械差分は、本家の2つの `validate_control` 呼び出しである。新ControlNetのmodern側処理は固定baseから継承したもので、新規最適化ではない。

[分類](pr1-api-migration-results/classification.json)、[明示rename map](pr1-api-migration-results/rename-map.json)、[証拠継承map](pr1-api-migration-results/carryforward.json) と監査記録にsource/test対応を保持した。旧452.809秒、TE relL2 .00012548343594 / cosine .99999999257、同一latent video 74.13001647dB / SSIM .99998751176、audio relL2 1.1310e-6、旧90＋5 mutation、repeat2（全生成4本、64GiB cap、warm writes12.68/12.71MiB、VRAM leak0）は元source/binary/test/hostの歴史的証拠のまま。新revisionの実測と称しない。旧公式oracle/Block49保留、旧full-request racecheck中断exit9もそのまま残す。

## Fresh検証

| Gate | Current result |
|---|---|
| Modern Release / full CPU | Base 68/68; candidate 69/69; skips0; CUDA12.9/GCC14,86/89/120(+120f) |
| SM70 fresh Release / install / default tests | 8/8; skips0; ordinary installed CLI/doctor |
| C11 ABI / exports / layouts | 6shared/static consumers PASS; ABI5;21exports;7struct sizes/alignments;104field offsets equal |
| Strict style / perf / Git diff | PASS;0dirty files,0perf violations; informational duplicate groups are not claimed absent |
| SM70 strict spills | 0hot / 1allowlisted cold; 200kernel-arch entries |
| Modern strict spills | FAIL both: hot17,cold18; full spilling records equal; no new records |
| Focused GPU tools | 6suites × memcheck/initcheck/racecheck/synccheck complete;0errors/hazards/skips |
| Actual request boundary | normal/memcheck/initcheck/synccheck/host-ASan PASS; packed-control refusal,cancel,retry,failed-set ownership,getter/free |
| Admission-only API harness | 4tools PASS; no model kernels; not full-model race proof |
| Linux host ASan/UBSan/LSan subset | Base 8/8; candidate 8/8; selected8tests/revision; no suppressions |
| Linux TSan subset / stress | Base 8/8; candidate 8/8; selected8tests/revision;4stress targets ×5 ×2revisions=40PASS |
| SM70 host ASan/UBSan/LSan | 8default tests + actual request PASS; leak detection on |
| Fresh mutations | 2/2detected at expected real API assertions; compile/link success; baseline preserved |
| Full installed native media | Container/RGB24/decodedPCM all bit-exact; finite/nonblank/moving; cleanup0leak/swap/orphans |
| House source audit | 3Code Auditors + Unslop106/106 APPROVE; test-rigor design reviewed; merge approval separate |
| Modern hardware / official goldens / full-model graph / native Windows / Nsight | NOT RUN; applicable gates remain open |
| Owner full native audiovisual review / CLA / external posting | PENDING; no PR/comment/signature/public-media upload |

modern Releaseはbase/head同条件のCUDA12.9/GCC14、86/89/120とcompiler選択120fをコンパイルした。SM70は別fresh build/installと8default tests。C11 shared/static consumer6本でABI5・21exports、7構造体のsize/alignmentと全104member offsetを固定baseから導出して照合した。旧h321exportsの証拠を新期待値に流用していない。Windows macroはsource比較であり、native MSVCビルドの代用ではない。

Linux host sanitizerは変更境界に対応する8CPU targets/revisionの選択実行で、現行全sanitizer suiteの完了とは表示しない。TSanのconcurrency/serve/output-name/NVFP4-cacheは各revision5回、合計40実行。共有concurrency ownerのrename同等性と過去の全suiteを併記する。ASan/UBSan/LSanは抑制なし。SM70 default8件と実requestもhost sanitizerで確認した。

6kernel suitesのracecheck/synccheck/memcheck/initcheckと、実requestのnormal/memcheck/initcheck/synccheck、model kernelを実行しないAPI admission callerの4toolsを区別する。巨大なfull-request racecheckを再実行しない。fresh mutation2件はcompile/link成功後に元の実API assertionで検出し、元library/object/sourceを上書きしない。詳細command・exit・log/binary hashをmanifestに記録した。

構成別host warningは modern: base2/head2（正規化record一致）、asan: base61/head61（正規化record一致）、tsan: base3/head3（正規化record一致）。SM70の構成別warningはwarning-records.jsonに保持。modern strict-hotは同base比較で追加0でもFailを維持し、全構成zero-warning/zero-spill達成とはしない。

## 再生成・非劣化

通常installed CLIで、指定toy boatをまず1本再生成した。cache条件が旧実測と異なりlatencyが確定できなかったため、全検証の終了後に旧→新1組だけを同条件で追加照合した（今回の全生成は計3本）。固定Eros INT8、640x1152、141frames、24fps、LCM8、CFG1、shift12/3、exact knots、seed702026、Dense、参照/LoRAなし。4modelのfresh SHA256を旧manifestと照合した。計測中は追加buildを開始せず、専用GPU lockで実行を直列化した。

| Metric | Fresh matched `1c02110` | Fresh matched `6b3d916` |
|---|---:|---:|
| Full process (s) | 451.494 | 451.267 |
| CLI render/output interval (s) | 450.877 | 450.637 |
| Text encode (s) | 2.691 | 2.683 |
| DiT (s) | 414.615 | 414.307 |
| Video + audio decode (s) | 31.965 | 31.985 |
| Peak process VRAM (MiB) | 27,454.000 | 27,454.000 |
| Peak host RSS (MiB) | 19,988.210 | 19,988.080 |
| Read I/O (MiB) | 0.000 | 0.000 |
| Write I/O (MiB) | 4.720 | 7.980 |
| Swap / VRAM leak / orphan processes | 0 / 0 / 0 | 0.0 / 0 / 0 |

最初の必須再生成は463.621秒、旧歴史的実測は452.809秒（+2.388%）。read I/Oも28,114.18/5,260.35MiBと異なるため、このcache未統制sampleから性能劣化やI/O原因を断定しない。全build/sanitizer終了後、同一profiler・入力・設定と専用GPU lockで旧→新1組を事前に固定して照合した。両run前に同じ4modelと既知のbinary/library/tokenizerをprewarmし、fincoreで全model pageがresidentであることを確認した。このpairの全process差は-0.227秒（-0.050%）。この1組ではwall増加は観測されなかった。全工程とI/Oを開示し、host全体の雑音や小さい差の統計的保証は主張しない。今回の3生成物は全て旧mediaとcontainer単位でbit一致した。追加の性能実験・最適化・閾値変更は行わない。

新MP4・全141frameのdecoded RGB24・全FFmpeg decoded PCM-f32が `1c02110` とbit一致。各frame非blank・動きあり・PCM finite。MP4 SHA256 `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`。decoded AACのpadding込みPCM比較と、旧raw C API PCM oracleは別の証拠である。新strip/native cropを確認したが、native全編の本人視聴はPending。旧stock-VAE版の承認で代用しない。追加性能探索・モデル変更・閾値緩和は行っていない。

mandarinのignored `work/volta/pr1-api-migration/review/index.html` に再生入口、full MP4、前回との左右比較、5frame strip、1:1 crop、decoded WAVを用意した。媒体はGitにも公開先にもuploadしていない。

## 本家観測・投稿判断

最終read-only観測 2026-12-11T13:26:12.716102+09:00: 本家mainは `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`。固定 `857a995` から0 commits / 0変更path。merge-treeは競合なし。本家mainは統合・検証済み固定baseと一致する。今回のbuild/API/media証拠は固定base/headに限る。追加追従を自動開始せず、今後は原則PRレビュー中に対応する。最新HEAD一致自体を投稿条件にしない。

今回で固定857a995への投稿前互換性作業を区切る。最新HEAD一致自体を投稿条件にせず、今後の追従は原則PRレビュー中に行う。未達gateを免除したり、追加機能を始めたりしない。適用CONTRIBUTINGの未達・既存fail、本家側実機協力、本人視聴とCLAが残るため、全gate完了・merge-readyとはしない。本人の別途投稿判断に必要な資料を完成し、本家への投稿・コメント・署名は保留する。

英語本文にはPR #235の[実際のAmpere/Ada検証方針](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7583435443)を根拠に、SM86/89のL0、spills、full-model graph、canonical A/B協力を丁寧に依頼する段落を追加した。今回の協力・合意・合格を捏造しない。課金GPU、toolchain導入、大容量download、外部連絡は行わない。

## 提出物

- [英語本文](pr1-draft-en.md)、[英語証拠](pr1-evidence-en.md)、[ゲート](pr1-gates.md)、[branch map](pr1-branch-map.md)、[機械可読verification](pr1-api-migration-results/verification.json)。
- [本家との比較](https://github.com/sfumato-ai/tela/compare/main...maestro-mu:pr/volta-sm70-t2va?expand=1)。moving mainの比較に加え、固定base/headと全source identityを併記。
- CLA本人確認事項: 原著性、第三者権利、勤務先権利、再ライセンス等の契約条件。本人確認・署名は未実施。

候補と準備資料を指定forkの2branchへ通常commit/pushし、remote SHAと保存refを照合する。資料commitは自己SHAを内包できないため、正確なpush結果は完了返信とignored Git receiptに記録する。
