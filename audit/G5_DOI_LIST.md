# G5 reporting-practice audit -- papers to obtain (DOI list)

Per paper we need three binary facts, each read from the relevant section (NOT
by keyword search -- see PROTOCOL.md 19.2, where a regex gave a false negative
on FLRAM):

- A1. Is a NO-ATTACK control arm reported? (same defense, zero malicious
      clients, same dataset -- not just "clean accuracy" of a centralized model)
- A2. Is the NORMALIZATION LAYER stated? (BatchNorm / LayerNorm / none, and
      whether the aggregation covers buffers or only parameters)
- A3. Are THRESHOLD-INDEPENDENT metrics reported? (ROC-AUC / PR-AUC / MCC, as
      opposed to accuracy / F1 / DR / FPR at a fixed 0.5 cut)
- A4 (bonus). Is "FPR" defined over flows or over clients?

Sections that usually carry them: experimental setup, model architecture,
results tables, ablation.

---

## Priority 1 -- FL-IDS poisoning-defense primary studies (the core claim)

| # | Key | Venue | DOI |
|---|-----|-------|-----|
| 1 | zhangSecFedNIDS | Future Gener. Comput. Syst. 2022 | 10.1016/j.future.2022.04.010 |
| 2 | yangDependable | Computers & Security 2023 | 10.1016/j.cose.2023.103381 |
| 3 | theinPersonalized | Future Gener. Comput. Syst. 2024 | 10.1016/j.future.2023.10.005 |
| 4 | javeedZeroTrust | Ad Hoc Networks 2024 | 10.1016/j.adhoc.2024.103540 |
| 5 | friha2DF-IDS | Computers & Security 2023 | 10.1016/j.cose.2023.103097 |
| 6 | basakDPAD | Comput. Electr. Eng. 2025 | 10.1016/j.compeleceng.2024.109893 |
| 7 | khanAdaptive | Internet of Things and Cyber-Phys. Syst. | 10.1016/j.iotcps.2026.03.006 |
| 8 | sanjalaweAdaptiveGraphAttention | PeerJ Comput. Sci. 2025 | 10.7717/peerj-cs.3281 |
| 9 | sameeraWeiDetect | J. Inf. Secur. Appl. 2025 | 10.1016/j.jisa.2025.104275 |
| 10 | luongFedLSAE | J. Inf. Secur. Appl. 2024 | 10.1016/j.jisa.2024.103916 |
| 11 | gargFedDNA | J. Inf. Secur. Appl. 2026 | 10.1016/j.jisa.2025.104358 |

Note 8: PeerJ is open access but its HTML body would not render for the
extractor; the PDF is what is needed, not paywall access.
Note 9-11: these three are the JISA papers; they are the closest direct
competitors and were NOT in the original 13-paper probe. Add them.

## Priority 2 -- general FL poisoning defenses used as baselines

| # | Key | Venue | DOI |
|---|-----|-------|-----|
| 12 | muFedDMC | IEEE Trans. Dependable Secure Comput. 2024 | 10.1109/TDSC.2024.3372634 |
| 13 | yinDefending | IEEE Trans. Comput. Soc. Syst. 2024 | 10.1109/TCSS.2023.3296885 |
| 14 | sunDataPoisoning | IEEE Internet Things J. 2022 | 10.1109/JIOT.2021.3128646 |
| 15 | singhFairDetection | Data Min. Knowl. Discov. 2023 | 10.1007/s10618-022-00912-6 |
| 16 | zhuCosineSimilarity | Computer Networks 2024 | 10.1016/j.comnet.2024.110730 |
| 17 | (LNCS chapter) Historical-Global-Model | Secur. Priv. Commun. Netw. 2025 | 10.1007/978-3-031-94458-1_12 |

## Already verified open access -- do NOT re-download

| Key | Venue | DOI | Status |
|-----|-------|-----|--------|
| chenFLRAM | Electronics 2023 | 10.3390/electronics12214463 | read; MNIST/CIFAR, accuracy only, no normalizer stated |
| dingIdentifying | Scientific Reports 2024 | 10.1038/s41598-024-70375-w | read; MNIST/FMNIST/CIFAR, client-level FPR |
| oviRobust | Electronics 2025 | 10.3390/electronics14152970 | HTML available, not yet audited |
| carvalhoComparative | Applied Sciences 2024 | 10.3390/app142210706 | MDPI, expected open |
| jianpingAttention-GNN | Scientific Reports 2024 | 10.1038/s41598-024-70032-2 | expected open |
| khraisatSecuring | Discover Internet of Things 2025 | 10.1007/s43926-025-00108-6 | expected open |
| nguyenFLAME | USENIX Security 2022 | arXiv:2101.02281 | free; names IoT IDS as an application area |
| caoFLTrust | NDSS 2021 | 10.48550/arXiv.2012.13995 | free (arXiv) |
| blanchardKrum | NeurIPS 2017 | 10.5555/3294771.3294783 | free |
| yinTrimmedMean | ICML 2018 | 10.48550/arXiv.1803.01498 | free (arXiv) |

## Not needed for G5 (surveys / dataset papers)

buyuktanir, hernandez-ramos, khraisatSurvey, kumar, latif, liao, nguyenBackdoor,
uddin, vyas, wardana, xia, zhangAnomalyDetection, zhangSurvey, tseng, rabbani,
netoCICIoT2023, dadkhahCICIoMT2024.

---

## How to name the files

Save as `<key>.pdf` into a single folder, e.g.
`audit/g5_pdfs/`
using the Key column verbatim (`zhangSecFedNIDS.pdf`, `yangDependable.pdf`, ...).
