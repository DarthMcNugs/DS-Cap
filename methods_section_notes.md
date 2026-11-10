# Methods Section — Condensed Reference Notes

Organized under your outline headings. Facts about the *source dataset* are pulled
directly from the DataSense paper (Firouzi et al., 2025, *Electronics*), with a few
internal inconsistencies in the paper itself flagged where they matter for citation
accuracy. Facts about *your own pipeline* are drawn from your actual, validated work.

---

## A. Data (source: DataSense, Firouzi et al. 2025)

- **Source**: DataSense, University of New Brunswick Canadian Institute for
  Cybersecurity (CIC), published in *Electronics* 2025, 14, 4095.
- **Testbed architecture**: five layers — IIoT/IoT Layer, Network Infrastructure,
  Edge Layer, Cloud Layer, Attacker Layer.
- **Device count** — ⚠️ the paper is internally inconsistent here:
  - Abstract/conclusion state **"40 heterogeneous devices."**
  - The actual device table (Table 1) lists **45 total entries**: 3 network
    infrastructure (router, switch, AP) + 2 non-attacker Raspberry Pis (MQTT
    broker, edge device) + 1 laptop + 14 sensor devices + 6 cameras + 13 smart
    plugs + 6 attacker Raspberry Pis (1 C2 + 5 bots) = 39 non-attacker + 6
    attacker. The "40" figure most likely excludes the 6 attacker devices from
    the "monitored deployment" count, but the paper doesn't say this explicitly
    — worth deciding how you want to frame this if you cite a device count.
- **Sensors specifically**: Table 1 lists **14 discrete sensor devices** (weather,
  water, soil, steam, gas, sound, vibration, ultrasonic, light, accelerometer,
  proximity/collision, motion, RFID, flame) as individually addressable network
  devices. Table 2 separately lists ~20 *physical sensor component models*
  grouped by "application" (e.g., the "Weather" application alone integrates 7
  distinct physical sensor types across humidity/temperature/pressure). Neither
  table gives a clean "15" — check which framing you actually want before citing
  a specific sensor count.
- **Benign data**: 12 hours recorded total; a 1-hour subset used for evaluation
  (5 min for device profiling, then segmented into **10-second non-overlapping
  slices**, profiling data excluded from the eval set).
- **Attack scope** — ⚠️ another internal inconsistency: abstract says **"50
  realistic attacks,"** but Section 3.5's own intro text and Table 4's totals
  say **"49 distinct attack types."**
- **7 attack categories**, with per-category packet/log volumes and technique
  counts (Table 4):

  | Category | # techniques | Packets | Logs |
  |---|---|---|---|
  | DDoS | 14 | 1,142,218,766 | 298,576 |
  | DoS | 14 | 537,520,150 | 227,553 |
  | Recon | 9 | 15,790,215 | 689,041 |
  | MITM | 3 (ARP spoofing, impersonation, IP spoofing) | 125,661,271 | 166,831 |
  | Malware (Mirai) | 2 (SYN flood, UDP flood) | 1,474,429 | 152,534 |
  | Web | 5 in Table 4 (SQLi, blind SQLi, cmd injection, backdoor upload, XSS) — but Section 3.5.3's *prose* also describes a 6th technique, "browser hijacking," that never appears in Table 4's actual data | 589,958 | 56,242 |
  | Bruteforce | 2 (SSH, Telnet dictionary) | 126,818 | 37,675 |
  | **Benign** | — | 259,212 | 72,554 |
  | **Grand total** | — | 1,823,381,607 | 1,628,452 |

- **Attacker infrastructure**: 1 command-and-control node (Raspberry Pi 4,
  Kali Linux) + 5 bot nodes (Raspberry Pi 4, Raspbian) — identical hardware
  across every attack category.
- **Capture tooling**: TShark/Wireshark for network PCAPs; Filebeat →
  Elasticsearch for MQTT/sensor logs; port-mirroring on a managed switch;
  all devices time-synchronized to one timezone for PCAP-to-log alignment.

### The dataset's own proposed feature-selection method (useful for a related-work/comparison paragraph)

- Raw feature matrix: **p ≈ 80 features**, grouped into semantic blocks. Section
  4.2 states **K = 10** groups, but Table 5's actual "Group" column only shows
  **9 distinct group names** (Log Data Rate, Log Data Stats, Network
  Multiplexing, Address Diversity, Fragmentation, Header Flags, Timing
  Control, Size Length, Packet Traffic Rate) — another internal inconsistency.
- 4-stage pipeline: (1) context grouping by prefix, (2) Sparse Group Lasso
  (top-*k*=5 coefficients retained per surviving block), (3) Relevance–
  Redundancy–Synergy (RRS) scoring (mutual-information based), (4) NSGA-II
  genetic algorithm optimizing `[-MCC, -RRS, subset size]` jointly.
  - ⚠️ Generation count is also inconsistent: Algorithm 1's pseudocode
    comment says **"50 generations,"** but Section 4.7.2's prose states
    **n_gen = 30**.
- Final selected sets: **12 features** for binary classification, **17
  features** ("extended set") used for their actual multi-class comparative
  experiments — full lists in their Tables 6 and 7.
- **22 models tested**: 8 traditional ML (KNN, SVM, Decision Tree, Random
  Forest, Logistic Regression, Naive Bayes, XGBoost) + 2 hybrid ensembles +
  12 deep learning architectures (LSTM, CNN, BiLSTM, GRU, CNN-LSTM,
  BiCNN-LSTM, BiGRU, Transformer, DeepTransformer, ResNet1D, DeepResNet1D,
  AutoEncoder, RNN).
- **Their headline results**: Random Forest strongest on 8-class (F1=0.97) and
  50-class (F1=0.8455) among all 22 models; CNN best deep-learning model on
  50-class (F1=0.7766).
- **Their aggregated 8-class confusion matrix (Figure 22)** — directly
  comparable to your own findings: Benign 0.93, DDoS 0.92, DoS 0.86,
  Malware 0.93, MITM 0.75, Recon 0.93, Web 0.94, **Bruteforce 0.58 (worst)**.
  Their own error analysis: bruteforce confused with MITM (0.11) and Web
  (0.09); DoS confused with DDoS (0.11). **Worth citing directly — your own
  bruteforce/web-confusion findings independently corroborate this same
  weak spot in a completely different modeling architecture.**
- **Their resource-efficiency claims** (feature-selected vs. full feature set,
  averaged across all models/tasks): ~26% training time reduction, ~35%
  evaluation time reduction, ~73% training memory reduction, ~44% evaluation
  memory reduction, up to 25% model-size reduction.
- **Benchmark ranking**: DataSense scores **98.5/100** on their own 7-criterion
  weighted scale (Eq. 13) vs. 10 other public IoT/IIoT datasets (WUSTL-IIoT,
  IoT-23, MQTT-IoT-IDS, N-BaIoT, MQTTset, BoT-IoT, ToN_IoT, X-IIoTID,
  CICIoT2023, Edge-IIoTset — next-highest is Edge-IIoTset at 74.4).

---

## B. Your Actual Methods

### 1. Preprocessing

- Raw network PCAPs parsed with a custom scapy-based pipeline; raw sensor/log
  data parsed separately ("network lane" / "sensor lane"), fused into one
  unified per-window feature table via a dedicated fusion step.
- **1-second window granularity** — a deliberate departure from DataSense's
  own stated 10-second evaluation slices; worth explicitly justifying.
- Benign data: rather than treating the one long continuous recording as a
  single block, it's chopped into synthetic "pseudo-session" chunks, with
  chunk lengths drawn from the **real empirical distribution of attack-session
  lengths** — gives the anomaly detectors a comparable notion of "session"
  for benign and attack alike.
- Feature-count evolution: 93 raw fused features → correlation/VIF-based
  redundancy reduction → 82 → grew to 85 with new targeted additions → 81
  after a full evidence-based trimming pass (final).
- **Two independent, real data-leakage discoveries and fixes** (a genuine
  methodological contribution worth its own subsection):
  1. `session_distinct_src_ips` / `session_distinct_dst_macs` — found via
     SHAP; these covertly encoded *how many sessions a category happened to
     have* rather than genuine attack behavior. Removed.
  2. `window_index` — found via permutation importance (by a wide margin the
     single most important Stage 2 feature in every category); traced to a
     structural testbed artifact — flood/scan categories (dos/ddos/recon)
     are capped at ~62 windows per session while bruteforce/malware/web run
     far longer, so raw session position alone could separate the groups
     with zero real behavioral content. Removed.
- **New targeted feature engineering for a confirmed weak category
  (bruteforce)**: SSH `KEXINIT` algorithm-list fingerprinting (the same
  logic as TLS ClientHello parsing, applied to SSH's own unencrypted
  pre-key-exchange handshake), plaintext Telnet login-prompt detection, and
  a protocol-agnostic auth-port (22/23) connection-attempt-rate counter.
  Measured effect: bruteforce Stage-1 recall **44.7% → 64.0%**.
- TLS ClientHello / ARP-semantics / HTTP-structure / attack-keyword feature
  groups added earlier, specifically because `web`'s real attack payloads
  are TLS-encrypted — pivoted to unencrypted pre-encryption handshake
  metadata instead of payload content.
- **Final trimming methodology**: permutation-importance sweep, per model
  (Isolation Forest, LSTM-AE, DeepAnT, Stage 2) per category; a feature was
  only a trim candidate if its **maximum** importance across all 7
  categories (not the mean) stayed near zero — protects against cutting a
  feature that's weak on average but load-bearing for one hard category.
  Sparse/event-count features were excluded from consideration regardless
  of score (a confirmed, documented blind spot: rare, concentrated signal
  can score as "unimportant" under single-feature permutation testing even
  when it demonstrably improves real performance). Trimmed in small
  batches, re-validated with a full multi-seed run after each batch —
  uncovered and resolved **two genuine multi-feature interactions** a
  one-at-a-time permutation test could never detect (a paired interaction
  for `dos`; a wider ~10-feature interaction for `recon`), found only
  through direct group-restoration testing.

### 2. Stage 1 — unsupervised anomaly screener

- Three models, trained **exclusively on benign data** (never see an attack
  during training): Isolation Forest (flat, single-window), LSTM-Autoencoder
  and DeepAnT (both sequence-based, 30-step lookback).
- **OR-rule ensemble**: a window is flagged if *any* of the three models'
  scores exceed their own independently calibrated threshold.
- Threshold calibration: each model's cutoff is a **percentile of its own
  score distribution over held-out benign data**, not a fixed absolute
  value. `stage1_percentile` tuned to **65** (down from an initial default
  of 95) via sweep — trading some benign false-positive rate for
  substantially higher real-attack recall.
- Sequences are built under a strict rule: a 30-window sequence is **never**
  allowed to span two different sessions/categories — essential for the
  zero-day evaluation's validity.

### 3. Stage 2 — supervised classifier

- LightGBM (XGBoost supported as a tested, documented alternate backend),
  multiclass, trained only on windows Stage 1 would flag, with the
  zero-day holdout category's data entirely excluded during evaluation.
- `class_weight="balanced"` (LightGBM) / manually computed equivalent
  per-sample weights (XGBoost) to counter severe class imbalance.
- **Confirmed final hyperparameters** (systematic sweep on a 3-category
  subset, validated on full 7-category/3-seed runs): `n_estimators=500`,
  `learning_rate=0.10`, `num_leaves=max_depth=127` — deliberately chosen
  over the sweep's raw-accuracy-only "winner" by explicitly weighing three
  named priority metrics together (below), not accuracy in isolation.
- Also tested (real, informative, not yet finally decided): LightGBM's
  **One-vs-All (`multiclassova`) objective** vs. the default softmax
  (`multiclass`) — substantially reduces one specific real confusion (a
  web-classified-as-bruteforce collision, 60–70% → 4–22%) at a small, real
  cost to the top-priority metric.
- **Meta-features**: each Stage 2 input row is the raw feature vector plus
  three appended Stage 1 scores (Isolation Forest, LSTM-AE, DeepAnT) for
  that same window.

### 4. Zero-Day Override Trap

- Three independent signals, any of which triggers an override to
  `zero_day_candidate`:
  1. **Low Stage 2 confidence** (`min_class_confidence`, confirmed at 0.6).
  2. **KS-statistic distributional mismatch** (`ks_d_threshold`, tuned to
     0.45) — a batched two-sample KS test between the current residual
     distribution and that predicted class's training-time reference
     distribution. Uses the **KS D-statistic itself**, not the test's
     p-value, since p-values were found to reject the null on almost every
     large batch regardless of genuine novelty.
  3. **Zero-Day Separation (ZDS) ratio** (`zds_threshold`, kept at 2.0,
     though one late sweep contradicted this as still-optimal — flagged
     as an open item) — adapted from Ullah et al. (2026)'s hybrid
     dual-head IDS work, reformulated in a class-conditional form (ratio
     of current-batch mean residual to that *specific* predicted class's
     reference mean).
- Reference residual distributions are built only from windows Stage 1
  itself would have flagged during training — an "extreme-but-known" vs.
  "extreme-and-unlabeled" comparison, not "typical" vs. "extreme."

### 5. Evaluation methodology

- **Leave-one-category-out rotation**: each of the 7 categories held out
  entirely from both stages' training in turn, evaluated as genuinely
  novel, repeated across 3 seeds per category.
- **Custom priority metrics**, motivated by an explicit security priority
  (a real attack producing no alert is worse than one flagged under the
  wrong label):
  - `zero_day_slipped_through_rate` — held-out-category windows that
    either never got flagged, or were flagged but the trap's final
    verdict was still "unknown."
  - `attack_missed_as_unknown_rate` — known-category attack windows that
    Stage 2's own raw classification called "unknown."
  - `benign_false_alarm_rate` — genuine benign windows for which the
    whole system's final verdict came back `zero_day_candidate`. A newly
    added metric — nothing in the standard flow had ever directly
    measured this before; found substantial (~28–32%) even after tuning,
    an honest reportable limitation.
- Session-level vs. window-level distinction tracked explicitly (did *at
  least one* window in a whole zero-day session get flagged, vs. raw
  per-window recall) — the more operationally realistic view.
- **Final result** (same seeds, before vs. after the complete tuning
  arc): every category improved on `attack_missed_as_unknown_rate`; 6 of 7
  improved on `zero_day_slipped_through_rate` (bruteforce: 56.1% → 40.0%,
  the largest single improvement, directly attributable to the new
  SSH/Telnet/auth-port features); one small, deliberately accepted
  regression in `dos` (+0.7pp) as part of the Stage 2 capacity tradeoff.

### 6. Explainability / dashboarding (originally a stretch goal — fully built)

- SHAP (TreeExplainer) for both stages: overall and per-predicted-class
  importance rankings.
- A local LLM "analyst assistant" chat interface, grounded in a curated
  text summary of a given run's real metrics/diagnostics (not free-form),
  with auto-generated starter insights.
- Full interactive dashboard: per-category confusion-matrix heatmaps,
  classification reports, override-reason breakdowns, KS
  reference-vs-current residual histograms, baseline/multi-seed comparison
  views, ROC/AUROC per Stage 1 model (pooled across all 7 rotations),
  auto-detected threshold-sensitivity charts, and an embedded live
  topology graph.

### 7. Network topology visualization (originally a stretch goal — fully built)

- An interactive, force-directed graph of the full testbed — node shape
  encodes device category, node fill color encodes attack-flagged rate,
  a gold ring highlights the 6 known attacker devices, edges are colored
  by attack family with opacity scaled by real traffic volume, filtered
  to each device's top-*K* heaviest connections (live-adjustable) for
  legibility. Both interactive (HTML) and static (matplotlib) export
  paths.

### 8. Live replay simulation (built well beyond the original scope)

- Replays real, already-extracted feature rows through the actual fitted
  cascade one window at a time — a rolling buffer resets at every genuine
  session boundary, so a live "clip" is never contaminated by mixing two
  unrelated real sessions.
- Two modes: genuine zero-day (matches the batch evaluation exactly) vs.
  "trained on everything" — status/verdict semantics correctly flip
  between modes (the trap firing is the *desired* outcome in zero-day
  mode, a *false alarm* in the other).
- Live-updating accuracy/precision/recall/F1/confusion-matrix panel and
  the same two priority metrics, computed live with identical definitions
  to the batch evaluation. All Stage 1/2/trap hyperparameters exposed as
  live sliders.
