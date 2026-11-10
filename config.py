"""Central configuration for the cascading anomaly-detection pipeline.

Everything downstream (preprocessing, Stage 1, Stage 2, orchestration) takes
a CascadeConfig instance rather than referencing scattered constants -- this
keeps every tunable value in one place and makes multi-seed runs simple
(just construct a new CascadeConfig(random_state=seed) per run).
"""

from dataclasses import dataclass, field


@dataclass
class CascadeConfig:
    """Central configuration for the cascading anomaly-detection pipeline.

    Attributes:
        feature_cols: The reduced, de-collinearized feature set to model on.
            v3.4: rebuilt via correlation-cluster reduction (same
            methodology as the original 93 -> 47 EDA reduction, t=0.2
            hierarchical clustering on |correlation|, kept the strongest
            label1-correlated representative per cluster) run across the
            original 47 features PLUS ~53 new v3 pipeline candidates (TLS
            ClientHello fingerprint, ARP semantics, TCP flag combinations,
            watched/named-port hit counts, HTTP structure, SQLi/XSS/cmdi
            keyword counts, malformed-packet tracking). 76 features
            survived: 35 from the original set, 41 new. Deliberately
            EXCLUDED from the candidate pool before reduction even ran:
            raw TLS handshake/record-type presence counts (weak signal --
            most modern traffic is encrypted regardless of intent) and
            network_tls-sni_all (leakage risk, same class of problem as
            the fixed 192.168.1.193 attacker-IP finding from early EDA --
            kept as a diagnostic-only field, never a training feature).
            session_distinct_src_ips/dst_macs were ALSO removed after a
            later SHAP investigation confirmed them as leakage/dead
            weight (see the inline comment above the rolling_* block for
            the full explanation) -- they are still computed by
            DataPreprocessor.add_session_cardinality() for diagnostic use,
            just no longer selected into feature_cols. The rolling_*
            aggregates are NOT stored in the raw fused dataset -- they are
            computed at preprocessing time by DataPreprocessor
            (add_rolling_features) and re-added to every row before
            scaling, same as before.
        session_col: Column identifying an independent temporal unit
            (source_pcap for attacks, session_id for chunked benign) --
            all group-aware splitting keys off this to prevent leakage.
        label1_col: Top-level attack/benign label column.
        label_col: The Stage 2 target column (label2: dos, ddos, recon,
            bruteforce, web, mitm, malware, or 'unknown' for benign).
        device_col: Device identity column (checked for leakage in EDA;
            not used as a model feature).
        seq_len: Number of consecutive 1-second windows per sequence fed
            to the LSTM-AE / DeepAnT models.
        stride: Step size between consecutive sequences when windowing.
        if_contamination: Expected anomaly fraction for Isolation Forest.
        stage1_percentile: Percentile of training (benign-only) residuals
            used as each Stage 1 model's anomaly threshold. Default changed
            from 95.0 to 65.0 after a paired overnight comparison (3 seeds,
            all 7 categories) showed 65.0 broadly improved Stage 1 recall
            (every category improved, some substantially -- e.g. recon
            21.8% -> 71.3%, bruteforce 14.2% -> 46.7%) while ALSO widening
            the zero-day trap's discrimination gap (catch_rate minus
            control_rate) in 6 of 7 categories, including fixing mitm's
            previously-inverted gap (was -11.6, now +15.8). A lower
            percentile means each Stage 1 model's threshold is less
            strict, so more windows get flagged -- both more real attacks
            AND more benign false positives -- but Stage 2 was separately
            confirmed to absorb the added benign false positives cleanly
            (the 'unknown' class stayed at ~0.98-1.00 precision/recall
            through most of a threshold sweep down to 65.0 specifically).
        ks_alpha: Legacy p-value threshold, unused now that the trap
            decides on the KS D-statistic (effect size) instead -- kept
            here for reference / in case a p-value-based check is added.
        ks_d_threshold: KS statistic D threshold (0-1, effect size, NOT a
            p-value) above which the trap considers a batch's residual
            distribution to differ meaningfully from the reference.
        zds_threshold: Zero-Day Separation ratio threshold above which the
            trap considers a batch's residual magnitude anomalous relative
            to the reference (adapted from Ullah et al., 2026).
        min_class_confidence: Stage 2 softmax/probability floor below
            which a classification is considered untrustworthy on its own.
        stage2_train_cap: Max rows sampled from the attack training split
            before building Stage 2's feature matrix -- caps peak memory
            for the largest categories' sequence-building passes.
        benign_train_cap: Max rows sampled from the benign training split
            before fitting Stage 1 -- same purpose, smaller ceiling since
            Stage 1 only needs a stable "normal" baseline, not full coverage.
        benign_stage2_probe_cap: Max rows sampled from the benign training
            split (a DISJOINT slice from the one used to fit Stage 1) used
            to identify which benign windows fool Stage 1 into flagging
            them -- those become Stage 2's "unknown" (benign) training
            examples, so Stage 2 learns to correctly call the hard,
            attack-like-looking benign cases "unknown" rather than forcing
            every flagged window into a known attack category.
        random_state: Seed for all stochastic components, for reproducibility.
    """

    feature_cols: list[str] = field(default_factory=lambda: [
        # v3.5/v3.6/v3.7: FEATURE TRIMMING SAGA, summarized here for the
        # final state. Started at 85 features (after the v3.4 SSH/telnet/
        # auth-port additions). A permutation-importance sweep flagged
        # candidates scoring near-zero across ALL FOUR models
        # (Isolation Forest, LSTM-AE, DeepAnT, Stage 2) at once --
        # sparse/event-count features (watched-port counts, ARP/TLS-error
        # counts, the bruteforce features) were deliberately excluded from
        # consideration regardless of score, since permutation importance
        # has a proven blind spot for rare, concentrated signal (confirmed
        # when the bruteforce features scored near-zero here despite a
        # real, measured stage1_recall improvement of 44.7% -> 64.0%).
        #
        # Removed in two batches (20 features, 85 -> 65), then
        # systematically re-validated with full confirmation runs across
        # independent seed sets. Two categories showed real, reproducible
        # regressions from batch 2 specifically: dos and web. A third,
        # recon, later turned out to depend on batch 1.
        #
        # Root-caused via one-at-a-time and group isolation (NOT single-
        # feature permutation testing, which cannot see these -- every
        # one of the features below scored as an individually-safe trim
        # candidate, and were only found to matter through direct,
        # real-data restoration testing):
        #   - network_ports_all_count + network_packets_src_count: a
        #     genuine PAIRED interaction for dos -- neither alone
        #     recovered anything; both together recovered most of the
        #     gap. Restored first (v3.6).
        #   - network_http-status-2xx_count, network_http-uri-length_std_deviation,
        #     network_protocols_dst_count, network_tcp-bare-ack_count:
        #     this group of 4 recovered 68% of dos's REMAINING gap and
        #     86% of web's gap, together. Restored here (v3.7).
        #   - The full original batch-1 (10 features below) was needed
        #     for recon -- splitting it in half during isolation testing
        #     destroyed the effect entirely (both halves alone made recon
        #     WORSE than not restoring anything), meaning recon's fix is
        #     a wider interaction spanning most/all of these 10, not a
        #     small subgroup. Restored in full rather than chasing the
        #     exact minimal subset further (real diminishing returns).
        #
        # PERMANENTLY REMOVED (4 features, kept out -- never helped any
        # category in any restoration test): network_http-request_count,
        # network_ips_dst_count, network_tcp-flags-syn_count,
        # network_protocol-udp_dst_count.
        #
        # Final count: 85 - 4 = 81 features.
        'network_http-status-5xx_count', 'network_ip-flags_min',
        'network_tls-extension-count_std_deviation', 'network_tls-cipher-suite-count_std_deviation',
        'network_mss_std_deviation', 'network_tls-record-length_avg', 'network_tls-record-length_min',
        'network_fragmentation-score', 'network_protocol-icmp_dst_count', 'network_tls-record-length_max',
        'network_http-status-2xx_count', 'network_http-uri-length_std_deviation',
        'network_protocols_dst_count', 'network_tcp-bare-ack_count',
        # --- Original 35 features that survived the v3.4 re-reduction ---
        'network_protocol-icmp_count',
        'network_protocol-udp_count',
        'network_tcp-flags-ack_count', 'network_protocol-tcp_dst_count',
        'network_packets_all_count',
        'network_tcp-flags-rst_count',
        'network_ports_all_count',
        'network_packets_src_count',
        'network_mss_avg',
        'network_protocol-other_dst_count', 'network_interval-packets_max',
        'network_ip-length_avg', 'network_ip-length_min', 'network_ttl_min',
        'network_macs_src_count',
        'network_payload-length_std_deviation', 'network_ttl_std_deviation',
        'network_protocols_src_count',
        'network_ip-flags_avg', 'network_window-size_min',
        'log_data-ranges_min',
        'log_data-ranges_std_deviation', 'log_messages_count',
        'log_interval-messages_min', 'log_interval-messages_std_deviation',
        'log_interval-messages_max',
        # NOTE: window_index was REMOVED here after a permutation-importance
        # sweep found it to be, by a wide margin, the single most important
        # Stage 2 feature in EVERY category (dropping accuracy 39-48 points
        # when shuffled) -- a real red flag, since "which second of the
        # session this is" has no business mattering that much for genuine
        # attack-behavior classification. Investigation confirmed a
        # structural leak: dos/ddos/recon sessions are capped at
        # window_index<=62 (100% mutual overlap between them) while
        # bruteforce/malware/web run far longer (up to 302/244/997) --
        # window_index alone could distinguish the "short" group from the
        # "long" group purely from testbed session-duration differences,
        # zero real behavioral reasoning required. Same class of issue as
        # session_distinct_src_ips (see above), just a different mechanism.
        # Sequence models (LSTM-AE/DeepAnT) lose nothing real from this --
        # relative temporal order within their own 30-window lookback is
        # preserved by the sequence array structure itself, independent of
        # this column; only the absolute within-session position (the
        # actual leaky part) is gone.
        # --- New v3 features that survived redundancy checking (41) ---
        # TCP flag combinations
        'network_tcp-synack_count', 'network_tcp-half-open-score',
        # ARP semantics
        'network_arp-request_count', 'network_arp-reply_count',
        'network_arp-gratuitous_count', 'network_arp-malformed_count',
        # HTTP structure
        'network_http-response_count',
        'network_http-suspicious-ua_count', 'network_http-methods_all_count',
        # Attack-keyword signatures
        'network_cmdi-pattern_count', 'network_sqli-pattern_count',
        # TLS ClientHello fingerprint + malformed-parse tracking
        'network_tls-cipher-suite-count_avg',
        'network_tls-extension-count_max',
        'network_tls-parse-error_count',
        # v3.4: bruteforce-targeted additions -- SSH KEXINIT fingerprint
        # (the plaintext pre-encryption algorithm-list, same idea as TLS
        # ClientHello parsing, targeting the dictionary-ssh sub-technique),
        # telnet login-prompt hits (dictionary-telnet's own accessible
        # plaintext signal), and a protocol-agnostic auth-port
        # connection-attempt-rate counter covering both sub-techniques at
        # once. Deliberately NOT adding every TLS-style stat variant
        # (avg/max/min/std) for the KEX algorithm count -- given how few
        # KEXINIT messages a single window is likely to contain, most of
        # those would be redundant with each other, the same lesson
        # tonight's feature-trim sweep already taught about correlated
        # near-duplicate stats.
        'network_ssh-kexinit_count', 'network_ssh-kex-algorithm-count_avg',
        'network_telnet-login-prompt_count', 'network_auth-port-syn_count',
        # Watched/named-port hit counts
        'network_watched-postgres_count', 'network_watched-mqtt_count',
        'network_watched-http_count', 'network_watched-mysql_count',
        'network_watched-dns_count', 'network_watched-ssdp_count',
        'network_watched-ssh_count', 'network_watched-rdp_count',
        'network_watched-smtp_count', 'network_watched-ftp_count',
        'network_watched-mqtts_count', 'network_watched-https_count',
        'network_watched-elasticsearch_count', 'network_watched-rtsp_count',
        'network_watched-telnet_count', 'network_watched-http-alt_count',
        # Content-type cardinality
        'network_content-types_all_count',
        # --- session_distinct_src_ips / session_distinct_dst_macs were
        # REMOVED here after SHAP-driven investigation found both to be a
        # form of leakage/dead weight rather than real behavioral signal:
        #   - session_distinct_src_ips is broadcast identically to every
        #     row within a session (computed once per session, not per
        #     window), so for categories with FEW sessions (malware: 8
        #     sessions, only 8 distinct values; web: 5 sessions, only 5
        #     distinct values) its "diversity" is really just session
        #     *count*, not attacker behavior. malware's range (76-88) and
        #     web's range (68-80) overlap directly (76-80), and this one
        #     feature alone (SHAP value +18 to +25, an order of magnitude
        #     above every other feature) was confirmed via SHAP to be
        #     single-handedly causing genuine web zero-day windows to be
        #     misclassified as malware at 100% confidence.
        #   - session_distinct_dst_macs saturates near-constant (std=0.0
        #     for bruteforce and malware specifically -- literally zero
        #     variance, out of 45 known devices) since broadcast/background
        #     traffic touches nearly every device in nearly every session
        #     regardless of attack type, carrying ~zero information for
        #     most categories.
        # See notebook/conversation history around the SHAP explainability
        # work for the full investigation and per-category distribution
        # numbers that led to this removal.
        # --- Multi-scale rolling aggregates (computed at preprocessing time
        # by add_rolling_features -- short-term temporal context a single
        # 1-second window can't see) ---
        'rolling_2s_packets_sum', 'rolling_2s_ports_max',
        'rolling_5s_packets_sum', 'rolling_5s_ports_max',
        'rolling_10s_packets_sum', 'rolling_10s_ports_max',
    ])
    session_col: str = "session_id"
    label1_col: str = "label1"
    label_col: str = "label2"
    device_col: str = "device_mac"
    seq_len: int = 30
    stride: int = 5
    if_contamination: float = 0.05
    stage1_percentile: float = 65.0
    ks_alpha: float = 0.01
    ks_d_threshold: float = 0.35
    zds_threshold: float = 2.0
    min_class_confidence: float = 0.6

    # Stage 2 (classifier) hyperparameters -- previously hardcoded directly
    # inside Stage2Classifier.fit(), never exposed for tuning. Defaults
    # here match the original hardcoded values exactly, so nothing changes
    # for any existing run unless these are explicitly overridden.
    stage2_n_estimators: int = 300
    stage2_learning_rate: float = 0.05
    stage2_num_leaves: int = 63       # LightGBM-specific
    stage2_max_depth: int = 8         # XGBoost-specific
    # LightGBM-specific. Default "multiclass" is the standard softmax
    # objective -- every class's probability competes against every
    # other class's in one shared distribution. "multiclassova" (One-vs-
    # All) fits N independent binary classifiers instead, one per class,
    # untangling them from that shared competition. Worth comparing
    # directly against the default given bruteforce's very poor precision
    # (0.081 in the last no-holdout run) despite reasonable recall -- a
    # classic signature of a class "winning" the softmax competition too
    # easily on ambiguous windows. No effect on the XGBoost backend.
    stage2_objective: str = "multiclass"
    stage2_train_cap: int = 800_000
    benign_train_cap: int = 300_000
    benign_stage2_probe_cap: int = 300_000
    random_state: int = 42
