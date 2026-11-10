"""Interactive nmap-style network topology visualization.

Nodes = your 45 known devices. Edge darkness/thickness = aggregate traffic
volume between two devices (from the pipeline's own edges output).
Node color = how often the TRAINED MODEL itself currently flags that
device's traffic as an attack -- not the ground-truth label (which is
contaminated by the whole-pcap-labeling issue: every bystander device in
an attack pcap inherits the "attack" label even if it was never actually
targeted), but the cascade's own live judgment, aggregated across the
whole dataset. This is deliberately a "what would a live dashboard show"
view, not an evaluation metric.

Two real pieces of work:
  1. Fit ONE cascade (no zero-day holdout -- this isn't an evaluation,
     it's a monitoring snapshot) and score every row to get a genuine
     per-device attack-prevalence rate.
  2. Aggregate the edges files (already built by capstone_pipeline_v3.py)
     into a device-to-device traffic graph, converting peer_ip -> peer_mac
     via the KNOWN_DEVICES table and dropping any peer that isn't one of
     the 45 known devices (this also cleanly removes the Elasticsearch/
     CDN/APT background-noise traffic identified earlier in this project).

Output: an interactive .html file (pyvis) -- open it in any browser.
"""

import sys
import pathlib
_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import polars as pl

from iot_cascade.config import CascadeConfig
from iot_cascade.logging_setup import logger, set_all_seeds
from iot_cascade.preprocessing import DataPreprocessor
from iot_cascade.stage1 import ParallelScreener
from iot_cascade.stage2 import Stage2Classifier
from iot_cascade.meta_features import compute_stage1_row_scores, STAGE1_META_COLS

# ---------------------------------------------------------------------------
# Paths -- adjust if yours differ
# ---------------------------------------------------------------------------
DATA_PATH = str(_ROOT / "data" / "all_features_fused_v3.parquet")
ATTACK_EDGES_PATH = str(_ROOT / "data" / "all_attacks_network_edges.parquet")
BENIGN_EDGES_PATH = str(_ROOT / "data" / "all_benign_network_edges.parquet")
OUTPUT_HTML = "network_topology.html"
EPOCHS = 10
TOP_K_EDGES_PER_NODE = 2  # default sparsity -- lowered from 5; adjustable live via a slider in the page
TOP_K_LEVELS = [1, 2, 3, 5, 8, 15]  # precomputed levels the in-browser slider can switch between

# Same table used in capstone_pipeline_v3.py -- kept here too so this script
# doesn't depend on importing internals from the extraction pipeline.
KNOWN_DEVICES = {
    "28:87:ba:bd:c6:6c": ("router", "network", "192.168.1.1"),
    "e0:46:ee:21:56:18": ("switch", "network", "192.168.1.200"),
    "30:de:4b:e2:13:4e": ("ap", "network", "192.168.1.205"),
    "dc:a6:32:dc:28:46": ("mqtt-broker", "raspberry-pi", "192.168.1.193"),
    "dc:a6:32:dc:27:d4": ("edge1", "raspberry-pi", "192.168.1.195"),
    "e4:b9:7a:21:b2:f0": ("iiot-laptop", "laptop", "192.168.1.210"),
    "08:b6:1f:82:12:30": ("weather-sensor", "sensor", "192.168.1.10"),
    "08:b6:1f:84:66:78": ("water-sensor", "sensor", "192.168.1.11"),
    "f0:08:d1:ce:cf:0c": ("soil-sensor", "sensor", "192.168.1.12"),
    "08:b6:1f:81:d2:cc": ("steam-sensor", "sensor", "192.168.1.13"),
    "08:b6:1f:83:25:98": ("gas-sensor", "sensor", "192.168.1.14"),
    "f0:08:d1:ce:cf:c8": ("sound-sensor", "sensor", "192.168.1.15"),
    "08:b6:1f:82:27:d0": ("vibration-sensor", "sensor", "192.168.1.16"),
    "08:b6:1f:82:ee:c4": ("ultrasonic-sensor", "sensor", "192.168.1.17"),
    "8c:aa:b5:8a:a9:b4": ("light-sensor", "sensor", "192.168.1.18"),
    "08:b6:1f:82:ee:44": ("accelerometer-sensor", "sensor", "192.168.1.19"),
    "08:b6:1f:82:ef:30": ("proximity-collision-sensor", "sensor", "192.168.1.20"),
    "08:b6:1f:82:1c:3c": ("motion-sensor", "sensor", "192.168.1.21"),
    "08:b6:1f:82:2b:1c": ("rfid-sensor", "sensor", "192.168.1.22"),
    "08:b6:1f:82:ee:cc": ("flame-sensor", "sensor", "192.168.1.23"),
    "7c:94:9f:84:71:7e": ("yi-camera", "camera", "192.168.1.50"),
    "14:c9:cf:45:3e:ba": ("blurams-camera", "camera", "192.168.1.52"),
    "44:29:1e:5c:de:12": ("dekco-camera", "camera", "192.168.1.53"),
    "20:50:e7:f0:0a:04": ("liftmaster-camera", "camera", "192.168.1.54"),
    "dc:29:19:95:3a:79": ("geeni-camera", "camera", "192.168.1.55"),
    "00:09:18:6d:73:b9": ("wisenet-camera", "camera", "192.168.1.57"),
    "c4:dd:57:15:5c:2c": ("plug-all-cameras", "smart-plug", "192.168.1.80"),
    "c4:dd:57:0d:f2:76": ("plug-laptop", "smart-plug", "192.168.1.81"),
    "d4:a6:51:1f:f6:7c": ("plug-mqtt", "smart-plug", "192.168.1.82"),
    "d4:a6:51:1d:c0:ed": ("plug-rfid", "smart-plug", "192.168.1.83"),
    "d4:a6:51:22:03:99": ("plug-edge", "smart-plug", "192.168.1.84"),
    "d4:a6:51:1d:74:3a": ("plug-motion", "smart-plug", "192.168.1.85"),
    "d4:a6:51:20:91:f7": ("plug-flame", "smart-plug", "192.168.1.86"),
    "d4:a6:51:20:0e:3f": ("plug-proximity", "smart-plug", "192.168.1.87"),
    "d4:a6:51:79:68:75": ("plug-vibration", "smart-plug", "192.168.1.88"),
    "50:02:91:10:ac:d8": ("plug-cameras-yi", "smart-plug", "192.168.1.90"),
    "50:02:91:10:09:8f": ("plug-cameras-geeni", "smart-plug", "192.168.1.91"),
    "50:02:91:11:05:8c": ("plug-cameras-dekco", "smart-plug", "192.168.1.92"),
    "d4:a6:51:82:98:a8": ("plug-all-sensors", "smart-plug", "192.168.1.93"),
    "e4:5f:01:55:90:c1": ("attacker0-c2", "raspberry-pi", "192.168.1.100"),
    "dc:a6:32:c9:e6:f3": ("attacker1-bot", "raspberry-pi", "192.168.1.101"),
    "dc:a6:32:c9:e5:a3": ("attacker2-bot", "raspberry-pi", "192.168.1.102"),
    "dc:a6:32:c9:e4:c5": ("attacker3-bot", "raspberry-pi", "192.168.1.103"),
    "dc:a6:32:c9:e5:01": ("attacker4-bot", "raspberry-pi", "192.168.1.104"),
    "dc:a6:32:c9:e4:aa": ("attacker5-bot", "raspberry-pi", "192.168.1.105"),
}
IP_TO_MAC = {ip: mac for mac, (_, _, ip) in KNOWN_DEVICES.items()}

CATEGORY_SHAPE = {
    "network": "square", "raspberry-pi": "triangle", "laptop": "square",
    "sensor": "dot", "camera": "diamond", "smart-plug": "star",
}

ATTACKER_MACS = {
    "e4:5f:01:55:90:c1", "dc:a6:32:c9:e6:f3", "dc:a6:32:c9:e5:a3",
    "dc:a6:32:c9:e4:c5", "dc:a6:32:c9:e5:01", "dc:a6:32:c9:e4:aa",
}

# One fixed hue per attack family, used to color edges when a specific
# category is selected -- lets you build visual intuition for "what does
# a dos session's connection pattern look like" vs. "what does mitm look
# like" as you switch categories, rather than every view looking the same
# shade of gray. "all"/"unknown" stay neutral gray since they're meant as
# a baseline overview, not a specific attack's signature.
ATTACK_FAMILY_COLOR = {
    "all": (150, 150, 150), "unknown": (74, 144, 217),
    "dos": (231, 76, 60), "ddos": (230, 126, 34), "recon": (241, 196, 15),
    "mitm": (155, 89, 182), "bruteforce": (52, 152, 219), "malware": (233, 30, 99),
    "web": (46, 204, 113),
}


def build_device_prevalence(df: pl.DataFrame) -> pd.DataFrame:
    """Fits ONE cascade (no zero-day holdout) and scores every row to get
    each device's real attack-flagging rate, as the model itself would
    currently judge it -- not the (contaminated) ground-truth label.

    Returns the RAW per-row scored result (not just an aggregate), so the
    caller can cheaply derive both an overall rate AND per-category rates
    from this single expensive scoring pass, rather than re-fitting and
    re-scoring once per category.

    Returns:
        DataFrame with columns: device_mac, label2, is_attack_prediction
        (one row per scored window).
    """
    config = CascadeConfig()
    set_all_seeds(config.random_state)

    prep = DataPreprocessor(config)
    df = prep.clean(df)
    df = prep.assign_sessions(df)
    df = prep.add_session_cardinality(df)
    df = prep.add_rolling_features(df)
    prep.validate_features(df)

    prep.fit_scaler(df)

    benign_all = df.filter(pl.col(config.label1_col) == "benign")
    benign_shuffled = benign_all.sample(fraction=1.0, shuffle=True, seed=config.random_state)
    half = benign_shuffled.height // 2
    benign_for_stage1 = benign_shuffled.slice(0, half)
    if benign_for_stage1.height > config.benign_train_cap:
        benign_for_stage1 = benign_for_stage1.sample(n=config.benign_train_cap, seed=config.random_state)
    benign_for_stage1 = benign_for_stage1.sort([config.session_col, "window_index"])

    X_flat_benign_full = prep.transform(benign_for_stage1).astype(np.float32)
    benign_seq_df = benign_for_stage1.with_columns([
        pl.Series(c, X_flat_benign_full[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    X_seq_benign, anchor_pos_benign = prep.make_sequences_with_anchors(benign_seq_df)
    X_flat_benign = X_flat_benign_full[anchor_pos_benign]

    screener = ParallelScreener(config)
    logger.info("Fitting Stage 1 on the full benign baseline (no category held out)...")
    screener.fit(X_flat_benign, X_seq_benign.astype(np.float32), epochs=EPOCHS)

    benign_for_probe = benign_shuffled.slice(half, benign_shuffled.height - half)
    if benign_for_probe.height > config.benign_stage2_probe_cap:
        benign_for_probe = benign_for_probe.sample(n=config.benign_stage2_probe_cap, seed=config.random_state)
    probe_s1 = compute_stage1_row_scores(benign_for_probe, screener, prep, config)
    probe_flagged_mask = (
        (probe_s1["s1_if_score"] > screener.thresholds["isolation_forest"])
        | (probe_s1["s1_lstm_score"] > screener.thresholds["lstm_ae"])
        | (probe_s1["s1_deepant_score"] > screener.thresholds["deepant"])
    )
    flagged_benign_rows = benign_for_probe.filter(probe_flagged_mask)

    attack_all = df.filter(pl.col(config.label1_col) == "attack")
    if attack_all.height > config.stage2_train_cap:
        attack_all = attack_all.sample(n=config.stage2_train_cap, seed=config.random_state)
    stage2_train = pl.concat([attack_all, flagged_benign_rows], how="diagonal")
    stage2_train = stage2_train.sort([config.session_col, "window_index"])

    X_stage2_raw = prep.transform(stage2_train).astype(np.float32)
    y_stage2 = stage2_train.get_column(config.label_col).to_numpy()
    stage2_train_s1 = compute_stage1_row_scores(stage2_train, screener, prep, config)
    s1_train_feats = stage2_train_s1.select(STAGE1_META_COLS).to_numpy().astype(np.float32)
    X_stage2 = np.hstack([X_stage2_raw, s1_train_feats])

    clf = Stage2Classifier(config)
    logger.info("Fitting Stage 2 on ALL 7 categories (no holdout -- this is a dashboard, not an evaluation)...")
    clf.fit(X_stage2, y_stage2)

    # --- Score the WHOLE dataset (a large sample, for compute reasons) ---
    SCORE_SAMPLE_CAP = 1_000_000
    score_df = df if df.height <= SCORE_SAMPLE_CAP else df.sample(n=SCORE_SAMPLE_CAP, seed=config.random_state)
    score_df = score_df.sort([config.session_col, "window_index"])
    logger.info(f"Scoring {score_df.height:,} rows to compute per-device attack-flagging rate...")

    X_score = prep.transform(score_df).astype(np.float32)
    score_seq_df = score_df.with_columns([
        pl.Series(c, X_score[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    X_seq_score, anchor_pos_score = prep.make_sequences_with_anchors(score_seq_df)
    X_flat_score = X_score[anchor_pos_score]

    stage1_result = screener.score(X_flat_score, X_seq_score.astype(np.float32))
    score_s1 = compute_stage1_row_scores(score_df, screener, prep, config)
    s1_score_feats = score_s1.select(STAGE1_META_COLS).to_numpy().astype(np.float32)[anchor_pos_score]

    # Carry BOTH device_mac and label2 through the same anchor reindexing,
    # so per-category slicing afterward is a cheap groupby, not a re-score.
    device_macs_at_anchors = score_df.get_column("device_mac").to_numpy()[anchor_pos_score]
    label2_at_anchors = score_df.get_column(config.label_col).to_numpy()[anchor_pos_score]

    flagged_idx = stage1_result.index[stage1_result["stage1_flag"]].to_numpy()
    predicted_labels = np.full(len(device_macs_at_anchors), "unflagged", dtype=object)
    if len(flagged_idx) > 0:
        X_flagged = np.hstack([X_flat_score[flagged_idx], s1_score_feats[flagged_idx]])
        preds = clf.predict_proba(X_flagged)
        predicted_labels[flagged_idx] = preds["predicted_label"].to_numpy()

    result_df = pd.DataFrame({
        "device_mac": device_macs_at_anchors,
        "label2": label2_at_anchors,
        "predicted_label": predicted_labels,
    })
    result_df["is_attack_prediction"] = ~result_df["predicted_label"].isin(["unflagged", "unknown"])
    return result_df


def build_traffic_graph() -> pd.DataFrame:
    """Loads and aggregates the edges files into a device-to-device
    traffic-weight table, converting peer_ip -> peer_mac and dropping any
    peer that isn't one of the 45 known devices. Keeps label2 so callers
    can build per-attack-family edge sets from this single table.

    Returns:
        DataFrame with columns: mac_a, mac_b, label2, total_packets
        (deduplicated, undirected -- each physical device pair appears
        once PER category it occurred in).
    """
    attack_edges = pd.read_parquet(ATTACK_EDGES_PATH)
    benign_edges = pd.read_parquet(BENIGN_EDGES_PATH)
    edges = pd.concat([attack_edges, benign_edges], ignore_index=True)
    logger.info(f"Loaded {len(edges):,} raw edge records")

    edges["peer_mac"] = edges["peer_ip"].map(IP_TO_MAC)
    known_edges = edges.dropna(subset=["peer_mac"]).copy()
    logger.info(f"{len(known_edges):,} / {len(edges):,} edges are device-to-known-device "
                f"(rest were external traffic -- Elasticsearch/APT/CDN/etc, correctly excluded)")

    # Canonical undirected pair key -- A's row and B's row about the same
    # physical connection carry the SAME packets_total (A's out+in equals
    # B's in+out), so dedupe to one row per (pcap, pair) before summing
    # across pcaps, or traffic gets double-counted.
    known_edges["pair"] = known_edges.apply(
        lambda r: tuple(sorted([r["device_mac"], r["peer_mac"]])), axis=1
    )
    deduped = known_edges.groupby(["source_pcap", "pair", "label2"], as_index=False)["packets_total"].max()
    aggregated = deduped.groupby(["pair", "label2"], as_index=False)["packets_total"].sum()

    aggregated["mac_a"] = aggregated["pair"].apply(lambda p: p[0])
    aggregated["mac_b"] = aggregated["pair"].apply(lambda p: p[1])
    return aggregated[["mac_a", "mac_b", "label2", "packets_total"]].rename(columns={"packets_total": "total_packets"})


def top_k_filter(traffic: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Keeps an edge if it's among either endpoint's K heaviest
    connections -- standard graph sparsification. This is what actually
    cuts visual noise: a global cutoff can erase a low-traffic sensor's
    entire graph presence, while top-K guarantees every node keeps its
    own most meaningful connections regardless of its overall traffic scale.

    Args:
        traffic: DataFrame with mac_a, mac_b, total_packets (single category).
        k: How many of each node's heaviest edges to keep.

    Returns:
        The filtered subset of traffic.
    """
    if traffic.empty:
        return traffic
    keep_pairs = set()
    for mac in pd.concat([traffic["mac_a"], traffic["mac_b"]]).unique():
        involving = traffic[(traffic["mac_a"] == mac) | (traffic["mac_b"] == mac)]
        top = involving.nlargest(k, "total_packets")
        for _, row in top.iterrows():
            keep_pairs.add((row["mac_a"], row["mac_b"]))
    mask = traffic.apply(lambda r: (r["mac_a"], r["mac_b"]) in keep_pairs, axis=1)
    return traffic[mask]


def _node_color(rate: float) -> str:
    """White (0% flagged) -> dark red (100% flagged)."""
    green_blue = int(255 * (1 - rate))
    return f"rgb(255,{green_blue},{green_blue})"


def build_category_dataset(traffic_cat: pd.DataFrame, prevalence_cat: dict, top_k: int, category: str) -> dict:
    """Builds one category's {nodes, edges} dataset, vis-network-ready.

    Args:
        traffic_cat: This category's traffic rows (mac_a, mac_b, total_packets).
        prevalence_cat: dict of device_mac -> attack-flagged rate, for THIS
            category specifically (devices with no rows in this category
            default to 0.0 -- "never seen acting suspicious in this family").
        top_k: Passed through to top_k_filter.
        category: Which attack family this is -- selects the edge hue from
            ATTACK_FAMILY_COLOR.

    Returns:
        {"nodes": [...], "edges": [...]} -- plain-dict/list, JSON-serializable.
    """
    filtered = top_k_filter(traffic_cat, k=top_k)
    max_packets = filtered["total_packets"].max() if len(filtered) > 0 else 1
    r, g, b = ATTACK_FAMILY_COLOR.get(category, (150, 150, 150))

    nodes = []
    for mac, (name, dev_category, ip) in KNOWN_DEVICES.items():
        rate = prevalence_cat.get(mac, 0.0)
        is_attacker = mac in ATTACKER_MACS
        nodes.append({
            "id": mac, "label": name,
            "title": f"{name} ({ip})<br>attack-flagged: {rate:.1%}" + ("<br><b>known attacker device</b>" if is_attacker else ""),
            "color": {
                "background": _node_color(rate),
                "border": "#ffd700" if is_attacker else "#555555",
            },
            "borderWidth": 4 if is_attacker else 1,
            "shape": CATEGORY_SHAPE.get(dev_category, "dot"),
            "size": 14 + 12 * rate,
        })

    edges = []
    for _, row in filtered.iterrows():
        weight_norm = np.log1p(row["total_packets"]) / np.log1p(max_packets) if max_packets > 0 else 0
        alpha = 0.15 + 0.85 * weight_norm  # faint for light traffic, vivid for heavy -- never fully invisible
        edges.append({
            "from": row["mac_a"], "to": row["mac_b"],
            "value": float(1 + 8 * weight_norm),
            "color": f"rgba({r},{g},{b},{alpha:.3f})",
            "title": f"{row['total_packets']:,} packets total",
        })

    return {"nodes": nodes, "edges": edges}


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Network Topology</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body {{ background: #1a1a1a; color: white; font-family: sans-serif; margin: 0; }}
  #controls {{ padding: 12px; display: flex; gap: 24px; align-items: center; flex-wrap: wrap; }}
  #main {{ display: flex; }}
  #network {{ flex: 1; height: 800px; border-top: 1px solid #444; }}
  #legend {{ width: 240px; padding: 16px; border-top: 1px solid #444; border-left: 1px solid #444; font-size: 13px; }}
  #legend h4 {{ margin: 12px 0 6px 0; }}
  #legend .row {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; }}
  #legend .swatch {{ width: 14px; height: 14px; border-radius: 3px; display: inline-block; flex-shrink: 0; }}
  #legend .ring {{ width: 12px; height: 12px; border-radius: 50%; border: 3px solid #ffd700; display: inline-block; flex-shrink: 0; }}
  select {{ font-size: 15px; padding: 4px 8px; }}
  label {{ font-size: 14px; }}
</style>
</head>
<body>
<div id="controls">
  <div><label for="categorySelect">Attack family: </label>
  <select id="categorySelect">
    {options_html}
  </select></div>
  <div><label for="topKSelect">Top connections per device: </label>
  <select id="topKSelect">
    {k_options_html}
  </select></div>
</div>
<div id="main">
<div id="network"></div>
<div id="legend">
  <h4>Node shape = device category</h4>
  <div class="row"><span>&#9632;</span> Network infrastructure</div>
  <div class="row"><span>&#9650;</span> Raspberry Pi</div>
  <div class="row"><span>&#9679;</span> Sensor</div>
  <div class="row"><span>&#9670;</span> Camera</div>
  <div class="row"><span>&#9733;</span> Smart plug</div>

  <h4>Node fill = attack-flagged rate</h4>
  <div class="row"><span class="swatch" style="background:#ffffff;border:1px solid #888;"></span> Rarely flagged</div>
  <div class="row"><span class="swatch" style="background:#ff8080;"></span> Sometimes flagged</div>
  <div class="row"><span class="swatch" style="background:#ff0000;"></span> Frequently flagged</div>

  <h4>Node border</h4>
  <div class="row"><span class="ring"></span> Known attacker device</div>

  <h4>Edge color = attack family</h4>
  <div class="row"><span class="swatch" style="background:rgb(150,150,150);"></span> all / overview</div>
  <div class="row"><span class="swatch" style="background:rgb(74,144,217);"></span> unknown (benign)</div>
  <div class="row"><span class="swatch" style="background:rgb(231,76,60);"></span> dos</div>
  <div class="row"><span class="swatch" style="background:rgb(230,126,34);"></span> ddos</div>
  <div class="row"><span class="swatch" style="background:rgb(241,196,15);"></span> recon</div>
  <div class="row"><span class="swatch" style="background:rgb(155,89,182);"></span> mitm</div>
  <div class="row"><span class="swatch" style="background:rgb(52,152,219);"></span> bruteforce</div>
  <div class="row"><span class="swatch" style="background:rgb(233,30,99);"></span> malware</div>
  <div class="row"><span class="swatch" style="background:rgb(46,204,113);"></span> web</div>
  <div class="row" style="opacity:0.6; font-size:12px; margin-top:6px;">Edge opacity = traffic volume (faint = light, vivid = heavy)</div>
</div>
</div>
<script>
  const CATEGORY_DATA = {category_data_json};

  const container = document.getElementById("network");
  const options = {{
    nodes: {{ font: {{ color: "#ffffff", size: 16 }} }},
    physics: {{ barnesHut: {{ gravitationalConstant: -3000, springLength: 150 }} }},
    interaction: {{ hover: true }},
  }};

  let currentCategory = "{default_category}";
  let currentK = "{default_k}";

  function currentData() {{
    return CATEGORY_DATA[currentCategory][currentK];
  }}

  const network = new vis.Network(
    container,
    {{
      nodes: new vis.DataSet(currentData().nodes),
      edges: new vis.DataSet(currentData().edges),
    }},
    options
  );

  function refresh() {{
    const data = currentData();
    network.setData({{
      nodes: new vis.DataSet(data.nodes),
      edges: new vis.DataSet(data.edges),
    }});
  }}

  document.getElementById("categorySelect").addEventListener("change", function (e) {{
    currentCategory = e.target.value;
    refresh();
  }});

  document.getElementById("topKSelect").addEventListener("change", function (e) {{
    currentK = e.target.value;
    refresh();
  }});
</script>
</body>
</html>
"""


def main():
    import json

    df = pl.read_parquet(DATA_PATH)

    result_df = build_device_prevalence(df)
    traffic = build_traffic_graph()

    categories = ["all"] + sorted(c for c in traffic["label2"].unique() if c != "unknown") + ["unknown"]
    logger.info(f"Building {len(categories)} category views x {len(TOP_K_LEVELS)} top-K levels: "
                f"{categories} x {TOP_K_LEVELS}")

    category_data = {}
    for cat in categories:
        if cat == "all":
            traffic_cat = traffic
            prevalence_cat = result_df.groupby("device_mac")["is_attack_prediction"].mean().to_dict()
        else:
            traffic_cat = traffic[traffic["label2"] == cat]
            subset = result_df[result_df["label2"] == cat]
            prevalence_cat = subset.groupby("device_mac")["is_attack_prediction"].mean().to_dict() if len(subset) else {}

        category_data[cat] = {}
        for k in TOP_K_LEVELS:
            category_data[cat][str(k)] = build_category_dataset(traffic_cat, prevalence_cat, top_k=k, category=cat)
        n_edges_default = len(category_data[cat][str(TOP_K_EDGES_PER_NODE)]["edges"])
        logger.info(f"  [{cat}] {n_edges_default} edges at the default top-{TOP_K_EDGES_PER_NODE}")

    display_names = {"all": "All traffic (overview)", "unknown": "Benign (baseline)"}
    options_html = "\n".join(
        f'<option value="{cat}"{" selected" if cat == "all" else ""}>{display_names.get(cat, cat)}</option>'
        for cat in categories
    )
    k_options_html = "\n".join(
        f'<option value="{k}"{" selected" if k == TOP_K_EDGES_PER_NODE else ""}>{k}</option>'
        for k in TOP_K_LEVELS
    )

    html = HTML_TEMPLATE.format(
        options_html=options_html,
        k_options_html=k_options_html,
        category_data_json=json.dumps(category_data),
        default_category="all",
        default_k=TOP_K_EDGES_PER_NODE,
    )
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"Saved interactive topology to {OUTPUT_HTML} -- open it in a browser")


if __name__ == "__main__":
    main()
