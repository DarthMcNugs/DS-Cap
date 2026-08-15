"""
NFStream-based flow feature extraction for DataSense raw PCAPs.

Start here: benign.tar.xz, since you already know its schema and have
a known-good overlap window (2025-09-09 14:09:40 to 15:09:39) to validate
against the original benign_samples_1sec.csv.

Install: pip install nfstream pandas
"""

import tarfile
import os
import pandas as pd

try:
    from nfstream import NFStreamer
except ImportError:
    raise ImportError("Run: pip install nfstream")

# ---- Config -- adjust paths for your machine ----
RAW_ARCHIVE = r"C:\Users\Owner\git\Capstone\Data\Raw\benign.tar.xz"
PCAP_MEMBER = "benign/benign_whole-network3.pcap"
EXTRACT_DIR = "temp_extract"
WINDOW_SECONDS = 1  # matches DataSense's finest native granularity
OUTPUT_CSV = "benign_network_features_reprocessed.csv"

# Known-good overlap window between your raw data and the original
# (possibly truncated) processed CSV -- use this to sanity-check your
# reprocessing before trusting it on the other ~11 hours.
OVERLAP_START = pd.Timestamp("2025-09-09T14:09:40.400000Z")
OVERLAP_END = pd.Timestamp("2025-09-09T15:09:39.400000Z")


def extract_pcap():
    pcap_path = os.path.join(EXTRACT_DIR, PCAP_MEMBER)
    if os.path.exists(pcap_path):
        print(f"Already extracted: {pcap_path}")
        return pcap_path
    with tarfile.open(RAW_ARCHIVE) as tar:
        tar.extract(PCAP_MEMBER, path=EXTRACT_DIR)
    print(f"Extracted to: {pcap_path}")
    return pcap_path


def run_nfstream(pcap_path):
    """
    Run NFStream over the pcap, producing one row per network flow.

    statistical_analysis=True adds packet-size and inter-arrival-time
    stats (bidirectional_mean_ps, bidirectional_stddev_ps, etc.) and TCP
    flag counts (bidirectional_syn_packets, bidirectional_rst_packets, ...).

    IMPORTANT: NFStream's default output does NOT include TTL or TCP
    window-size fields the way the original DataSense CSV does
    (network_ttl_avg, network_window-size_avg). Those likely require a
    custom NFPlugin reading raw packet headers, or a different tool
    entirely. Don't assume they'll appear -- check the printed column
    list below before writing the aggregation step, and treat this as
    an open question to resolve, not a solved one.
    """
    streamer = NFStreamer(
        source=pcap_path,
        statistical_analysis=True,
        idle_timeout=15,
        active_timeout=1800,
    )
    df = streamer.to_pandas()
    print(f"\nNFStream produced {len(df):,} flow records")
    print(f"\nFull column list ({len(df.columns)} columns):")
    for col in df.columns:
        print(f"  {col}")
    return df


def window_aggregate(flow_df, window_seconds=WINDOW_SECONDS):
    """
    Bucket flows into fixed time windows and compute per-window aggregates.

    This starter version only aggregates fields confirmed to exist in
    NFStream's default schema. Extend this once you've inspected the
    printed column list above and confirmed what's actually available
    (and resolved the TTL / window-size question).
    """
    df = flow_df.copy()
    df["window_start"] = (
        pd.to_datetime(df["bidirectional_first_seen_ms"], unit="ms")
        .dt.floor(f"{window_seconds}s")
    )

    agg = df.groupby("window_start").agg(
        flow_count=("id", "count"),
        total_packets=("bidirectional_packets", "sum"),
        total_bytes=("bidirectional_bytes", "sum"),
        mean_packet_size=("bidirectional_mean_ps", "mean"),
        stddev_packet_size=("bidirectional_stddev_ps", "mean"),
        syn_packets=("bidirectional_syn_packets", "sum"),
        unique_src_ips=("src_ip", "nunique"),
        unique_dst_ips=("dst_ip", "nunique"),
    ).reset_index()

    return agg


def compare_to_original(reprocessed, original_csv_path):
    """
    Load the original benign_samples_1sec.csv, restrict both datasets to
    the known overlap window, and print side-by-side summaries.

    This is a sanity check, not a guarantee of an exact match -- your
    aggregation logic and the original pipeline's may legitimately differ
    in windowing convention (e.g. window start vs. midpoint) or which
    flows get included. Look for roughly comparable *shape* (similar
    packet/flow volume trends), not identical numbers.
    """
    original = pd.read_csv(original_csv_path)
    original["timestamp_start"] = pd.to_datetime(original["timestamp_start"])

    orig_slice = original[
        (original["timestamp_start"] >= OVERLAP_START)
        & (original["timestamp_start"] <= OVERLAP_END)
    ]
    repro_slice = reprocessed[
        (reprocessed["window_start"] >= OVERLAP_START)
        & (reprocessed["window_start"] <= OVERLAP_END)
    ]

    print(f"\nOriginal CSV rows in overlap window:  {len(orig_slice):,}")
    print(f"Reprocessed rows in overlap window:   {len(repro_slice):,}")

    if "network_ttl_avg" in orig_slice.columns:
        print("\nOriginal network_ttl_avg summary:")
        print(orig_slice["network_ttl_avg"].describe())

    print("\nReprocessed total_packets summary:")
    print(repro_slice["total_packets"].describe())


if __name__ == "__main__":
    pcap_path = extract_pcap()
    flow_df = run_nfstream(pcap_path)

    windowed = window_aggregate(flow_df)
    windowed.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved reprocessed features to {OUTPUT_CSV}")

    # Uncomment once you've extracted the original CSV locally:
    # compare_to_original(windowed, "benign_samples_1sec.csv")