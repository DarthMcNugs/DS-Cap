"""
Polars-based multi-window reaggregation for DataSense network features.

Converts the completed 1-second master CSVs (benign + attacks) to Parquet
for fast repeated access, then generates coarser time windows (5-sec,
10-sec by default) via exact/near-exact statistical recombination --
NOT naive re-averaging of pre-computed per-second stats.

Why naive re-averaging is wrong: it treats zero-filled empty-second rows
(avg=0 when no traffic occurred) as equally-weighted data points, biasing
the coarser-window mean toward zero. It also silently loses the true
combined variance -- averaging pre-computed per-window std deviations
does not reconstruct the std deviation of the union.

Fix: packet-count-weighted pooled mean/variance, using a single-pass
formula (no join-back needed):

    N  = sum(n_i)
    S1 = sum(n_i * mean_i)               -> combined_mean = S1 / N
    S2 = sum(n_i * (var_i + mean_i^2))   -> combined_var  = S2/N - combined_mean^2

Exactness varies by field:
- network_packet-size_*: EXACT. Packet size is recorded for every packet
  that increments network_packets_all_count -- same weight, same n.
- network_ttl_*, network_payload-length_*: APPROXIMATE. Weight should be
  IP-packet count, not total packet count (some packets lack an IP
  layer). The original extraction script never persisted that narrower
  count to the final CSV, only packets_all_count. Close approximation
  when most traffic is IP, worse when it isn't.
- network_window-size_*: APPROXIMATE, same issue but for TCP-packet
  count specifically.
- network_ips_all_count / network_ports_all_count: BOUNDED, not exact.
  Unique counts can't be recombined without the original per-window ID
  sets, which were never retained (only counts were). max(sub-windows)
  is a valid LOWER bound; sum() is a valid UPPER bound. This script uses
  max as the default -- documented as an undercount.

If full exactness on the approximate fields is ever required, the
correct long-term fix is adding per-field sample counts (n_ip_packets,
n_tcp_packets) to the raw extraction script for any future runs -- not
attempted here since re-running the completed multi-gigabyte extraction
just for this would be expensive relative to the accuracy gain.

Install: pip install polars
"""

import polars as pl
from pathlib import Path

BENIGN_CSV = "benign_network_features_corrected.csv"
ATTACKS_CSV = "all_attacks_network_features.csv"
OUTPUT_DIR = Path("windowed_features")
COARSE_WINDOWS = [5, 10]  # seconds -- edit to add more granularities

GROUP_COLS_ATTACK = [
    "device_mac", "source_archive", "source_pcap",
    "label1", "label2", "label3", "label4", "target_device",
]
GROUP_COLS_BENIGN = ["device_mac"]  # benign output never carried label/source columns

# (field_prefix, weight_col, exact?) -- exact flag is documentation only,
# doesn't change behavior, just tracks which fields to trust fully.
POOLED_STAT_FIELDS = [
    ("network_packet-size", "network_packets_all_count", True),
    ("network_payload-length", "network_packets_all_count", False),
    ("network_ttl", "network_packets_all_count", False),
    ("network_window-size", "network_packets_all_count", False),
]

SUM_FIELDS = [
    "network_packets_all_count",
    "network_tcp-flags-syn_count", "network_tcp-flags-fin_count",
    "network_tcp-flags-ack_count", "network_tcp-flags-psh_count",
    "network_tcp-flags-rst_count",
]

BOUND_FIELDS = ["network_ips_all_count", "network_ports_all_count"]  # max = lower bound


def csv_to_parquet(csv_path, parquet_path):
    if Path(parquet_path).exists():
        print(f"Already exists: {parquet_path}")
        return
    print(f"Converting {csv_path} -> {parquet_path} ...")
    pl.scan_csv(csv_path).sink_parquet(parquet_path)
    print("Done.")


def add_coarse_window(lf: pl.LazyFrame, window_seconds: int) -> pl.LazyFrame:
    # window_index is contiguous per source_pcap starting at 0 (see the
    # extraction script), so integer division correctly buckets
    # consecutive 1-sec windows as long as source_pcap stays in the
    # group-by key -- it does, for the attack case.
    return lf.with_columns(
        (pl.col("window_index") // window_seconds).alias("coarse_window")
    )


def reaggregate(lf: pl.LazyFrame, group_cols: list[str], window_seconds: int) -> pl.LazyFrame:
    """
    Single-pass exact/near-exact reaggregation to a coarser window using
    the expanded pooled-variance identity (see module docstring).
    """
    lf = add_coarse_window(lf, window_seconds)
    full_group = group_cols + ["coarse_window"]

    agg_exprs = []
    for f in SUM_FIELDS:
        agg_exprs.append(pl.col(f).sum().alias(f))
    for f in BOUND_FIELDS:
        agg_exprs.append(pl.col(f).max().alias(f))  # lower-bound approximation

    for prefix, weight_col, _ in POOLED_STAT_FIELDS:
        n = pl.col(weight_col)
        mean_i = pl.col(f"{prefix}_avg")
        var_i = pl.col(f"{prefix}_std_deviation") ** 2

        agg_exprs.append(pl.col(f"{prefix}_max").max().alias(f"{prefix}_max"))
        agg_exprs.append(pl.col(f"{prefix}_min").min().alias(f"{prefix}_min"))
        agg_exprs.append(n.sum().alias(f"__N_{prefix}"))
        agg_exprs.append((n * mean_i).sum().alias(f"__S1_{prefix}"))
        agg_exprs.append((n * (var_i + mean_i ** 2)).sum().alias(f"__S2_{prefix}"))

    result = lf.group_by(full_group).agg(agg_exprs)

    finalize_exprs = []
    for prefix, _, _ in POOLED_STAT_FIELDS:
        N = pl.col(f"__N_{prefix}")
        combined_mean = pl.when(N > 0).then(pl.col(f"__S1_{prefix}") / N).otherwise(0.0)
        combined_var = pl.when(N > 0).then(
            (pl.col(f"__S2_{prefix}") / N) - combined_mean ** 2
        ).otherwise(0.0)
        # guard against tiny negative values from floating point error
        combined_var = pl.when(combined_var < 0).then(0.0).otherwise(combined_var)
        finalize_exprs.append(combined_mean.alias(f"{prefix}_avg"))
        finalize_exprs.append(combined_var.sqrt().alias(f"{prefix}_std_deviation"))

    result = result.with_columns(finalize_exprs)
    drop_cols = [c for c in result.columns if c.startswith("__")]
    return result.drop(drop_cols)


def generate_windows(parquet_path, group_cols, label, windows=COARSE_WINDOWS,
                      add_benign_label=False):
    OUTPUT_DIR.mkdir(exist_ok=True)
    lf = pl.scan_parquet(parquet_path)
    for w in windows:
        out_path = OUTPUT_DIR / f"{label}_{w}sec.parquet"
        if out_path.exists():
            print(f"Already exists: {out_path}")
            continue
        print(f"Generating {label} @ {w}sec ...")
        result = reaggregate(lf, group_cols, w).collect()
        if add_benign_label:
            result = result.with_columns(pl.lit("benign").alias("label1"))
        result.write_parquet(out_path)
        print(f"  wrote {len(result):,} rows -> {out_path}")


if __name__ == "__main__":
    csv_to_parquet(BENIGN_CSV, "benign_1sec.parquet")
    csv_to_parquet(ATTACKS_CSV, "attacks_1sec.parquet")

    generate_windows("attacks_1sec.parquet", GROUP_COLS_ATTACK, "attacks")
    generate_windows("benign_1sec.parquet", GROUP_COLS_BENIGN, "benign", add_benign_label=True)

    print("\nDone. Note: benign output only carries a label1='benign' column for "
          "schema alignment convenience -- it doesn't have label2/3/4/target_device "
          "the way attack output does. Handle that gap when actually concatenating "
          "the two for a training set.")