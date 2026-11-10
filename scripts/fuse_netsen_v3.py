"""Fuses the network and sensor lanes into a single dataset, one row per
device-window with both lanes' features present.

Rewritten from the original fuse_netsen.py (pandas/CSV) to Polars/Parquet:
the v3 pipeline's attack-network file alone is ~9.5 GB as CSV -- reading
that with pandas is slow and memory-heavy in a way the much smaller,
already-typed Parquet equivalent isn't. This also matches iot_cascade's
own stack (Polars throughout), so the fused output can be loaded directly
without a format conversion step.

Network is the LEFT/primary table (every device produces network traffic,
so every device-window has a network row) and sensor is joined onto it
(only 14 of 45 devices ever publish MQTT sensor telemetry, so most rows
will have null sensor columns after the join -- this is the same
structural, not-missing-at-random null pattern documented throughout this
project's EDA, not a bug).
"""

import polars as pl

# Network combined outputs got a _v3 suffix (schema changed -- TLS/ARP/HTTP/
# watched-port/malformed-packet columns added); sensor combined outputs did
# NOT (sensor lane's schema is unchanged from before v3).
NET_ATTACK_PATH = "all_attacks_network_features_v3.parquet"
NET_BENIGN_PATH = "all_benign_network_features_v3.parquet"
SENSOR_ATTACK_PATH = "all_attacks_sensor_features.parquet"
SENSOR_BENIGN_PATH = "all_benign_sensor_features.parquet"

OUT_PATH = "all_features_fused_v3.parquet"

# Columns present on BOTH lanes -- kept from the network side (the primary/
# complete lane), dropped from the sensor side before the join so the merge
# doesn't produce duplicate/suffixed columns for label/metadata fields that
# should be identical either way.
SHARED_META_COLS = [
    "label1", "label2", "label3", "label4", "label_full",
    "target_device", "device_name", "timestamp_start", "timestamp_end",
]


def load_and_prep(path: str, drop_cols: list[str] | None = None) -> pl.DataFrame:
    """Loads a Parquet lane file and floors window_start to whole seconds
    so it can be used as a join key against the other lane (sub-second
    timestamp jitter between the two lanes' own capture processes would
    otherwise prevent matches that should logically be the same window).

    window_start's dtype depends on how it was written: Parquet preserves
    whatever dtype the writer used, so if the extraction pipeline wrote it
    as a real timestamp column, it arrives here already as a Polars
    Datetime -- calling str.to_datetime() on that (which expects a string
    column) raises a SchemaError. Handle both cases explicitly rather than
    assuming one.
    """
    df = pl.read_parquet(path)
    if df.schema["window_start"] == pl.Utf8:
        df = df.with_columns(pl.col("window_start").str.to_datetime(time_zone="UTC"))
    elif df.schema["window_start"].time_zone is None:
        df = df.with_columns(pl.col("window_start").dt.replace_time_zone("UTC"))
    # Network and sensor lanes were built by different code paths (Scapy
    # packet timestamps vs. JSON-derived timestamps) and were found to
    # store window_start at different precisions (nanosecond vs.
    # millisecond) despite both being correctly UTC-tagged -- Polars
    # refuses to join across differing time units, so normalize both
    # lanes to the same precision explicitly rather than relying on them
    # already matching.
    df = df.with_columns(pl.col("window_start").dt.cast_time_unit("us"))
    df = df.with_columns(pl.col("window_start").dt.truncate("1s"))
    if drop_cols:
        df = df.drop([c for c in drop_cols if c in df.columns])
    return df


def dedupe_sensor(sensor: pl.DataFrame) -> pl.DataFrame:
    """Drops duplicate (device_mac, window_start) rows in the sensor lane,
    keeping the first -- guards against a device publishing more than one
    JSON record that both map to the same 1-second window, which would
    otherwise fan out the join (one network row matching multiple sensor
    rows) rather than producing a clean 1:1 (or 1:0) merge.
    """
    before = sensor.height
    sensor = sensor.unique(subset=["device_mac", "window_start"], keep="first")
    print(f"Sensor dedup: {before:,} -> {sensor.height:,}")
    return sensor


def fuse(net: pl.DataFrame, sensor: pl.DataFrame, label_source: str) -> pl.DataFrame:
    """Left-joins sensor features onto network features by (device_mac,
    window_start). Network rows with no matching sensor data get nulls in
    every sensor column -- expected for the 31 devices that never publish
    MQTT telemetry, and for windows where a telemetry-publishing device
    simply didn't report anything that particular second.
    """
    fused = net.join(sensor, on=["device_mac", "window_start"], how="left")
    fused = fused.with_columns(pl.lit(label_source).alias("source"))
    return fused


def main():
    net_attack = load_and_prep(NET_ATTACK_PATH)
    sensor_attack = load_and_prep(SENSOR_ATTACK_PATH, drop_cols=SHARED_META_COLS)
    net_benign = load_and_prep(NET_BENIGN_PATH)
    sensor_benign = load_and_prep(SENSOR_BENIGN_PATH, drop_cols=SHARED_META_COLS)

    sensor_attack = dedupe_sensor(sensor_attack)
    sensor_benign = dedupe_sensor(sensor_benign)

    fused_attack = fuse(net_attack, sensor_attack, "attack")
    fused_benign = fuse(net_benign, sensor_benign, "benign")

    # diagonal_relaxed (not plain diagonal) -- tolerates minor dtype
    # mismatches between the two lanes (e.g. one side inferring Int32,
    # the other Int64, for the same logical column) by upcasting rather
    # than raising, since the two lanes were extracted independently and
    # aren't guaranteed to infer identical dtypes for every column.
    fused_all = pl.concat([fused_attack, fused_benign], how="diagonal_relaxed")

    print("Attack rows:", fused_attack.height, "vs net_attack:", net_attack.height)
    print("Benign rows:", fused_benign.height, "vs net_benign:", net_benign.height)
    print("Total fused rows:", fused_all.height)
    print("Rows with sensor data matched:", fused_all["log_messages_count"].is_not_null().sum())
    print("label2 distribution:\n", fused_all["label2"].value_counts().sort("count", descending=True))

    fused_all.write_parquet(OUT_PATH)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
