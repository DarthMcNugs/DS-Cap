"""
Same fix as dedupe_network_csvs.py, applied to sensor_csvs_attack/.
Groups per-file CSVs by their original basename (stripping the
"<parentfolder>__" prefix), keeps only the most recently modified copy
when duplicates exist, deletes the rest, and rebuilds
all_attacks_sensor_features.csv.

Run this before the fusion join, alongside the network-side dedupe.

Install: pip install pandas
"""

import os
import glob
import pandas as pd

PER_FILE_DIR = "sensor_csvs_attack"
COMBINED_OUTPUT_CSV = "all_attacks_sensor_features.csv"


def original_basename(csv_path):
    base = os.path.splitext(os.path.basename(csv_path))[0]
    if "__" in base:
        return base.split("__", 1)[-1]
    return base


def main():
    csv_paths = sorted(glob.glob(os.path.join(PER_FILE_DIR, "*.csv")))
    print(f"Found {len(csv_paths):,} per-file CSVs in {PER_FILE_DIR}/")

    groups = {}
    for p in csv_paths:
        key = original_basename(p)
        groups.setdefault(key, []).append(p)

    dupe_groups = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"Found {len(dupe_groups)} original json basenames with multiple CSV copies:\n")

    to_delete = []
    for key, paths in dupe_groups.items():
        paths_with_mtime = [(p, os.path.getmtime(p)) for p in paths]
        paths_with_mtime.sort(key=lambda x: x[1], reverse=True)
        keep_path, keep_mtime = paths_with_mtime[0]
        print(f"  {key}:")
        for p, mtime in paths_with_mtime:
            marker = "KEEP" if p == keep_path else "DELETE"
            print(f"    [{marker}] {p}  (modified {pd.Timestamp(mtime, unit='s')})")
            if marker == "DELETE":
                to_delete.append(p)

    if not to_delete:
        print("\nNo duplicate-basename groups found -- nothing to delete.")
    else:
        print(f"\nDeleting {len(to_delete)} stale duplicate CSVs...")
        for p in to_delete:
            os.remove(p)
        print("Done.")

    print("\nRebuilding combined CSV from deduped per-file CSVs...")
    remaining_csvs = sorted(glob.glob(os.path.join(PER_FILE_DIR, "*.csv")))
    print(f"{len(remaining_csvs):,} per-file CSVs remain")

    all_dfs = [pd.read_csv(p) for p in remaining_csvs]
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(COMBINED_OUTPUT_CSV, index=False)
    print(f"Saved {COMBINED_OUTPUT_CSV} ({len(combined):,} rows)")

    dupe_check = combined.duplicated(keep=False)
    print(f"\nRemaining exact-duplicate rows after dedup: {int(dupe_check.sum()):,}")
    if int(dupe_check.sum()) == 0:
        print("Clean -- clear to proceed to fusion.")


if __name__ == "__main__":
    main()
