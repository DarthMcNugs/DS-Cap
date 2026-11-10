"""
Fix for the duplicate-pcap bug: network_csvs_attack/ contains the same
underlying pcap data twice under two different parent-folder-prefixed
names (e.g. "Attack_attack_bruteforce_dictionary-ssh_ap.csv" from an
older run vs "bruteforce_attack_bruteforce_dictionary-ssh_ap.csv" from
the current recursive-glob run). This happened because the same pcap
files existed at two different folder depths at different points in
time, and safe_network_csv_name() prefixes the immediate parent folder
name -- so the same pcap content produced two different output
filenames across runs.

This script groups per-file CSVs by their "original basename" (the part
after the first "__"), and when duplicates are found, keeps only the
most recently modified file and deletes the rest. Then rebuilds
all_attacks_network_features.csv from the deduped set.

Run this BEFORE the fusion join.

Install: pip install pandas
"""

import os
import glob
import pandas as pd

PER_FILE_DIR = "network_csvs_attack"
COMBINED_OUTPUT_CSV = "all_attacks_network_features.csv"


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
    print(f"Found {len(dupe_groups)} original pcap basenames with multiple CSV copies:\n")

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
    nonzero_dupes = combined[dupe_check & (combined["network_packets_all_count"] != 0)]
    print(f"\nRemaining nonzero exact-duplicate rows after dedup: {len(nonzero_dupes):,}")
    if len(nonzero_dupes) == 0:
        print("Clean -- clear to proceed to fusion.")


if __name__ == "__main__":
    main()
