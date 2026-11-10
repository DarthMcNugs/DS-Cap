"""
Combined capstone feature-extraction pipeline: network (pcap) + sensor (MQTT
JSON) lanes, for BOTH attack and benign data, all in one script with
consistent naming.

Assumes all .tar.xz archives have already been extracted to disk (loose
.pcap and .json files, possibly in nested category subfolders like
Attack\\dos\\dos\\*.pcap). No tarfile handling -- both lanes do a plain
recursive glob for their respective file types.

Naming convention (consistent across all four outputs):
  all_attacks_network_features.csv
  all_benign_network_features.csv
  all_attacks_sensor_features.csv
  all_benign_sensor_features.csv

Per-file intermediate CSVs go into clearly separated folders so attack and
benign per-file outputs never get concatenated together by accident:
  network_csvs_attack/
  network_csvs_benign/
  sensor_csvs_attack/
  sensor_csvs_benign/

Both lanes use the SAME filename-based label parser (parse_label_from_filename)
so label1/label2/label3/label4/target_device columns are consistent and
directly comparable between the network and sensor feature tables at
fusion-join time.

Worker count: effective_workers = min(MAX_WORKERS, len(tasks)) -- uses the
full MAX_WORKERS whenever there are at least that many pending tasks. (An
earlier version divided len(tasks) by 3 first, which meant you needed 18+
pending tasks just to reach 6 workers -- with only a few files left to
process, it silently fell back to 1 worker. That's fixed here.)

After extraction, runs a validation pass (row counts, label1 breakdown,
null rates, unique device_mac counts, window_start ranges, approx
duplicate rows) and writes csv_summary_report.md so you can confirm
everything was built correctly before doing the fusion join.

v3 additions (on top of v2's payload-length fix):
  1. HTTP payload signal -- cheap prefix/keyword checks (NOT a full HTTP
     parse, NOT raw payload storage) against any TCP packet carrying a
     small Raw payload: request method + URI length, response status
     class (2xx/4xx/5xx), and coarse SQLi/XSS/command-injection keyword
     counts. Targets the `web` attack category, which has shown very low
     Stage 1 recall throughout modeling -- web attacks are payload-driven,
     and no prior feature captured payload content at all.
  2. ARP semantics -- op-code (request vs. reply) and gratuitous-ARP
     detection (psrc == pdst), not just raw ARP packet counts. Targets
     `mitm` (arp-spoofing, ip-spoofing, impersonation), consistently the
     weakest Stage 2 class in modeling.
  3. TCP flag COMBINATIONS -- SYN-only, SYN+ACK, and bare-ACK counts (you
     already tracked individual flag bits, but never their co-occurrence),
     plus a derived half-open-connection ratio. Targets the persistent
     dos/ddos/recon cross-confusion seen in every modeling run to date.
  All three are added as per-window COUNTS/rare-set-cardinality features,
  matching the existing schema's shape -- no raw payload text or per-packet
  detail is ever stored, only aggregated counters, consistent with every
  other feature in this pipeline.

Install: pip install pandas scapy
"""

import os
import re
import glob
import json
import time
import datetime
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from scapy.all import PcapReader

# ---------------------------------------------------------------------------
# Config -- adjust these paths for your machine
# ---------------------------------------------------------------------------

RAW_DIR = os.environ.get("CASCADE_RAW", "./raw")  # extracted DataSense archives: <RAW_DIR>/Attack, <RAW_DIR>/Benign
NETWORK_ATTACK_DIR = os.path.join(RAW_DIR, "Attack")
NETWORK_BENIGN_DIR = os.path.join(RAW_DIR, "Benign")

SENSOR_ATTACK_DIR = NETWORK_ATTACK_DIR
SENSOR_BENIGN_DIR = NETWORK_BENIGN_DIR

WINDOW_SECONDS = 1
MAX_WORKERS = 6

ORIGINAL_CSV_PATH = (
    os.environ.get("CASCADE_BENIGN_ORIG", "benign_samples_1sec.csv")
)

# v3 uses new folder/file names for the SAME reason v2 did -- the per-file
# CSV existing is what makes a pcap get SKIPPED (resume-safety), so reusing
# v2's folders would silently skip every file and you'd get zero new HTTP/
# ARP/TCP-flag-combo columns. This forces a full fresh extraction while
# leaving your v2 outputs untouched.
NETWORK_PER_FILE_DIRS = {"attack": "network_csvs_attack_v3", "benign": "network_csvs_benign_v3"}
SENSOR_PER_FILE_DIRS = {"attack": "sensor_csvs_attack_v3", "benign": "sensor_csvs_benign_v3"}

NETWORK_COMBINED_CSVS = {
    "attack": "all_attacks_network_features_v3.csv",
    "benign": "all_benign_network_features_v3.csv",
}
SENSOR_COMBINED_CSVS = {
    "attack": "all_attacks_sensor_features.csv",
    "benign": "all_benign_sensor_features.csv",
}

SUMMARY_MD = "csv_summary_report.md"


DEVICE_KEY_CSV = "device_key.csv"
NETWORK_EDGES_CSVS = {
    "attack": "all_attacks_network_edges.csv",
    "benign": "all_benign_network_edges.csv",
}
NETWORK_PORT_EDGES_CSVS = {
    "attack": "all_attacks_network_port_edges.csv",
    "benign": "all_benign_network_port_edges.csv",
}


# v3.3: authoritative device roster from the DataSense paper's published
# device table -- (device_name, category, role, ip) per MAC. This REPLACES
# the original CSV-derived approach as the source of truth. The CSV-derived
# set was found to be MISSING all 6 Attacker devices (192.168.1.100-105):
# since those MACs never appeared in known_macs, every packet where an
# attacker device was the SOURCE (not just the target) was silently
# filtered out of every extraction run before this fix -- meaning attacker-
# perspective traffic was never represented in the modeled dataset at all,
# only the victim-side view of each attack.
KNOWN_DEVICES = {
    "28:87:ba:bd:c6:6c": ("router", "network", "router", "192.168.1.1"),
    "e0:46:ee:21:56:18": ("switch", "network", "switch", "192.168.1.200"),
    "30:de:4b:e2:13:4e": ("ap", "network", "ap", "192.168.1.205"),
    "dc:a6:32:dc:28:46": ("mqtt-broker", "raspberry-pi", "mqtt_broker", "192.168.1.193"),
    "dc:a6:32:dc:27:d4": ("edge1", "raspberry-pi", "edge_device", "192.168.1.195"),
    "e4:b9:7a:21:b2:f0": ("iiot-laptop", "laptop", "capturer", "192.168.1.210"),
    "08:b6:1f:82:12:30": ("weather-sensor", "sensor", "sensor", "192.168.1.10"),
    "08:b6:1f:84:66:78": ("water-sensor", "sensor", "sensor", "192.168.1.11"),
    "f0:08:d1:ce:cf:0c": ("soil-sensor", "sensor", "sensor", "192.168.1.12"),
    "08:b6:1f:81:d2:cc": ("steam-sensor", "sensor", "sensor", "192.168.1.13"),
    "08:b6:1f:83:25:98": ("gas-sensor", "sensor", "sensor", "192.168.1.14"),
    "f0:08:d1:ce:cf:c8": ("sound-sensor", "sensor", "sensor", "192.168.1.15"),
    "08:b6:1f:82:27:d0": ("vibration-sensor", "sensor", "sensor", "192.168.1.16"),
    "08:b6:1f:82:ee:c4": ("ultrasonic-sensor", "sensor", "sensor", "192.168.1.17"),
    "8c:aa:b5:8a:a9:b4": ("light-sensor", "sensor", "sensor", "192.168.1.18"),
    "08:b6:1f:82:ee:44": ("accelerometer-sensor", "sensor", "sensor", "192.168.1.19"),
    "08:b6:1f:82:ef:30": ("proximity-collision-sensor", "sensor", "sensor", "192.168.1.20"),
    "08:b6:1f:82:1c:3c": ("motion-sensor", "sensor", "sensor", "192.168.1.21"),
    "08:b6:1f:82:2b:1c": ("rfid-sensor", "sensor", "sensor", "192.168.1.22"),
    "08:b6:1f:82:ee:cc": ("flame-sensor", "sensor", "sensor", "192.168.1.23"),
    "7c:94:9f:84:71:7e": ("yi-camera", "camera", "camera", "192.168.1.50"),
    "14:c9:cf:45:3e:ba": ("blurams-camera", "camera", "camera", "192.168.1.52"),
    "44:29:1e:5c:de:12": ("dekco-camera", "camera", "camera", "192.168.1.53"),
    "20:50:e7:f0:0a:04": ("liftmaster-camera", "camera", "camera", "192.168.1.54"),
    "dc:29:19:95:3a:79": ("geeni-camera", "camera", "camera", "192.168.1.55"),
    "00:09:18:6d:73:b9": ("wisenet-camera", "camera", "camera", "192.168.1.57"),
    "c4:dd:57:15:5c:2c": ("plug-all-cameras", "smart-plug", "smart_plug", "192.168.1.80"),
    "c4:dd:57:0d:f2:76": ("plug-laptop", "smart-plug", "smart_plug", "192.168.1.81"),
    "d4:a6:51:1f:f6:7c": ("plug-mqtt", "smart-plug", "smart_plug", "192.168.1.82"),
    "d4:a6:51:1d:c0:ed": ("plug-rfid", "smart-plug", "smart_plug", "192.168.1.83"),
    "d4:a6:51:22:03:99": ("plug-edge", "smart-plug", "smart_plug", "192.168.1.84"),
    "d4:a6:51:1d:74:3a": ("plug-motion", "smart-plug", "smart_plug", "192.168.1.85"),
    "d4:a6:51:20:91:f7": ("plug-flame", "smart-plug", "smart_plug", "192.168.1.86"),
    "d4:a6:51:20:0e:3f": ("plug-proximity", "smart-plug", "smart_plug", "192.168.1.87"),
    "d4:a6:51:79:68:75": ("plug-vibration", "smart-plug", "smart_plug", "192.168.1.88"),
    "50:02:91:10:ac:d8": ("plug-cameras-yi", "smart-plug", "smart_plug", "192.168.1.90"),
    "50:02:91:10:09:8f": ("plug-cameras-geeni", "smart-plug", "smart_plug", "192.168.1.91"),
    "50:02:91:11:05:8c": ("plug-cameras-dekco", "smart-plug", "smart_plug", "192.168.1.92"),
    "d4:a6:51:82:98:a8": ("plug-all-sensors", "smart-plug", "smart_plug", "192.168.1.93"),
    # Attackers -- previously missing entirely from known_macs.
    "e4:5f:01:55:90:c1": ("attacker0-c2", "raspberry-pi", "attacker_c2", "192.168.1.100"),
    "dc:a6:32:c9:e6:f3": ("attacker1-bot", "raspberry-pi", "attacker_bot", "192.168.1.101"),
    "dc:a6:32:c9:e5:a3": ("attacker2-bot", "raspberry-pi", "attacker_bot", "192.168.1.102"),
    "dc:a6:32:c9:e4:c5": ("attacker3-bot", "raspberry-pi", "attacker_bot", "192.168.1.103"),
    "dc:a6:32:c9:e5:01": ("attacker4-bot", "raspberry-pi", "attacker_bot", "192.168.1.104"),
    "dc:a6:32:c9:e4:aa": ("attacker5-bot", "raspberry-pi", "attacker_bot", "192.168.1.105"),
}


def get_known_devices(original_csv_path=ORIGINAL_CSV_PATH):
    """Builds the known-device MAC set and MAC->name lookup.

    v3.3: KNOWN_DEVICES (the paper-derived table above) is now the
    authoritative source, not the original processed CSV. The CSV is still
    loaded, but ONLY as a cross-check -- any MAC present in one source but
    not the other is printed as a warning rather than either source
    silently overriding the other. This is what surfaced the missing-
    attacker-devices issue in the first place, and keeps surfacing similar
    discrepancies automatically if the two sources ever disagree again.

    Args:
        original_csv_path: Path to the original processed CSV, used only
            for the cross-check comparison -- failure to load it is a
            warning, not a fatal error, since KNOWN_DEVICES alone is
            sufficient to run.

    Returns:
        Tuple of (known_macs: set[str], mac_to_name: dict[str, str]).
    """
    macs = set(KNOWN_DEVICES.keys())
    mac_to_name = {mac: info[0] for mac, info in KNOWN_DEVICES.items()}
    print(f"Loaded {len(macs)} known device MACs from KNOWN_DEVICES (paper-derived table).")

    try:
        df = pd.read_csv(original_csv_path, usecols=["device_mac", "device_name"])
        df["device_mac"] = df["device_mac"].str.lower()
        csv_macs = set(df["device_mac"].unique())

        missing_from_csv = macs - csv_macs
        missing_from_table = csv_macs - macs
        if missing_from_csv:
            print(f"  NOTE: {len(missing_from_csv)} MAC(s) in KNOWN_DEVICES but not seen in the "
                  f"original CSV: {sorted(missing_from_csv)}")
        if missing_from_table:
            print(f"  WARNING: {len(missing_from_table)} MAC(s) in the original CSV but NOT in "
                  f"KNOWN_DEVICES -- these will be EXCLUDED from this run: {sorted(missing_from_table)}")
        if not missing_from_csv and not missing_from_table:
            print("  Cross-check OK: KNOWN_DEVICES and original CSV agree exactly.")
    except Exception as e:
        print(f"  NOTE: could not cross-check against original CSV ({e}) -- proceeding with KNOWN_DEVICES only.")

    return macs, mac_to_name


def parse_label_from_filename(path):
    """
    Shared label convention for BOTH network (pcap filenames) and sensor
    (json filenames): data_type_category_attackname_device. Strips a
    leading "<parentfolder>__" prefix if present (from the collision-safe
    naming used by both lanes) before parsing.
    """
    base = os.path.splitext(os.path.basename(path))[0]
    if "__" in base:
        base = base.split("__", 1)[-1]
    label_full = base  # the filename-derived string before splitting into label1-4
    parts = base.split("_")
    if len(parts) < 4:
        # Still try to detect benign from the first token rather than
        # defaulting every short filename to "unknown" -- DataSense's
        # benign session file (e.g. "benign_whole-network3") legitimately
        # has fewer than 4 underscore-separated parts. This is the same
        # fix already made once in shared_utils.py -- it didn't propagate
        # here because this script has its own inline copy of the parser
        # instead of importing that module. Worth fixing that duplication,
        # not just this one instance of the bug.
        data_type = parts[0] if parts else "unknown"
        label1 = "benign" if data_type == "benign" else "unknown"
        return {"label1": label1, "label2": "unknown", "label3": "unknown",
                "label4": "unknown", "target_device": "unknown", "label_full": label_full}
    data_type = parts[0]
    category = parts[1]
    device = parts[-1]
    attack_name = "_".join(parts[2:-1])
    return {
        "label1": "attack" if data_type == "attack" else "benign",
        "label2": category,
        "label3": attack_name,
        "label4": f"{category}_{attack_name}",
        "target_device": device,
        "label_full": label_full,
    }


# ---------------------------------------------------------------------------
# Network lane (packet-level, dense-filled across all known MACs)
# ---------------------------------------------------------------------------

def _new_net_stat():
    return {"n": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None}


def _update_net_stat(stat, value):
    stat["n"] += 1
    stat["sum"] += value
    stat["sum_sq"] += value * value
    stat["min"] = value if stat["min"] is None else min(stat["min"], value)
    stat["max"] = value if stat["max"] is None else max(stat["max"], value)


def _finalize_net_stat(stat):
    if stat["n"] == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = stat["sum"] / stat["n"]
    var = max(stat["sum_sq"] / stat["n"] - mean * mean, 0.0)
    return mean, stat["max"], stat["min"], var ** 0.5


# ---------------------------------------------------------------------------
# v3: cheap payload-content signal (HTTP structure + coarse attack
# keywords). Deliberately NOT a full HTTP parse and NOT a real WAF -- just
# fast prefix/substring checks producing per-window COUNTS, matching the
# shape of every other feature in this pipeline. Raw payload text is never
# stored anywhere; only these derived counts survive past the per-packet
# check.
# ---------------------------------------------------------------------------

HTTP_METHODS = ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH", "CONNECT", "TRACE")
_HTTP_STATUS_RE = re.compile(r"^HTTP/\d\.\d (\d{3})")

# Coarse, deliberately simple substring keyword lists -- not a precise
# signature set. The goal is a cheap, differentiating per-window count
# feature (checked against potentially millions of packets), not accurate
# attack classification. False positives/negatives are expected and fine
# here since this feeds a model, not a blocking decision.
SQLI_KEYWORDS = ("' or '", "' or 1=1", "union select", "-- ", "; drop table", "' or '1'='1")
XSS_KEYWORDS = ("<script", "javascript:", "onerror=", "onload=", "<img src=x")
CMDI_KEYWORDS = ("; wget ", "; curl ", "$(", "`;", "| nc ", "; cat /etc/passwd", "&& ")
SUSPICIOUS_UA_KEYWORDS = ("sqlmap", "nikto", "nmap", "masscan", "python-requests", "gobuster", "dirbuster")


def _parse_http_payload(text):
    """Cheap HTTP request/response line detection from a decoded payload
    prefix -- no full HTTP parsing. Returns None if this doesn't look like
    an HTTP request or status line at all.

    Args:
        text: The packet's Raw payload, decoded (errors ignored).

    Returns:
        None, or a dict with is_request/is_response, method, uri_len,
        status_class (2/4/5, from the status code's leading digit), and
        suspicious_ua (True if a known scanning-tool User-Agent substring
        was found anywhere in the payload).
    """
    first_line_end = text.find("\r\n")
    first_line = text[:first_line_end] if first_line_end != -1 else text[:200]

    for method in HTTP_METHODS:
        if first_line.startswith(method + " "):
            parts = first_line.split(" ")
            uri = parts[1] if len(parts) > 1 else ""
            text_lower = text.lower()
            suspicious_ua = any(kw in text_lower for kw in SUSPICIOUS_UA_KEYWORDS)
            return {
                "is_request": True, "is_response": False,
                "method": method, "uri_len": len(uri),
                "status_class": None, "suspicious_ua": suspicious_ua,
            }

    m = _HTTP_STATUS_RE.match(first_line)
    if m:
        code = int(m.group(1))
        return {
            "is_request": False, "is_response": True,
            "method": None, "uri_len": None,
            "status_class": code // 100, "suspicious_ua": False,
        }

    return None


def _scan_attack_signatures(text):
    """Coarse keyword-based counts for SQLi/XSS/command-injection-like
    payload content. One increment per category per packet (not per
    keyword match within the packet) -- a per-window COUNT feature, not a
    detailed classifier.

    Args:
        text: The packet's Raw payload, decoded (errors ignored).

    Returns:
        Dict with "sqli", "xss", "cmdi" keys, each 0 or 1.
    """
    text_lower = text.lower()
    return {
        "sqli": 1 if any(kw in text_lower for kw in SQLI_KEYWORDS) else 0,
        "xss": 1 if any(kw in text_lower for kw in XSS_KEYWORDS) else 0,
        "cmdi": 1 if any(kw in text_lower for kw in CMDI_KEYWORDS) else 0,
    }


# ---------------------------------------------------------------------------
# v3.1: cheap TLS metadata extraction. Byte-level inspection of the `web`
# category's actual attack traffic confirmed it runs entirely over TLS
# (record headers 0x14/0x15/0x16/0x17 with version 0x03xx), across every
# technique (sql-injection, sql-injection-blind, xss, command-injection,
# backdoor-upload) -- so HTTP payload content is genuinely unrecoverable
# for this dataset's web attacks. TLS still leaks real metadata before
# encryption begins, though: record TYPE (visible on every record, even
# encrypted ones), and, for ClientHello messages specifically, the SNI
# hostname, cipher suite count, and extension count -- all sent in
# plaintext as part of the handshake by design.
#
# This is a best-effort, single-packet parser: it does NOT perform TCP
# reassembly, so a ClientHello split across multiple packets (rare in
# practice -- most fit in one packet well under typical MTU) won't be
# fully parsed. This matches the rest of this pipeline's per-packet
# design philosophy rather than adding flow-level state tracking.
# ---------------------------------------------------------------------------

_TLS_CONTENT_TYPES = {0x14: "change_cipher_spec", 0x15: "alert", 0x16: "handshake", 0x17: "application_data"}
_TLS_HANDSHAKE_TYPES = {0x01: "client_hello", 0x02: "server_hello", 0x0b: "certificate"}


def _parse_tls_record(raw_bytes):
    """Cheap, best-effort TLS record inspection.

    Reads the 5-byte TLS record header (content type, version, length) on
    every packet that looks like a TLS record. For records that are a
    ClientHello contained entirely within this one packet, also extracts
    SNI hostname, cipher suite count, and extension count from the
    plaintext handshake body.

    Args:
        raw_bytes: The packet's Raw payload bytes.

    Returns:
        None if this doesn't look like a TLS record at all. Otherwise a
        dict with content_type, handshake_type (None unless this is a
        handshake record), sni, n_cipher_suites, n_extensions (the latter
        three None unless this is a fully-parseable ClientHello).
    """
    if len(raw_bytes) < 5:
        return None
    content_type = raw_bytes[0]
    version_major = raw_bytes[1]
    if version_major != 0x03 or content_type not in _TLS_CONTENT_TYPES:
        return None

    info = {
        "content_type": content_type,
        "handshake_type": None,
        "sni": None,
        "n_cipher_suites": None,
        "n_extensions": None,
        "parse_error": False,
    }

    if content_type != 0x16 or len(raw_bytes) < 6:
        return info

    handshake_type = raw_bytes[5]
    info["handshake_type"] = handshake_type
    if handshake_type != 0x01:  # only ClientHello is parsed further
        return info

    try:
        pos = 5 + 4          # record header (5) + handshake header (4: type + 3-byte length)
        pos += 2              # client_version
        pos += 32             # random
        session_id_len = raw_bytes[pos]; pos += 1 + session_id_len
        cipher_suites_len = int.from_bytes(raw_bytes[pos:pos + 2], "big"); pos += 2
        info["n_cipher_suites"] = cipher_suites_len // 2
        pos += cipher_suites_len
        compression_len = raw_bytes[pos]; pos += 1 + compression_len
        if pos + 2 > len(raw_bytes):
            return info
        extensions_len = int.from_bytes(raw_bytes[pos:pos + 2], "big"); pos += 2
        ext_end = min(pos + extensions_len, len(raw_bytes))

        n_ext = 0
        sni = None
        while pos + 4 <= ext_end:
            ext_type = int.from_bytes(raw_bytes[pos:pos + 2], "big")
            ext_len = int.from_bytes(raw_bytes[pos + 2:pos + 4], "big")
            ext_start = pos + 4
            n_ext += 1
            if ext_type == 0x0000 and sni is None:  # server_name extension
                try:
                    name_list_pos = ext_start + 2  # skip 2-byte server_name_list length
                    name_type = raw_bytes[name_list_pos]
                    name_len = int.from_bytes(raw_bytes[name_list_pos + 1:name_list_pos + 3], "big")
                    name_start = name_list_pos + 3
                    if name_type == 0:  # host_name
                        sni = raw_bytes[name_start:name_start + name_len].decode("ascii", errors="ignore")
                except (IndexError, ValueError):
                    pass
            pos = ext_start + ext_len
        info["n_extensions"] = n_ext
        info["sni"] = sni
    except (IndexError, ValueError):
        # v3.3: tracked as a malformed/truncated ClientHello, not silently
        # dropped -- see the ARP comment above for why this is worth
        # keeping as its own signal rather than discarding.
        info["parse_error"] = True

    return info


def _parse_ssh_kexinit(raw_bytes):
    """Cheap, best-effort SSH KEXINIT (key exchange init) inspection.

    Motivated the same way TLS ClientHello parsing was: after the initial
    plaintext version-string exchange ("SSH-2.0-..."), SSH's very next
    message -- SSH_MSG_KEXINIT (type 20) -- is ALSO sent in the clear,
    before encryption is established. It advertises the client's
    supported key-exchange, host-key, and cipher algorithms as
    comma-separated name-lists. A brute-force TOOL (Hydra, Medusa, a
    custom script) plausibly has a distinctive, narrower algorithm list
    than a real OpenSSH client -- the same "fingerprint the plaintext
    handshake" idea that made TLS parsing work for `web`, applied to
    SSH's own equivalent pre-encryption phase.

    Binary SSH packet framing: [4-byte packet_length][1-byte padding_len]
    [payload: 1-byte msg_type + body][padding]. No MAC is present yet at
    this point in the handshake (encryption/MAC only start after KEX
    completes), so this stays a fixed-offset parse, same spirit as the
    TLS record parser above.

    Args:
        raw_bytes: The packet's Raw payload bytes.

    Returns:
        None if this doesn't look like an SSH binary packet at all.
        Otherwise a dict with is_kexinit (bool) and, when is_kexinit is
        True, n_algorithms_total (summed length of the first three
        name-lists: kex, host-key, and client-to-server cipher
        algorithms -- the three most directly tool-distinguishing
        lists) and parse_error (bool, mirroring the TLS parser's
        malformed-record tracking rather than silently dropping it).
    """
    if len(raw_bytes) < 6:
        return None
    packet_length = int.from_bytes(raw_bytes[0:4], "big")
    # Sanity bound: a genuine SSH packet_length should roughly match the
    # actual captured payload size (allowing for TCP segmentation), and
    # never be absurdly large -- this is the cheap "does this even look
    # like an SSH binary packet" gate, same role the TLS parser's
    # version-byte/content-type check plays.
    if packet_length == 0 or packet_length > 262144 or packet_length > len(raw_bytes) + 4096:
        return None
    padding_length = raw_bytes[4]
    if padding_length >= packet_length:
        return None
    msg_type = raw_bytes[5]

    info = {"is_kexinit": msg_type == 20, "n_algorithms_total": None, "parse_error": False}
    if not info["is_kexinit"]:
        return info

    try:
        pos = 6 + 16  # msg_type byte + 16-byte cookie
        total_algorithms = 0
        for _ in range(3):  # kex_algorithms, server_host_key_algorithms, encryption_algorithms_client_to_server
            if pos + 4 > len(raw_bytes):
                raise ValueError("truncated before name-list length field")
            name_list_len = int.from_bytes(raw_bytes[pos:pos + 4], "big")
            pos += 4
            if pos + name_list_len > len(raw_bytes):
                # Slicing wouldn't raise here on its own (unlike single-index
                # reads) -- it would silently return a truncated slice and
                # produce a wrong, too-low algorithm count instead of
                # flagging the problem. Explicit bounds check catches what
                # Python's own slice semantics wouldn't.
                raise ValueError("truncated name-list body")
            name_list = raw_bytes[pos:pos + name_list_len].decode("ascii", errors="ignore")
            pos += name_list_len
            total_algorithms += len([n for n in name_list.split(",") if n])
        info["n_algorithms_total"] = total_algorithms
    except (IndexError, ValueError):
        info["parse_error"] = True

    return info


def _scan_telnet_signatures(text):
    """Cheap substring check for telnet's plaintext login sequence.

    Telnet never encrypts anything, so unlike SSH/TLS this needs no
    handshake-parsing trick at all -- the actual login prompts and
    credential exchange are sitting in the payload as plain text. Same
    deliberately coarse, fast-substring-check philosophy as
    _scan_attack_signatures: not a real telnet protocol parser, just a
    cheap tell that a login sequence is happening in this packet.

    Args:
        text: A packet's Raw payload, already decoded.

    Returns:
        1 if a login-sequence marker is present, 0 otherwise.
    """
    lowered = text.lower()
    if "login:" in lowered or "password:" in lowered or "username:" in lowered:
        return 1
    return 0


# WATCHED_PORTS exists because raw ports_dst_count only measures
# CARDINALITY (how many distinct ports were touched), which can't tell a
# bruteforce attack (hammers ONE known service port repeatedly) apart from
# a port scan (touches MANY different ports once each) -- both could show
# similar cardinality. A per-named-port hit COUNT gives the model that
# distinction directly.
# ---------------------------------------------------------------------------

WATCHED_PORTS = {
    21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns",
    80: "http", 443: "https", 554: "rtsp",
    1883: "mqtt", 8883: "mqtts", 1900: "ssdp",
    3306: "mysql", 3389: "rdp", 5432: "postgres",
    8000: "http-alt", 8080: "http-alt2", 9200: "elasticsearch",
}
WATCHED_PORT_NAMES = sorted(set(WATCHED_PORTS.values()))


# ---------------------------------------------------------------------------
# v3.2: known/watched service-port hit counts, and coarse content-type
# tagging. Motivated by comparing against DataSense's own official
# preprocessed release: its protocols_all field mixes L3/L4 protocol names
# (tcp/udp/arp) with lightweight content-type hints (json/ssdp) in one set.
# This pipeline keeps those as two SEPARATE concepts -- protocol
# classification (unchanged, tcp/udp/icmp/arp/igmp/other) and this new
# content-type tag -- for clarity, rather than merging them.
# ---------------------------------------------------------------------------


def _detect_content_type(text):
    """Cheap, single-pass content-type tagging from a decoded payload.

    Mirrors the coarse content hints seen in DataSense's own official
    feature set (their protocols_all field sometimes includes 'json'
    alongside base protocol names). Deliberately conservative -- returns
    None rather than a catch-all "data" tag unless the payload clearly
    starts with JSON or XML syntax, to keep the resulting per-window
    content_types_seen set meaningful rather than tagging everything.

    Args:
        text: A packet's Raw payload, already decoded (errors ignored).

    Returns:
        "json", "xml", or None.
    """
    stripped = text.lstrip()
    if not stripped:
        return None
    if stripped[0] in ("{", "["):
        return "json"
    if stripped.startswith("<?xml"):
        return "xml"
    return None


def _new_net_counter():
    return {
        "packets": 0, "packets_src": 0, "packets_dst": 0, "bytes": 0,
        "packet_size": _new_net_stat(),
        "payload_len": _new_net_stat(),      # FIXED: true L4 payload, not L4-segment-incl-header
        "header_len": _new_net_stat(),       # IP header length (bytes)
        "ip_total_len": _new_net_stat(),     # IP total length field (header + payload combined)
        "ttl": _new_net_stat(),
        "window_size": _new_net_stat(),
        "mss": _new_net_stat(),              # only populated on SYN packets w/ MSS option
        "ip_flags": _new_net_stat(),         # raw 3-bit IP flags value, per packet
        "time_delta": _new_net_stat(),       # inter-arrival time between consecutive
                                              # packets attributed to this device, within window
        "fragmented_packets": 0,             # MF set or frag offset > 0
        "syn": 0, "fin": 0, "ack": 0, "psh": 0, "rst": 0, "urg": 0,
        "tcp_flags_byte": _new_net_stat(),   # raw TCP flags byte value, per packet
        "proto_tcp": 0, "proto_udp": 0, "proto_icmp": 0, "proto_arp": 0, "proto_igmp": 0, "proto_other": 0,
        # directional split: was this device the packet SOURCE or DESTINATION
        # for each protocol type -- e.g. distinguishes an outbound port scan
        # (device is src of many proto_tcp_dst) from an inbound flood (device
        # is dst of many proto_tcp_src... using the same src/dst convention as
        # ips/ports/macs elsewhere in this counter).
        "proto_tcp_src": 0, "proto_tcp_dst": 0,
        "proto_udp_src": 0, "proto_udp_dst": 0,
        "proto_icmp_src": 0, "proto_icmp_dst": 0,
        "proto_arp_src": 0, "proto_arp_dst": 0,
        "proto_igmp_src": 0, "proto_igmp_dst": 0,
        "proto_other_src": 0, "proto_other_dst": 0,
        "protocols_seen": set(), "protocols_dst_seen": set(), "protocols_src_seen": set(),
        # "_dst" = seen while this device was the packet SOURCE (i.e. where its
        # traffic went). "_src" = seen while this device was the packet
        # DESTINATION (i.e. who reached out to it). Mirrors the asymmetry in
        # the original DataSense schema instead of collapsing both into "all".
        "ips_seen": set(), "ips_dst_seen": set(), "ips_src_seen": set(),
        "ports_seen": set(), "ports_dst_seen": set(), "ports_src_seen": set(),
        "macs_seen": set(), "macs_dst_seen": set(), "macs_src_seen": set(),
        "last_ts": None,
        # v3: TCP flag COMBINATIONS (not just individual bits) -- the
        # half-open-connection signature. A SYN flood is almost all
        # syn_only; a normal handshake produces syn_only -> synack ->
        # bare_ack in sequence; a scan often produces syn_only with few/no
        # matching synack replies.
        "tcp_syn_only_count": 0, "tcp_synack_count": 0, "tcp_bare_ack_count": 0,
        # v3: ARP semantics -- op-code and gratuitous-ARP (psrc == pdst,
        # the classic unsolicited-announcement spoofing tell), not just a
        # raw ARP packet count.
        "arp_request_count": 0, "arp_reply_count": 0, "arp_gratuitous_count": 0,
        # v3: cheap HTTP structure + attack-keyword signal from any TCP
        # packet carrying a small Raw payload. See _parse_http_payload /
        # _scan_attack_signatures for what counts as a "hit" -- coarse,
        # deliberately fast substring checks, not a real HTTP parser or WAF.
        "http_request_count": 0, "http_response_count": 0,
        "http_methods_seen": set(),
        "http_uri_len": _new_net_stat(),
        "http_status_2xx": 0, "http_status_4xx": 0, "http_status_5xx": 0,
        "suspicious_ua_count": 0,
        "sqli_pattern_count": 0, "xss_pattern_count": 0, "cmdi_pattern_count": 0,
        # v3.1: TLS record type counts + ClientHello metadata. Cheap to
        # compute (record type is a single byte, present even on fully
        # encrypted records), and doesn't require decryption -- the
        # `web` category's actual attack traffic was confirmed to be
        # TLS-encrypted, so this is the payload-adjacent signal that
        # remains genuinely available for it.
        "tls_handshake_count": 0, "tls_appdata_count": 0,
        "tls_alert_count": 0, "tls_changecipherspec_count": 0,
        "tls_clienthello_count": 0, "tls_serverhello_count": 0,
        "tls_certificate_count": 0,
        "tls_sni_seen": set(),
        "tls_cipher_suite_count": _new_net_stat(),
        "tls_extension_count": _new_net_stat(),
        "tls_record_len": _new_net_stat(),
        # v3.2: per-named-port hit counts (see WATCHED_PORTS above) and
        # content-type tags -- built dynamically from WATCHED_PORT_NAMES so
        # this stays in sync with the WATCHED_PORTS dict automatically.
        **{f"watched_{name}_count": 0 for name in WATCHED_PORT_NAMES},
        # v3.4: SSH KEXINIT algorithm-count fingerprint (see
        # _parse_ssh_kexinit) and telnet login-prompt hits (see
        # _scan_telnet_signatures) -- bruteforce's two real sub-techniques
        # (dictionary-ssh, dictionary-telnet) each get their own targeted
        # signal here, plus a protocol-agnostic auth-port connection-rate
        # counter that applies to both: how many SYN-only (connection
        # attempt) packets targeted ssh(22) or telnet(23) specifically,
        # as opposed to tcp_syn_only_count's protocol-wide total. This is
        # the direct "repeated rapid authentication attempts" signature a
        # generic SYN count can't isolate on its own.
        "ssh_kexinit_count": 0,
        "ssh_kex_algorithm_count": _new_net_stat(),
        "telnet_login_prompt_count": 0,
        "auth_port_syn_count": 0,
        "content_types_seen": set(),
        # v3.3: malformed-packet tracking (see comments above at the point
        # of use for why these are kept rather than silently discarded)
        "arp_malformed_count": 0,
        "tls_parse_error_count": 0,
    }


def list_pcap_files(root_dir):
    """Recursive search for loose .pcap files, e.g. Attack\\dos\\dos\\*.pcap."""
    pattern = os.path.join(root_dir, "**", "*.pcap")
    return sorted(glob.glob(pattern, recursive=True))


def safe_network_csv_name(pcap_path):
    """Prefixes parent folder name to avoid collisions across category subfolders.

    v3.3: returns a .parquet filename, not .csv -- Parquet is columnar,
    typed, and compressed, which matters a lot at this row/column count
    (100+ columns after the v3/v3.1/v3.2 additions): faster to write, much
    faster to read back during the combine step (no per-cell text
    parsing), smaller on disk, and immune to the mixed-dtype ambiguity
    that CSV has for columns that are sometimes empty and sometimes a
    string (this caused a real DtypeWarning/silent NaN-vs-empty-string
    confusion earlier with network_http-methods_all).
    """
    parent = os.path.basename(os.path.dirname(pcap_path))
    base = os.path.splitext(os.path.basename(pcap_path))[0]
    return f"{parent}__{base}.parquet" if parent else f"{base}.parquet"


def packet_level_windowed_counts(pcap_path, known_macs, window_seconds=WINDOW_SECONDS):
    """
    Per-(window, device) feature counters, PLUS two file-level accumulators
    that feed device_key.csv and all_*_network_edges.csv:
      - own_ip_counts[mac] -> Counter of IPs this device itself used
      - edges[(mac, peer_ip)] -> packet/byte counts, split by direction
    These are file-level (not windowed) since a 1s window is too fine-grained
    for a meaningful connection graph -- we want "who talked to whom over the
    whole capture," aggregated later across all pcaps in run_network_lane.
    """
    counters = defaultdict(_new_net_counter)
    own_ip_counts = defaultdict(lambda: defaultdict(int))
    edges = defaultdict(lambda: {
        "packets_out": 0, "bytes_out": 0,  # device -> peer_ip
        "packets_in": 0, "bytes_in": 0,    # peer_ip -> device
    })
    port_edges = defaultdict(lambda: {
        "packets_out": 0, "bytes_out": 0,  # device -> peer_port (device acting as client)
        "packets_in": 0, "bytes_in": 0,    # peer_port -> device (device acting as server, or replies)
    })
    first_ts, last_ts = None, None
    count = 0

    for pkt in PcapReader(pcap_path):
        count += 1
        if count % 500000 == 0:
            print(f"    scanned {count:,} packets")

        ts = float(pkt.time)
        if first_ts is None:
            first_ts = ts
        last_ts = ts
        window_index = int((ts - first_ts) // window_seconds)

        if not pkt.haslayer("Ether"):
            continue
        src_mac = pkt["Ether"].src.lower()
        dst_mac = pkt["Ether"].dst.lower()
        pkt_len = len(pkt)

        has_ip = pkt.haslayer("IP")
        has_tcp = pkt.haslayer("TCP")
        has_udp = pkt.haslayer("UDP")
        has_icmp = pkt.haslayer("ICMP")
        has_arp = pkt.haslayer("ARP")
        has_igmp = pkt.haslayer("IGMP")  # v3.2: multicast group management, seen in DataSense's own protocols_all

        ip = pkt["IP"] if has_ip else None
        tcp = pkt["TCP"] if has_tcp else None

        # Pre-compute IP-layer stuff once per packet (same for both mac roles)
        if has_ip:
            header_len_bytes = ip.ihl * 4
            ip_flags_val = int(ip.flags)
            is_fragmented = bool(int(ip.flags) & 0x1) or ip.frag > 0  # MF set or frag offset>0
            # True L4 payload length: strip IP header AND transport header
            # (the old version only stripped the IP header, which left the
            # TCP/UDP header counted as "payload" -- inflated by ~20-40 bytes).
            if has_tcp:
                payload_len = len(bytes(tcp.payload))
            elif has_udp:
                payload_len = len(bytes(pkt["UDP"].payload))
            else:
                payload_len = max(len(bytes(ip.payload)) - 8, 0)  # rough ICMP/other estimate

        # v3: pre-compute ARP op-code/gratuitous-ness once per packet, same
        # pattern as the IP-layer block above -- ARP has no IP layer, so
        # this needs its own guard rather than living inside `if has_ip:`.
        #
        # v3.3: a parse failure here is now TRACKED (arp_malformed), not
        # silently discarded. Some attack techniques (ARP spoofing,
        # fragmentation attacks) deliberately send structurally unusual
        # packets -- a malformed-packet count could itself be a real,
        # cheap signal for exactly the categories that have been hardest
        # to detect via traffic-shape features alone, rather than noise to
        # throw away.
        arp_op = None
        arp_is_gratuitous = False
        arp_malformed = False
        if has_arp:
            arp = pkt["ARP"]
            try:
                arp_op = int(arp.op)  # 1=request, 2=reply
                arp_is_gratuitous = (arp.psrc == arp.pdst)
            except Exception:
                arp_op = None
                arp_malformed = True

        # v3: pre-compute TCP flag COMBINATION once per packet (individual
        # bit counts still happen per-role further down, unchanged).
        tcp_flag_combo = None
        is_auth_port_syn = False
        if has_tcp:
            flags_val = int(tcp.flags)
            is_syn = bool(flags_val & 0x02)
            is_ack = bool(flags_val & 0x10)
            if is_syn and not is_ack:
                tcp_flag_combo = "syn_only"
                # v3.4: connection-attempt rate to auth-related ports
                # specifically -- protocol-agnostic (covers both
                # dictionary-ssh and dictionary-telnet with one counter),
                # the direct "repeated rapid authentication attempts"
                # signature a protocol-wide SYN count can't isolate.
                is_auth_port_syn = int(tcp.dport) in (22, 23)
            elif is_syn and is_ack:
                tcp_flag_combo = "synack"
            elif is_ack and not (flags_val & (0x02 | 0x01 | 0x08 | 0x04 | 0x20)):
                tcp_flag_combo = "bare_ack"

        # v3: cheap HTTP/attack-keyword scan -- only attempted for TCP
        # packets with a small Raw payload, so the (much more common)
        # payload-less packets short-circuit before any decode/string work.
        #
        # CRITICAL: sig_counts is only computed when http_info confirms
        # this payload's first line actually looks like an HTTP request or
        # status line. This testbed generates continuous MQTT traffic (port
        # 1883) in every pcap alongside whatever attack is running, and
        # MQTT's binary protocol bytes -- decoded as latin-1 "text" -- are
        # effectively noise. Scanning that noise unconditionally produced
        # implausible false-positive counts (tens of thousands of "XSS"
        # hits from a single pcap, almost certainly binary coincidence, not
        # real signal) before this gate was added. Restricting signature
        # scanning to confirmed-HTTP payloads still checks the FULL decoded
        # text (not just the first line), so injection content anywhere in
        # a request's headers/body/query string is still caught -- it just
        # no longer scans protocols that were never HTTP to begin with.
        #
        # v3.1: byte-level inspection confirmed this dataset's `web`
        # category attack traffic is TLS-encrypted (record headers
        # 0x14/0x15/0x16/0x17 with version 0x03xx), across every technique
        # -- so HTTP payload content is genuinely unreachable there. TLS
        # metadata (record type, and ClientHello's SNI/cipher-suite/
        # extension counts, sent in plaintext) is the remaining available
        # signal, extracted below alongside the HTTP check.
        # v3.2: watched/known service-port hits -- checked against sport/dport
        # for both TCP and UDP (SSDP, DNS, MQTT etc. can be UDP; SSH, HTTP,
        # HTTPS etc. are TCP). A port can match on either side (e.g. a
        # response FROM port 443), so both are checked independently.
        watched_port_names = []
        if has_tcp or has_udp:
            l4 = tcp if has_tcp else pkt["UDP"]
            for p in (int(l4.sport), int(l4.dport)):
                name = WATCHED_PORTS.get(p)
                if name is not None:
                    watched_port_names.append(name)

        http_info = None
        sig_counts = None
        tls_info = None
        content_type = None
        ssh_info = None
        telnet_hit = 0
        if has_tcp and pkt.haslayer("Raw"):
            raw_bytes = bytes(pkt["Raw"].load)
            tls_info = _parse_tls_record(raw_bytes)
            if tls_info is None:
                ssh_info = _parse_ssh_kexinit(raw_bytes)
            if tls_info is None and 1 <= len(raw_bytes) <= 2000:
                text = raw_bytes.decode("latin-1", errors="ignore")
                if text:
                    http_info = _parse_http_payload(text)
                    if http_info is not None:
                        sig_counts = _scan_attack_signatures(text)
                    # v3.2: content-type tagging runs on the same decoded
                    # text regardless of whether it parsed as HTTP -- a raw
                    # JSON body (e.g. a REST API payload) can appear without
                    # HTTP framing wrapping it, matching how DataSense's own
                    # protocols_all field tags "json" opportunistically.
                    content_type = _detect_content_type(text)
                    # v3.4: telnet's plaintext login sequence -- checked on
                    # this same decoded text, gated to actual telnet
                    # traffic (port 23) so a coincidental "password:"
                    # substring elsewhere doesn't get miscounted.
                    if "telnet" in watched_port_names:
                        telnet_hit = _scan_telnet_signatures(text)

        for role, mac in (("src", src_mac), ("dst", dst_mac)):
            if mac not in known_macs:
                continue
            c = counters[(window_index, mac)]
            c["packets"] += 1
            c["bytes"] += pkt_len
            c[f"packets_{role}"] += 1
            _update_net_stat(c["packet_size"], pkt_len)

            # peer mac (the other side of the L2 frame)
            peer_mac = dst_mac if role == "src" else src_mac
            c["macs_seen"].add(peer_mac)
            c[f"macs_{role}_seen"].add(peer_mac)

            # v3: TCP flag combination, ARP semantics, HTTP/signature
            # counts -- all precomputed once per packet above, applied
            # here per-role following the same convention every other
            # per-packet counter in this loop already uses (both the src
            # and dst device's window get their own increment for the
            # same packet).
            if tcp_flag_combo == "syn_only":
                c["tcp_syn_only_count"] += 1
            elif tcp_flag_combo == "synack":
                c["tcp_synack_count"] += 1
            elif tcp_flag_combo == "bare_ack":
                c["tcp_bare_ack_count"] += 1

            if arp_op == 1:
                c["arp_request_count"] += 1
            elif arp_op == 2:
                c["arp_reply_count"] += 1
            if arp_is_gratuitous:
                c["arp_gratuitous_count"] += 1
            if arp_malformed:
                c["arp_malformed_count"] += 1

            if http_info is not None:
                if http_info["is_request"]:
                    c["http_request_count"] += 1
                    c["http_methods_seen"].add(http_info["method"])
                    _update_net_stat(c["http_uri_len"], float(http_info["uri_len"]))
                    if http_info["suspicious_ua"]:
                        c["suspicious_ua_count"] += 1
                elif http_info["is_response"]:
                    c["http_response_count"] += 1
                    if http_info["status_class"] == 2:
                        c["http_status_2xx"] += 1
                    elif http_info["status_class"] == 4:
                        c["http_status_4xx"] += 1
                    elif http_info["status_class"] == 5:
                        c["http_status_5xx"] += 1
            if sig_counts is not None:
                c["sqli_pattern_count"] += sig_counts["sqli"]
                c["xss_pattern_count"] += sig_counts["xss"]
                c["cmdi_pattern_count"] += sig_counts["cmdi"]

            if tls_info is not None:
                _update_net_stat(c["tls_record_len"], float(len(raw_bytes)))
                ct = tls_info["content_type"]
                if ct == 0x16:
                    c["tls_handshake_count"] += 1
                elif ct == 0x17:
                    c["tls_appdata_count"] += 1
                elif ct == 0x15:
                    c["tls_alert_count"] += 1
                elif ct == 0x14:
                    c["tls_changecipherspec_count"] += 1

                ht = tls_info["handshake_type"]
                if ht == 0x01:
                    c["tls_clienthello_count"] += 1
                elif ht == 0x02:
                    c["tls_serverhello_count"] += 1
                elif ht == 0x0b:
                    c["tls_certificate_count"] += 1

                if tls_info["sni"]:
                    c["tls_sni_seen"].add(tls_info["sni"])
                if tls_info["n_cipher_suites"] is not None:
                    _update_net_stat(c["tls_cipher_suite_count"], float(tls_info["n_cipher_suites"]))
                if tls_info["n_extensions"] is not None:
                    _update_net_stat(c["tls_extension_count"], float(tls_info["n_extensions"]))
                if tls_info["parse_error"]:
                    c["tls_parse_error_count"] += 1

            if ssh_info is not None and ssh_info["is_kexinit"]:
                c["ssh_kexinit_count"] += 1
                if ssh_info["n_algorithms_total"] is not None:
                    _update_net_stat(c["ssh_kex_algorithm_count"], float(ssh_info["n_algorithms_total"]))
            if telnet_hit:
                c["telnet_login_prompt_count"] += 1
            if is_auth_port_syn:
                c["auth_port_syn_count"] += 1

            # v3.2: named-port hits + content-type tag
            for name in watched_port_names:
                c[f"watched_{name}_count"] += 1
            if content_type is not None:
                c["content_types_seen"].add(content_type)

            # timing: inter-arrival delta between consecutive packets seen
            # for this device within this window
            if c["last_ts"] is not None:
                _update_net_stat(c["time_delta"], ts - c["last_ts"])
            c["last_ts"] = ts

            # protocol identity (mutually exclusive bucket per packet), plus
            # directional split using the same _src/_dst convention as
            # ips/ports/macs above (role=="src" -> device sent it -> "_dst"
            # bucket; role=="dst" -> device received it -> "_src" bucket).
            if has_tcp:
                proto_name = "tcp"; c["proto_tcp"] += 1
            elif has_udp:
                proto_name = "udp"; c["proto_udp"] += 1
            elif has_icmp:
                proto_name = "icmp"; c["proto_icmp"] += 1
            elif has_arp:
                proto_name = "arp"; c["proto_arp"] += 1
            elif has_igmp:
                proto_name = "igmp"; c["proto_igmp"] += 1
            else:
                proto_name = "other"; c["proto_other"] += 1

            c["protocols_seen"].add(proto_name)
            if role == "src":
                c[f"proto_{proto_name}_dst"] += 1
                c["protocols_dst_seen"].add(proto_name)
            else:
                c[f"proto_{proto_name}_src"] += 1
                c["protocols_src_seen"].add(proto_name)

            if has_ip:
                own_ip = ip.src if role == "src" else ip.dst
                peer_ip = ip.dst if role == "src" else ip.src

                c["ips_seen"].add(peer_ip)
                # role=="src" -> this device sent the packet -> peer_ip is a destination it reached
                # role=="dst" -> this device received the packet -> peer_ip is a source that reached it
                (c["ips_dst_seen"] if role == "src" else c["ips_src_seen"]).add(peer_ip)

                own_ip_counts[mac][own_ip] += 1

                # edge accumulation (file-level, not windowed)
                e = edges[(mac, peer_ip)]
                if role == "src":
                    e["packets_out"] += 1
                    e["bytes_out"] += pkt_len
                else:
                    e["packets_in"] += 1
                    e["bytes_in"] += pkt_len

                _update_net_stat(c["ttl"], ip.ttl)
                _update_net_stat(c["payload_len"], payload_len)
                _update_net_stat(c["header_len"], header_len_bytes)
                _update_net_stat(c["ip_total_len"], ip.len)
                _update_net_stat(c["ip_flags"], ip_flags_val)
                if is_fragmented:
                    c["fragmented_packets"] += 1

                if has_tcp:
                    sport, dport = tcp.sport, tcp.dport
                    peer_port = dport if role == "src" else sport
                    c["ports_seen"].add(peer_port)
                    (c["ports_dst_seen"] if role == "src" else c["ports_src_seen"]).add(peer_port)

                    pe = port_edges[(mac, peer_port)]
                    if role == "src":
                        pe["packets_out"] += 1; pe["bytes_out"] += pkt_len
                    else:
                        pe["packets_in"] += 1; pe["bytes_in"] += pkt_len

                    _update_net_stat(c["window_size"], tcp.window)
                    flags = int(tcp.flags)
                    _update_net_stat(c["tcp_flags_byte"], flags)
                    if flags & 0x02: c["syn"] += 1
                    if flags & 0x01: c["fin"] += 1
                    if flags & 0x10: c["ack"] += 1
                    if flags & 0x08: c["psh"] += 1
                    if flags & 0x04: c["rst"] += 1
                    if flags & 0x20: c["urg"] += 1
                    if flags & 0x02:  # SYN -> check for MSS option
                        try:
                            opts = dict(tcp.options)
                            if "MSS" in opts:
                                _update_net_stat(c["mss"], float(opts["MSS"]))
                        except Exception:
                            pass
                elif has_udp:
                    udp = pkt["UDP"]
                    sport, dport = udp.sport, udp.dport
                    peer_port = dport if role == "src" else sport
                    c["ports_seen"].add(peer_port)
                    (c["ports_dst_seen"] if role == "src" else c["ports_src_seen"]).add(peer_port)

                    pe = port_edges[(mac, peer_port)]
                    if role == "src":
                        pe["packets_out"] += 1; pe["bytes_out"] += pkt_len
                    else:
                        pe["packets_in"] += 1; pe["bytes_in"] += pkt_len

    print(f"    done: {count:,} packets scanned")
    return counters, own_ip_counts, edges, port_edges, first_ts, last_ts


NET_COLUMNS_ZERO_ROW = {
    "network_packets_all_count": 0, "network_packets_src_count": 0, "network_packets_dst_count": 0,
    "network_packet-size_avg": 0.0, "network_packet-size_max": 0.0,
    "network_packet-size_min": 0.0, "network_packet-size_std_deviation": 0.0,
    "network_payload-length_avg": 0.0, "network_payload-length_max": 0.0,
    "network_payload-length_min": 0.0, "network_payload-length_std_deviation": 0.0,
    "network_header-length_avg": 0.0, "network_header-length_max": 0.0,
    "network_header-length_min": 0.0, "network_header-length_std_deviation": 0.0,
    "network_ip-length_avg": 0.0, "network_ip-length_max": 0.0,
    "network_ip-length_min": 0.0, "network_ip-length_std_deviation": 0.0,
    "network_ttl_avg": 0.0, "network_ttl_max": 0.0,
    "network_ttl_min": 0.0, "network_ttl_std_deviation": 0.0,
    "network_window-size_avg": 0.0, "network_window-size_max": 0.0,
    "network_window-size_min": 0.0, "network_window-size_std_deviation": 0.0,
    "network_mss_avg": 0.0, "network_mss_max": 0.0,
    "network_mss_min": 0.0, "network_mss_std_deviation": 0.0,
    "network_ip-flags_avg": 0.0, "network_ip-flags_max": 0.0,
    "network_ip-flags_min": 0.0, "network_ip-flags_std_deviation": 0.0,
    "network_fragmented-packets_count": 0, "network_fragmentation-score": 0.0,
    "network_time-delta_avg": 0.0, "network_time-delta_max": 0.0,
    "network_time-delta_min": 0.0, "network_time-delta_std_deviation": 0.0,
    "network_interval-packets_avg": 0.0, "network_interval-packets_max": 0.0,
    "network_interval-packets_min": 0.0, "network_interval-packets_std_deviation": 0.0,
    "network_ips_all_count": 0, "network_ips_dst_count": 0, "network_ips_src_count": 0,
    "network_ips_all": "", "network_ips_dst": "", "network_ips_src": "",
    "network_ports_all_count": 0, "network_ports_dst_count": 0, "network_ports_src_count": 0,
    "network_ports_all": "", "network_ports_dst": "", "network_ports_src": "",
    "network_macs_all_count": 0, "network_macs_dst_count": 0, "network_macs_src_count": 0,
    "network_macs_all": "", "network_macs_dst": "", "network_macs_src": "",
    "network_protocol-tcp_count": 0, "network_protocol-udp_count": 0,
    "network_protocol-icmp_count": 0, "network_protocol-arp_count": 0,
    "network_protocol-other_count": 0,
    "network_protocol-tcp_dst_count": 0, "network_protocol-tcp_src_count": 0,
    "network_protocol-udp_dst_count": 0, "network_protocol-udp_src_count": 0,
    "network_protocol-icmp_dst_count": 0, "network_protocol-icmp_src_count": 0,
    "network_protocol-arp_dst_count": 0, "network_protocol-arp_src_count": 0,
    "network_protocol-igmp_count": 0, "network_protocol-igmp_dst_count": 0, "network_protocol-igmp_src_count": 0,
    "network_protocol-other_dst_count": 0, "network_protocol-other_src_count": 0,
    "network_protocols_all_count": 0, "network_protocols_dst_count": 0, "network_protocols_src_count": 0,
    "network_protocols_all": "", "network_protocols_dst": "", "network_protocols_src": "",
    "network_tcp-flags-syn_count": 0, "network_tcp-flags-fin_count": 0,
    "network_tcp-flags-ack_count": 0, "network_tcp-flags-psh_count": 0,
    "network_tcp-flags-rst_count": 0, "network_tcp-flags-urg_count": 0,
    "network_tcp-flags_avg": 0.0, "network_tcp-flags_max": 0.0,
    "network_tcp-flags_min": 0.0, "network_tcp-flags_std_deviation": 0.0,
    # v3 additions
    "network_tcp-syn-only_count": 0, "network_tcp-synack_count": 0,
    "network_tcp-bare-ack_count": 0, "network_tcp-half-open-score": 0.0,
    "network_arp-request_count": 0, "network_arp-reply_count": 0,
    "network_arp-gratuitous_count": 0,
    "network_http-request_count": 0, "network_http-response_count": 0,
    "network_http-methods_all_count": 0, "network_http-methods_all": "",
    "network_http-uri-length_avg": 0.0, "network_http-uri-length_max": 0.0,
    "network_http-uri-length_min": 0.0, "network_http-uri-length_std_deviation": 0.0,
    "network_http-status-2xx_count": 0, "network_http-status-4xx_count": 0,
    "network_http-status-5xx_count": 0, "network_http-suspicious-ua_count": 0,
    "network_sqli-pattern_count": 0, "network_xss-pattern_count": 0,
    "network_cmdi-pattern_count": 0,
    # v3.1: TLS metadata additions
    "network_tls-handshake_count": 0, "network_tls-appdata_count": 0,
    "network_tls-alert_count": 0, "network_tls-changecipherspec_count": 0,
    "network_tls-clienthello_count": 0, "network_tls-serverhello_count": 0,
    "network_tls-certificate_count": 0,
    "network_tls-sni_all_count": 0, "network_tls-sni_all": "",
    "network_tls-cipher-suite-count_avg": 0.0, "network_tls-cipher-suite-count_max": 0.0,
    "network_tls-cipher-suite-count_min": 0.0, "network_tls-cipher-suite-count_std_deviation": 0.0,
    "network_tls-extension-count_avg": 0.0, "network_tls-extension-count_max": 0.0,
    "network_tls-extension-count_min": 0.0, "network_tls-extension-count_std_deviation": 0.0,
    "network_tls-record-length_avg": 0.0, "network_tls-record-length_max": 0.0,
    "network_tls-record-length_min": 0.0, "network_tls-record-length_std_deviation": 0.0,
    # v3.2: watched/named-port hit counts + content-type tags
    **{f"network_watched-{name}_count": 0 for name in WATCHED_PORT_NAMES},
    "network_content-types_all_count": 0, "network_content-types_all": "",
    # v3.3: malformed-packet tracking
    "network_arp-malformed_count": 0, "network_tls-parse-error_count": 0,
    # v3.4: bruteforce-targeted additions -- SSH KEXINIT fingerprint,
    # telnet login-prompt hits, auth-port connection-attempt rate
    "network_ssh-kexinit_count": 0,
    "network_ssh-kex-algorithm-count_avg": 0.0, "network_ssh-kex-algorithm-count_max": 0.0,
    "network_ssh-kex-algorithm-count_min": 0.0, "network_ssh-kex-algorithm-count_std_deviation": 0.0,
    "network_telnet-login-prompt_count": 0,
    "network_auth-port-syn_count": 0,
}


def build_network_dataframe(counters, known_macs, first_ts, last_ts, window_seconds, origin_ts):
    n_windows = int(round((last_ts - first_ts) / window_seconds)) + 1
    rows = []
    for window_index in range(n_windows):
        ts = origin_ts + pd.Timedelta(seconds=window_index * window_seconds)
        for mac in known_macs:
            c = counters.get((window_index, mac))
            if c is None:
                row = {"window_start": ts, "window_index": window_index, "device_mac": mac}
                row.update(NET_COLUMNS_ZERO_ROW)
                rows.append(row)
                continue

            ps = _finalize_net_stat(c["packet_size"])
            pl = _finalize_net_stat(c["payload_len"])
            hl = _finalize_net_stat(c["header_len"])
            ipl = _finalize_net_stat(c["ip_total_len"])
            ttl = _finalize_net_stat(c["ttl"])
            ws = _finalize_net_stat(c["window_size"])
            mss = _finalize_net_stat(c["mss"])
            ipf = _finalize_net_stat(c["ip_flags"])
            td = _finalize_net_stat(c["time_delta"])
            tf = _finalize_net_stat(c["tcp_flags_byte"])
            http_uri = _finalize_net_stat(c["http_uri_len"])
            tls_ciphers = _finalize_net_stat(c["tls_cipher_suite_count"])
            tls_exts = _finalize_net_stat(c["tls_extension_count"])
            tls_reclen = _finalize_net_stat(c["tls_record_len"])
            ssh_kex_algos = _finalize_net_stat(c["ssh_kex_algorithm_count"])
            n_pkts = c["packets"]

            rows.append({
                "window_start": ts, "window_index": window_index, "device_mac": mac,
                "network_packets_all_count": n_pkts,
                "network_packets_src_count": c["packets_src"],
                "network_packets_dst_count": c["packets_dst"],
                "network_packet-size_avg": ps[0], "network_packet-size_max": ps[1],
                "network_packet-size_min": ps[2], "network_packet-size_std_deviation": ps[3],
                "network_payload-length_avg": pl[0], "network_payload-length_max": pl[1],
                "network_payload-length_min": pl[2], "network_payload-length_std_deviation": pl[3],
                "network_header-length_avg": hl[0], "network_header-length_max": hl[1],
                "network_header-length_min": hl[2], "network_header-length_std_deviation": hl[3],
                "network_ip-length_avg": ipl[0], "network_ip-length_max": ipl[1],
                "network_ip-length_min": ipl[2], "network_ip-length_std_deviation": ipl[3],
                "network_ttl_avg": ttl[0], "network_ttl_max": ttl[1],
                "network_ttl_min": ttl[2], "network_ttl_std_deviation": ttl[3],
                "network_window-size_avg": ws[0], "network_window-size_max": ws[1],
                "network_window-size_min": ws[2], "network_window-size_std_deviation": ws[3],
                "network_mss_avg": mss[0], "network_mss_max": mss[1],
                "network_mss_min": mss[2], "network_mss_std_deviation": mss[3],
                "network_ip-flags_avg": ipf[0], "network_ip-flags_max": ipf[1],
                "network_ip-flags_min": ipf[2], "network_ip-flags_std_deviation": ipf[3],
                "network_fragmented-packets_count": c["fragmented_packets"],
                "network_fragmentation-score": (c["fragmented_packets"] / n_pkts) if n_pkts else 0.0,
                "network_time-delta_avg": td[0], "network_time-delta_max": td[1],
                "network_time-delta_min": td[2], "network_time-delta_std_deviation": td[3],
                # Alias of time-delta under the original DataSense column name
                # ("interval between packets") -- same underlying stat, kept
                # under both names so downstream code expecting either works.
                "network_interval-packets_avg": td[0], "network_interval-packets_max": td[1],
                "network_interval-packets_min": td[2], "network_interval-packets_std_deviation": td[3],
                "network_ips_all_count": len(c["ips_seen"]),
                "network_ips_dst_count": len(c["ips_dst_seen"]),
                "network_ips_src_count": len(c["ips_src_seen"]),
                "network_ips_all": ";".join(sorted(c["ips_seen"])),
                "network_ips_dst": ";".join(sorted(c["ips_dst_seen"])),
                "network_ips_src": ";".join(sorted(c["ips_src_seen"])),
                "network_ports_all_count": len(c["ports_seen"]),
                "network_ports_dst_count": len(c["ports_dst_seen"]),
                "network_ports_src_count": len(c["ports_src_seen"]),
                # actual port numbers, not just counts -- semicolon-joined so a single
                # window with multiple ports stays one CSV cell (";".join, sorted for
                # determinism). Empty string when no TCP/UDP traffic that window.
                "network_ports_all": ";".join(str(p) for p in sorted(c["ports_seen"])),
                "network_ports_dst": ";".join(str(p) for p in sorted(c["ports_dst_seen"])),
                "network_ports_src": ";".join(str(p) for p in sorted(c["ports_src_seen"])),
                "network_macs_all_count": len(c["macs_seen"]),
                "network_macs_dst_count": len(c["macs_dst_seen"]),
                "network_macs_src_count": len(c["macs_src_seen"]),
                "network_macs_all": ";".join(sorted(c["macs_seen"])),
                "network_macs_dst": ";".join(sorted(c["macs_dst_seen"])),
                "network_macs_src": ";".join(sorted(c["macs_src_seen"])),
                "network_protocol-tcp_count": c["proto_tcp"],
                "network_protocol-udp_count": c["proto_udp"],
                "network_protocol-icmp_count": c["proto_icmp"],
                "network_protocol-arp_count": c["proto_arp"],
                "network_protocol-other_count": c["proto_other"],
                "network_protocol-tcp_dst_count": c["proto_tcp_dst"],
                "network_protocol-tcp_src_count": c["proto_tcp_src"],
                "network_protocol-udp_dst_count": c["proto_udp_dst"],
                "network_protocol-udp_src_count": c["proto_udp_src"],
                "network_protocol-icmp_dst_count": c["proto_icmp_dst"],
                "network_protocol-icmp_src_count": c["proto_icmp_src"],
                "network_protocol-arp_dst_count": c["proto_arp_dst"],
                "network_protocol-arp_src_count": c["proto_arp_src"],
                "network_protocol-igmp_count": c["proto_igmp"],
                "network_protocol-igmp_dst_count": c["proto_igmp_dst"],
                "network_protocol-igmp_src_count": c["proto_igmp_src"],
                "network_protocol-other_dst_count": c["proto_other_dst"],
                "network_protocol-other_src_count": c["proto_other_src"],
                "network_protocols_all_count": len(c["protocols_seen"]),
                "network_protocols_dst_count": len(c["protocols_dst_seen"]),
                "network_protocols_src_count": len(c["protocols_src_seen"]),
                "network_protocols_all": ";".join(sorted(c["protocols_seen"])),
                "network_protocols_dst": ";".join(sorted(c["protocols_dst_seen"])),
                "network_protocols_src": ";".join(sorted(c["protocols_src_seen"])),
                "network_tcp-flags-syn_count": c["syn"], "network_tcp-flags-fin_count": c["fin"],
                "network_tcp-flags-ack_count": c["ack"], "network_tcp-flags-psh_count": c["psh"],
                "network_tcp-flags-rst_count": c["rst"], "network_tcp-flags-urg_count": c["urg"],
                "network_tcp-flags_avg": tf[0], "network_tcp-flags_max": tf[1],
                "network_tcp-flags_min": tf[2], "network_tcp-flags_std_deviation": tf[3],
                # v3: TCP flag combination counts + derived half-open ratio,
                # same derivation pattern as network_fragmentation-score above.
                "network_tcp-syn-only_count": c["tcp_syn_only_count"],
                "network_tcp-synack_count": c["tcp_synack_count"],
                "network_tcp-bare-ack_count": c["tcp_bare_ack_count"],
                "network_tcp-half-open-score": (c["tcp_syn_only_count"] / n_pkts) if n_pkts else 0.0,
                # v3: ARP semantics
                "network_arp-request_count": c["arp_request_count"],
                "network_arp-reply_count": c["arp_reply_count"],
                "network_arp-gratuitous_count": c["arp_gratuitous_count"],
                # v3: HTTP structure + coarse attack-keyword counts
                "network_http-request_count": c["http_request_count"],
                "network_http-response_count": c["http_response_count"],
                "network_http-methods_all_count": len(c["http_methods_seen"]),
                "network_http-methods_all": ";".join(sorted(c["http_methods_seen"])),
                "network_http-uri-length_avg": http_uri[0], "network_http-uri-length_max": http_uri[1],
                "network_http-uri-length_min": http_uri[2], "network_http-uri-length_std_deviation": http_uri[3],
                "network_http-status-2xx_count": c["http_status_2xx"],
                "network_http-status-4xx_count": c["http_status_4xx"],
                "network_http-status-5xx_count": c["http_status_5xx"],
                "network_http-suspicious-ua_count": c["suspicious_ua_count"],
                "network_sqli-pattern_count": c["sqli_pattern_count"],
                "network_xss-pattern_count": c["xss_pattern_count"],
                "network_cmdi-pattern_count": c["cmdi_pattern_count"],
                # v3.1: TLS metadata
                "network_tls-handshake_count": c["tls_handshake_count"],
                "network_tls-appdata_count": c["tls_appdata_count"],
                "network_tls-alert_count": c["tls_alert_count"],
                "network_tls-changecipherspec_count": c["tls_changecipherspec_count"],
                "network_tls-clienthello_count": c["tls_clienthello_count"],
                "network_tls-serverhello_count": c["tls_serverhello_count"],
                "network_tls-certificate_count": c["tls_certificate_count"],
                "network_tls-sni_all_count": len(c["tls_sni_seen"]),
                "network_tls-sni_all": ";".join(sorted(c["tls_sni_seen"])),
                "network_tls-cipher-suite-count_avg": tls_ciphers[0], "network_tls-cipher-suite-count_max": tls_ciphers[1],
                "network_tls-cipher-suite-count_min": tls_ciphers[2], "network_tls-cipher-suite-count_std_deviation": tls_ciphers[3],
                "network_tls-extension-count_avg": tls_exts[0], "network_tls-extension-count_max": tls_exts[1],
                "network_tls-extension-count_min": tls_exts[2], "network_tls-extension-count_std_deviation": tls_exts[3],
                "network_tls-record-length_avg": tls_reclen[0], "network_tls-record-length_max": tls_reclen[1],
                "network_tls-record-length_min": tls_reclen[2], "network_tls-record-length_std_deviation": tls_reclen[3],
                # v3.2: watched-port hit counts + content-type tags
                **{f"network_watched-{name}_count": c[f"watched_{name}_count"] for name in WATCHED_PORT_NAMES},
                "network_content-types_all_count": len(c["content_types_seen"]),
                "network_content-types_all": ";".join(sorted(c["content_types_seen"])),
                # v3.3: malformed-packet tracking
                "network_arp-malformed_count": c["arp_malformed_count"],
                "network_tls-parse-error_count": c["tls_parse_error_count"],
                # v3.4: bruteforce-targeted additions
                "network_ssh-kexinit_count": c["ssh_kexinit_count"],
                "network_ssh-kex-algorithm-count_avg": ssh_kex_algos[0],
                "network_ssh-kex-algorithm-count_max": ssh_kex_algos[1],
                "network_ssh-kex-algorithm-count_min": ssh_kex_algos[2],
                "network_ssh-kex-algorithm-count_std_deviation": ssh_kex_algos[3],
                "network_telnet-login-prompt_count": c["telnet_login_prompt_count"],
                "network_auth-port-syn_count": c["auth_port_syn_count"],
            })
    return pd.DataFrame(rows)


def process_one_pcap(task):
    pcap_path, known_macs, per_file_dir, mac_to_name = task
    out_name = safe_network_csv_name(pcap_path)
    out_path = os.path.join(per_file_dir, out_name)
    tmp_path = out_path + ".tmp"
    # v3.3: .parquet extension throughout -- out_path now ends in
    # ".parquet" (7 chars), not ".csv" (4 chars), so the slice used to
    # strip the extension changed from [:-4] to [:-8].
    edges_out_path = out_path[:-8] + ".edges.parquet"
    port_edges_out_path = out_path[:-8] + ".portedges.parquet"
    own_ips_out_path = out_path[:-8] + ".ownips.json"

    if os.path.exists(out_path):
        return ("skipped", out_path, None)

    try:
        counters, own_ip_counts, edges, port_edges, first_ts, last_ts = packet_level_windowed_counts(
            pcap_path, known_macs
        )
        if first_ts is None:
            return ("error", out_path, "no packets found")

        origin_ts = pd.Timestamp(first_ts, unit="s", tz="UTC")
        windowed = build_network_dataframe(counters, known_macs, first_ts, last_ts,
                                            WINDOW_SECONDS, origin_ts)

        labels = parse_label_from_filename(pcap_path)
        source_pcap = os.path.basename(pcap_path)
        windowed["source_pcap"] = source_pcap
        windowed["label1"] = labels["label1"]
        windowed["label2"] = labels["label2"]
        windowed["label3"] = labels["label3"]
        windowed["label4"] = labels["label4"]
        windowed["label_full"] = labels["label_full"]
        windowed["target_device"] = labels["target_device"]
        # device TYPE (router/camera/etc.), not just the MAC -- pulled from the
        # original DataSense CSV via mac_to_name, same source device_key.csv uses.
        windowed["device_name"] = windowed["device_mac"].map(mac_to_name).fillna("unknown")
        # window_start IS the window boundary start; timestamp_end is the other
        # edge of that same 1-second window. (If the original benchmark's
        # "timestamp" field meant a raw per-message timestamp rather than a
        # window boundary, that's a different concept a windowed design can't
        # reconstruct -- this gives you the window's start/end, which is the
        # closest windowed equivalent.)
        windowed["timestamp_start"] = windowed["window_start"]
        windowed["timestamp_end"] = windowed["window_start"] + pd.Timedelta(seconds=WINDOW_SECONDS)

        windowed.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)

        # Edge list (device_mac <-> peer_ip), file-level, for the connection graph
        edge_rows = []
        for (mac, peer_ip), e in edges.items():
            edge_rows.append({
                "source_pcap": source_pcap, "label1": labels["label1"],
                "label2": labels["label2"], "label3": labels["label3"],
                "label4": labels["label4"], "target_device": labels["target_device"],
                "device_mac": mac, "peer_ip": peer_ip,
                "packets_out": e["packets_out"], "bytes_out": e["bytes_out"],
                "packets_in": e["packets_in"], "bytes_in": e["bytes_in"],
                "packets_total": e["packets_out"] + e["packets_in"],
                "bytes_total": e["bytes_out"] + e["bytes_in"],
            })
        pd.DataFrame(edge_rows).to_parquet(edges_out_path, index=False)

        # Port-level edge list (device_mac <-> peer_port), file-level, mirroring
        # the IP edges -- lets you correlate specific ports directly with
        # label1-4/target_device via groupby, without parsing the per-window
        # ports lists.
        port_edge_rows = []
        for (mac, port), e in port_edges.items():
            port_edge_rows.append({
                "source_pcap": source_pcap, "label1": labels["label1"],
                "label2": labels["label2"], "label3": labels["label3"],
                "label4": labels["label4"], "target_device": labels["target_device"],
                "device_mac": mac, "port": port,
                "packets_out": e["packets_out"], "bytes_out": e["bytes_out"],
                "packets_in": e["packets_in"], "bytes_in": e["bytes_in"],
                "packets_total": e["packets_out"] + e["packets_in"],
                "bytes_total": e["bytes_out"] + e["bytes_in"],
            })
        pd.DataFrame(port_edge_rows).to_parquet(port_edges_out_path, index=False)

        # own-IP counts per device, for device_key.csv
        with open(own_ips_out_path, "w", encoding="utf-8") as f:
            json.dump({mac: dict(counts) for mac, counts in own_ip_counts.items()}, f)

        print(f"  [{source_pcap}] -> {len(windowed):,} rows, {len(edge_rows):,} edges")
        return ("done", out_path, len(windowed))
    except Exception as e:
        return ("error", out_path, str(e))


def run_network_lane(category, root_dir, known_macs, mac_to_name):
    if root_dir is None:
        print(f"[network:{category}] No directory configured -- skipping.")
        return

    per_file_dir = NETWORK_PER_FILE_DIRS[category]
    combined_csv = NETWORK_COMBINED_CSVS[category]
    edges_combined_csv = NETWORK_EDGES_CSVS[category]
    port_edges_combined_csv = NETWORK_PORT_EDGES_CSVS[category]
    os.makedirs(per_file_dir, exist_ok=True)

    pcap_files = list_pcap_files(root_dir)
    print(f"\n=== Network lane [{category}]: {len(pcap_files)} pcap files (recursive) ===")

    tasks = []
    skipped_count = 0
    for pf in pcap_files:
        out_path = os.path.join(per_file_dir, safe_network_csv_name(pf))
        if os.path.exists(out_path):
            skipped_count += 1
        else:
            tasks.append((pf, known_macs, per_file_dir, mac_to_name))

    print(f"{skipped_count:,} already done, {len(tasks):,} pending")
    # Use full MAX_WORKERS (capped by pending task count) -- no artificial
    # //3 throttling. Previously this stayed at 1 worker unless there were
    # 18+ pending tasks; now it uses up to MAX_WORKERS as soon as there
    # are that many tasks to run.
    effective_workers = min(MAX_WORKERS, len(tasks)) if tasks else 1
    print(f"Running with {effective_workers} worker process(es)...")

    if tasks:
        with ProcessPoolExecutor(max_workers=effective_workers) as executor:
            futures = {executor.submit(process_one_pcap, t): t for t in tasks}
            for i, future in enumerate(as_completed(futures), 1):
                pf, _, _, _ = futures[future]
                status, out_path, info = future.result()
                if status == "done":
                    print(f"[{i}/{len(tasks)}] DONE  {os.path.basename(pf)} -> {info:,} rows")
                elif status == "skipped":
                    print(f"[{i}/{len(tasks)}] SKIP  {os.path.basename(pf)}")
                else:
                    print(f"[{i}/{len(tasks)}] ERROR {os.path.basename(pf)}: {info}")

    csv_paths = [p for p in glob.glob(os.path.join(per_file_dir, "*.parquet"))
                 if not p.endswith(".edges.parquet") and not p.endswith(".portedges.parquet")]
    if csv_paths:
        # v3.3: read_parquet instead of read_csv -- no per-cell text
        # parsing, typed columns preserved exactly (fixes the earlier
        # DtypeWarning on network_http-methods_all, which was CSV's
        # empty-string-vs-NaN ambiguity, not a real data problem).
        all_dfs = [pd.read_parquet(p) for p in csv_paths]
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_parquet = combined_csv[:-4] + ".parquet"
        combined.to_parquet(combined_parquet, index=False)
        # Also write a .csv alongside, purely for convenience/quick manual
        # inspection -- the .parquet is the one anything downstream
        # (fusion step, iot_cascade) should actually load.
        combined.to_csv(combined_csv, index=False)
        print(f"[network:{category}] Saved {combined_parquet} and {combined_csv} ({len(combined):,} rows)")
    else:
        print(f"[network:{category}] No per-file parquet files found -- nothing to combine.")

    edge_csv_paths = glob.glob(os.path.join(per_file_dir, "*.edges.parquet"))
    edge_csv_paths = [p for p in edge_csv_paths if not p.endswith(".portedges.parquet")]
    if edge_csv_paths:
        all_edge_dfs = [pd.read_parquet(p) for p in edge_csv_paths]
        combined_edges = pd.concat(all_edge_dfs, ignore_index=True)
        combined_edges_parquet = edges_combined_csv[:-4] + ".parquet"
        combined_edges.to_parquet(combined_edges_parquet, index=False)
        combined_edges.to_csv(edges_combined_csv, index=False)
        print(f"[network:{category}] Saved {combined_edges_parquet} and {edges_combined_csv} ({len(combined_edges):,} edges)")
    else:
        print(f"[network:{category}] No per-file edge parquet files found -- nothing to combine.")

    port_edge_csv_paths = glob.glob(os.path.join(per_file_dir, "*.portedges.parquet"))
    if port_edge_csv_paths:
        all_port_edge_dfs = [pd.read_parquet(p) for p in port_edge_csv_paths]
        combined_port_edges = pd.concat(all_port_edge_dfs, ignore_index=True)
        combined_port_edges_parquet = port_edges_combined_csv[:-4] + ".parquet"
        combined_port_edges.to_parquet(combined_port_edges_parquet, index=False)
        combined_port_edges.to_csv(port_edges_combined_csv, index=False)
        print(f"[network:{category}] Saved {combined_port_edges_parquet} and {port_edges_combined_csv} ({len(combined_port_edges):,} port edges)")
    else:
        print(f"[network:{category}] No per-file port-edge parquet files found -- nothing to combine.")


def build_device_key(per_file_dirs, mac_to_name, out_path=DEVICE_KEY_CSV):
    """
    Combine the per-pcap own-IP counts (written alongside each per-file CSV as
    *.ownips.json) into one device_mac -> device_name/IP key, across BOTH the
    attack and benign per-file directories.
    """
    global_ip_counts = defaultdict(lambda: defaultdict(int))
    for per_file_dir in per_file_dirs:
        for jf in glob.glob(os.path.join(per_file_dir, "*.ownips.json")):
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            for mac, ip_counts in data.items():
                for ip, n in ip_counts.items():
                    global_ip_counts[mac][ip] += n

    rows = []
    all_macs = set(mac_to_name) | set(global_ip_counts)
    for mac in sorted(all_macs):
        ip_counts = global_ip_counts.get(mac, {})
        sorted_ips = sorted(ip_counts.items(), key=lambda kv: -kv[1])
        rows.append({
            "device_mac": mac,
            "device_name": mac_to_name.get(mac, "unknown"),
            "primary_ip": sorted_ips[0][0] if sorted_ips else None,
            "all_ips_seen": ";".join(ip for ip, _ in sorted_ips),
            "n_distinct_ips": len(sorted_ips),
        })

    df = pd.DataFrame(rows).sort_values("device_mac").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"\n[device_key] Saved {out_path} ({len(df)} devices)")
    multi_ip = df[df["n_distinct_ips"] > 1]
    if len(multi_ip):
        print(f"  NOTE: {len(multi_ip)} devices used more than one IP across "
              f"the capture set (DHCP renewal, multiple pcaps, etc.) -- "
              f"see all_ips_seen for the full list per device.")
    return df


# ---------------------------------------------------------------------------
# Sensor lane (MQTT JSON, sparse rows only for MACs that actually publish)
# ---------------------------------------------------------------------------

def _new_sensor_stat():
    return {"n": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None}


def _update_sensor_stat(stat, value):
    stat["n"] += 1
    stat["sum"] += value
    stat["sum_sq"] += value * value
    stat["min"] = value if stat["min"] is None else min(stat["min"], value)
    stat["max"] = value if stat["max"] is None else max(stat["max"], value)


def _finalize_sensor_stat(stat):
    if stat["n"] == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = stat["sum"] / stat["n"]
    var = max(stat["sum_sq"] / stat["n"] - mean * mean, 0.0)
    return mean, stat["max"], stat["min"], var ** 0.5


def _new_sensor_counter():
    return {
        "message_count": 0, "value_stat": _new_sensor_stat(),
        "topics_seen": set(), "message_types_seen": set(),
        "interval_stat": _new_sensor_stat(),
    }


def list_sensor_json_files(root_dir):
    pattern = os.path.join(root_dir, "**", "*.json")
    all_json = glob.glob(pattern, recursive=True)
    return sorted(f for f in all_json if not f.endswith(".members.json"))


def safe_sensor_csv_name(json_path):
    """v3.3: returns a .parquet filename -- see safe_network_csv_name's
    docstring for why."""
    parent = os.path.basename(os.path.dirname(json_path))
    base = os.path.splitext(os.path.basename(json_path))[0]
    return f"{parent}__{base}.parquet" if parent else f"{base}.parquet"


def parse_sensor_jsonl(json_path, valid_macs, window_seconds=WINDOW_SECONDS):
    counters = defaultdict(_new_sensor_counter)
    last_seen_per_device = {}
    count, matched_count, skipped_non_numeric = 0, 0, 0

    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            count += 1
            if count % 200000 == 0:
                print(f"    scanned {count:,} messages")

            try:
                rec = json.loads(line)
                mac = rec["general"]["mac"].lower()
                if mac not in valid_macs:
                    continue
                ts_str = rec["@timestamp"]
                ts = datetime.datetime.strptime(
                    ts_str, "%Y-%m-%dT%H:%M:%S.%fZ"
                ).replace(tzinfo=datetime.timezone.utc).timestamp()
                mqtt = rec.get("mqtt", {})
                value = mqtt.get("message_value")
                topic = mqtt.get("topic")
                msg_type = mqtt.get("message_type")
            except (KeyError, ValueError, json.JSONDecodeError):
                continue

            matched_count += 1
            window_index = int(ts // window_seconds) * window_seconds
            c = counters[(window_index, mac)]
            c["message_count"] += 1
            if topic:
                c["topics_seen"].add(topic)
            if msg_type:
                c["message_types_seen"].add(msg_type)

            if isinstance(value, (int, float)):
                _update_sensor_stat(c["value_stat"], float(value))
            else:
                skipped_non_numeric += 1

            if mac in last_seen_per_device:
                _update_sensor_stat(c["interval_stat"], ts - last_seen_per_device[mac])
            last_seen_per_device[mac] = ts

    print(f"    done: {count:,} lines, {matched_count:,} matched, "
          f"{skipped_non_numeric:,} non-numeric skipped")
    return counters


def build_sensor_dataframe(counters, window_seconds=WINDOW_SECONDS):
    rows = []
    for (window_index, mac), c in counters.items():
        ts = pd.Timestamp(window_index, unit="s", tz="UTC")
        v_avg, v_max, v_min, v_std = _finalize_sensor_stat(c["value_stat"])
        i_avg, i_max, i_min, i_std = _finalize_sensor_stat(c["interval_stat"])
        rows.append({
            "window_start": ts, "device_mac": mac,
            "log_messages_count": c["message_count"],
            "log_data-ranges_avg": v_avg, "log_data-ranges_max": v_max,
            "log_data-ranges_min": v_min, "log_data-ranges_std_deviation": v_std,
            "log_data-types_count": len(c["message_types_seen"] | c["topics_seen"]),
            "log_data-types": ";".join(sorted(c["message_types_seen"] | c["topics_seen"])),
            "log_interval-messages_avg": i_avg,
            "log_interval-messages_max": i_max,
            "log_interval-messages_min": i_min,
            "log_interval-messages_std_deviation": i_std,
        })
    return pd.DataFrame(rows).sort_values(["window_start", "device_mac"]).reset_index(drop=True)


def process_one_sensor_json(task):
    json_path, valid_macs, per_file_dir, mac_to_name = task
    out_name = safe_sensor_csv_name(json_path)
    out_path = os.path.join(per_file_dir, out_name)
    tmp_path = out_path + ".tmp"

    if os.path.exists(out_path):
        return ("skipped", out_path, None)

    try:
        t0 = time.time()
        counters = parse_sensor_jsonl(json_path, valid_macs)
        t1 = time.time()

        if not counters:
            return ("error", out_path, "no matching sensor messages found")

        windowed = build_sensor_dataframe(counters)
        labels = parse_label_from_filename(json_path)
        windowed["source_json"] = os.path.basename(json_path)
        windowed["label1"] = labels["label1"]
        windowed["label2"] = labels["label2"]
        windowed["label3"] = labels["label3"]
        windowed["label4"] = labels["label4"]
        windowed["label_full"] = labels["label_full"]                     
        windowed["target_device"] = labels["target_device"]
        windowed["device_name"] = windowed["device_mac"].map(mac_to_name).fillna("unknown") 
        windowed["timestamp_start"] = windowed["window_start"]           
        windowed["timestamp_end"] = windowed["window_start"] + pd.Timedelta(seconds=WINDOW_SECONDS)  
    
        windowed.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)
        print(f"  [{os.path.basename(json_path)}] parse: {t1 - t0:.1f}s -> {len(windowed):,} rows")
        return ("done", out_path, len(windowed))
    except Exception as e:
        return ("error", out_path, str(e))


def run_sensor_lane(category, root_dir, valid_macs, mac_to_name):
    if root_dir is None:
        print(f"[sensor:{category}] No directory configured -- skipping.")
        return

    per_file_dir = SENSOR_PER_FILE_DIRS[category]
    combined_csv = SENSOR_COMBINED_CSVS[category]
    os.makedirs(per_file_dir, exist_ok=True)

    json_files = list_sensor_json_files(root_dir)
    print(f"\n=== Sensor lane [{category}]: {len(json_files)} json files (recursive) ===")

    tasks = []
    skipped_count = 0
    for jf in json_files:
        out_path = os.path.join(per_file_dir, safe_sensor_csv_name(jf))
        if os.path.exists(out_path):
            skipped_count += 1
        else:
            tasks.append((jf, valid_macs, per_file_dir, mac_to_name))

    print(f"{skipped_count:,} already done, {len(tasks):,} pending")
    effective_workers = min(MAX_WORKERS, len(tasks)) if tasks else 1
    print(f"Running with {effective_workers} worker process(es)...")

    if tasks:
        with ProcessPoolExecutor(max_workers=effective_workers) as executor:
            futures = {executor.submit(process_one_sensor_json, t): t for t in tasks}
            for i, future in enumerate(as_completed(futures), 1):
                jf, _, _, _ = futures[future]
                status, out_path, info = future.result()
                if status == "done":
                    print(f"[{i}/{len(tasks)}] DONE  {os.path.basename(jf)} -> {info:,} rows")
                elif status == "skipped":
                    print(f"[{i}/{len(tasks)}] SKIP  {os.path.basename(jf)}")
                else:
                    print(f"[{i}/{len(tasks)}] ERROR {os.path.basename(jf)}: {info}")

    csv_paths = glob.glob(os.path.join(per_file_dir, "*.parquet"))
    if csv_paths:
        all_dfs = [pd.read_parquet(p) for p in csv_paths]
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_parquet = combined_csv[:-4] + ".parquet"
        combined.to_parquet(combined_parquet, index=False)
        combined.to_csv(combined_csv, index=False)
        print(f"[sensor:{category}] Saved {combined_parquet} and {combined_csv} ({len(combined):,} rows)")
    else:
        print(f"[sensor:{category}] No per-file parquet files found -- nothing to combine.")


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------

def human_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def summarize_file(label, path, chunk_size=250_000):
    if not os.path.exists(path):
        return {"label": label, "path": path, "error": "FILE NOT FOUND"}

    file_size = os.path.getsize(path)
    total_rows = 0
    columns, dtypes, null_counts = None, None, None
    label1_counts = {}
    device_macs = set()
    window_min, window_max = None, None
    dup_rows_within_chunks = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        total_rows += len(chunk)
        if columns is None:
            columns = list(chunk.columns)
            dtypes = chunk.dtypes.astype(str).to_dict()
            null_counts = {c: 0 for c in columns}

        for c in columns:
            if c in chunk.columns:
                null_counts[c] += int(chunk[c].isna().sum())

        if "label1" in chunk.columns:
            for k, v in chunk["label1"].value_counts(dropna=False).items():
                label1_counts[k] = label1_counts.get(k, 0) + int(v)

        if "device_mac" in chunk.columns:
            device_macs.update(chunk["device_mac"].dropna().astype(str).str.lower().unique())

        if "window_start" in chunk.columns:
            try:
                ws = pd.to_datetime(chunk["window_start"], errors="coerce", utc=True)
                cmin, cmax = ws.min(), ws.max()
                if pd.notna(cmin):
                    window_min = cmin if window_min is None else min(window_min, cmin)
                if pd.notna(cmax):
                    window_max = cmax if window_max is None else max(window_max, cmax)
            except Exception:
                pass

        dup_rows_within_chunks += int(chunk.duplicated().sum())

    return {
        "label": label, "path": path,
        "file_size_bytes": file_size, "file_size_human": human_bytes(file_size),
        "total_rows": total_rows, "n_columns": len(columns) if columns else 0,
        "columns": columns, "dtypes": dtypes, "null_counts": null_counts,
        "label1_counts": label1_counts, "n_unique_device_mac": len(device_macs),
        "window_start_min": str(window_min) if window_min is not None else None,
        "window_start_max": str(window_max) if window_max is not None else None,
        "approx_duplicate_rows_within_chunks": dup_rows_within_chunks,
    }


def format_summary_md(summary):
    lines = [f"## {summary['label']}  (`{summary['path']}`)\n"]
    if summary.get("error"):
        lines.append(f"**{summary['error']}**\n")
        return "\n".join(lines)

    lines.append(f"- File size: {summary['file_size_human']} ({summary['file_size_bytes']:,} bytes)")
    lines.append(f"- Total rows: {summary['total_rows']:,}")
    lines.append(f"- Total columns: {summary['n_columns']}")
    if summary["n_unique_device_mac"]:
        lines.append(f"- Unique device_mac values: {summary['n_unique_device_mac']}")
    if summary["window_start_min"] or summary["window_start_max"]:
        lines.append(f"- window_start range: {summary['window_start_min']} to {summary['window_start_max']}")
    lines.append(f"- Approx. exact-duplicate rows (within-chunk only): "
                 f"{summary['approx_duplicate_rows_within_chunks']:,}")

    if summary["label1_counts"]:
        lines.append("\n**label1 breakdown (contamination check):**\n")
        lines.append("| label1 | row count |")
        lines.append("|---|---|")
        for k, v in sorted(summary["label1_counts"].items(), key=lambda x: -x[1]):
            lines.append(f"| {k} | {v:,} |")
        if len(summary["label1_counts"]) > 1:
            lines.append(f"\n**WARNING: mixed label1 values found in this file -- "
                         f"split before fusion join.**")

    lines.append("\n**Columns and dtypes:**\n")
    lines.append("| column | dtype | null count | null % |")
    lines.append("|---|---|---|---|")
    total_rows = summary["total_rows"] or 1
    for c in summary["columns"]:
        nulls = summary["null_counts"].get(c, 0)
        lines.append(f"| {c} | {summary['dtypes'].get(c)} | {nulls:,} | {100.0 * nulls / total_rows:.1f}% |")

    lines.append("\n---\n")
    return "\n".join(lines)


def run_validation():
    files = {
        "attacks_network": NETWORK_COMBINED_CSVS["attack"],
        "benign_network": NETWORK_COMBINED_CSVS["benign"],
        "attacks_sensor": SENSOR_COMBINED_CSVS["attack"],
        "benign_sensor": SENSOR_COMBINED_CSVS["benign"],
    }

    print("\n=== Validation pass ===")
    md_sections = ["# CSV Summary Report\n"]
    by_label = {}
    for label, path in files.items():
        print(f"Summarizing {label} ({path}) ...")
        summary = summarize_file(label, path)
        by_label[label] = summary
        md_sections.append(format_summary_md(summary))
        if summary.get("error"):
            print(f"  {summary['error']}")
        else:
            print(f"  rows={summary['total_rows']:,}  cols={summary['n_columns']}  "
                  f"size={summary['file_size_human']}")
            if summary["label1_counts"]:
                print(f"  label1: {summary['label1_counts']}")

    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections))
    print(f"\nFull markdown summary written to: {SUMMARY_MD}")

    print("\n--- Cross-file checks ---")
    for key in ("attacks_sensor", "benign_sensor", "attacks_network", "benign_network"):
        s = by_label.get(key)
        if s and not s.get("error") and s["label1_counts"] and len(s["label1_counts"]) > 1:
            print(f"WARNING: {key} contains mixed label1 values: {s['label1_counts']} "
                  f"-- split before fusion join.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    known_macs, mac_to_name = get_known_devices()

    run_network_lane("attack", NETWORK_ATTACK_DIR, known_macs, mac_to_name)
    run_network_lane("benign", NETWORK_BENIGN_DIR, known_macs, mac_to_name)

    run_sensor_lane("attack", SENSOR_ATTACK_DIR, known_macs, mac_to_name)
    run_sensor_lane("benign", SENSOR_BENIGN_DIR, known_macs, mac_to_name)

    build_device_key(
        [NETWORK_PER_FILE_DIRS["attack"], NETWORK_PER_FILE_DIRS["benign"]],
        mac_to_name,
    )

    run_validation()