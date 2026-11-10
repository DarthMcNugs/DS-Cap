# CSV Summary Report

## attacks_network  (`all_attacks_network_features.csv`)

- File size: 654.9 MB (686,748,524 bytes)
- Total rows: 2,436,674
- Total columns: 35
- Unique device_mac values: 38
- window_start range: 2025-01-15 13:04:54.283773661+00:00 to 2025-06-12 19:11:55.401281595+00:00
- Approx. exact-duplicate rows (within 250k-row chunks, not global): 0

**label1 breakdown (attack vs benign contamination check):**

| label1 | row count |
|---|---|
| attack | 2,295,694 |
| nan | 140,980 |

**Columns and dtypes:**

| column | dtype | null count | null % |
|---|---|---|---|
| window_start | str | 0 | 0.0% |
| window_index | int64 | 0 | 0.0% |
| device_mac | str | 0 | 0.0% |
| network_packets_all_count | int64 | 0 | 0.0% |
| network_packet-size_avg | float64 | 0 | 0.0% |
| network_packet-size_max | float64 | 0 | 0.0% |
| network_packet-size_min | float64 | 0 | 0.0% |
| network_packet-size_std_deviation | float64 | 0 | 0.0% |
| network_payload-length_avg | float64 | 0 | 0.0% |
| network_payload-length_max | float64 | 0 | 0.0% |
| network_payload-length_min | float64 | 0 | 0.0% |
| network_payload-length_std_deviation | float64 | 0 | 0.0% |
| network_ttl_avg | float64 | 0 | 0.0% |
| network_ttl_max | float64 | 0 | 0.0% |
| network_ttl_min | float64 | 0 | 0.0% |
| network_ttl_std_deviation | float64 | 0 | 0.0% |
| network_window-size_avg | float64 | 0 | 0.0% |
| network_window-size_max | float64 | 0 | 0.0% |
| network_window-size_min | float64 | 0 | 0.0% |
| network_window-size_std_deviation | float64 | 0 | 0.0% |
| network_ips_all_count | int64 | 0 | 0.0% |
| network_ports_all_count | int64 | 0 | 0.0% |
| network_tcp-flags-syn_count | int64 | 0 | 0.0% |
| network_tcp-flags-fin_count | int64 | 0 | 0.0% |
| network_tcp-flags-ack_count | int64 | 0 | 0.0% |
| network_tcp-flags-psh_count | int64 | 0 | 0.0% |
| network_tcp-flags-rst_count | int64 | 0 | 0.0% |
| source_archive | str | 0 | 0.0% |
| source_pcap | str | 0 | 0.0% |
| attack_category | str | 2,295,694 | 94.2% |
| label1 | str | 140,980 | 5.8% |
| label2 | str | 140,980 | 5.8% |
| label3 | str | 140,980 | 5.8% |
| label4 | str | 140,980 | 5.8% |
| target_device | str | 140,980 | 5.8% |

---

## attacks_sensor  (`all_attacks_sensor_features.csv`)

- File size: 93.2 MB (97,775,665 bytes)
- Total rows: 471,473
- Total columns: 15
- Unique device_mac values: 14
- window_start range: 2025-01-15 13:04:56+00:00 to 2025-06-12 19:11:55+00:00
- Approx. exact-duplicate rows (within 250k-row chunks, not global): 17,456

**label1 breakdown (attack vs benign contamination check):**

| label1 | row count |
|---|---|
| attack | 471,473 |

**Columns and dtypes:**

| column | dtype | null count | null % |
|---|---|---|---|
| window_start | str | 0 | 0.0% |
| device_mac | str | 0 | 0.0% |
| log_messages_count | int64 | 0 | 0.0% |
| log_data-ranges_avg | float64 | 0 | 0.0% |
| log_data-ranges_max | float64 | 0 | 0.0% |
| log_data-ranges_min | float64 | 0 | 0.0% |
| log_data-ranges_std_deviation | float64 | 0 | 0.0% |
| log_data-types_count | int64 | 0 | 0.0% |
| log_interval-messages_avg | float64 | 0 | 0.0% |
| source_json | str | 0 | 0.0% |
| label1 | str | 0 | 0.0% |
| label2 | str | 0 | 0.0% |
| label3 | str | 0 | 0.0% |
| label4 | str | 0 | 0.0% |
| target_device | str | 0 | 0.0% |

---

## benign_sensor  (`all_benign_sensor_features.csv`)

- File size: 215.2 MB (225,677,091 bytes)
- Total rows: 1,279,775
- Total columns: 15
- Unique device_mac values: 14
- window_start range: 2025-01-15 13:04:56+00:00 to 2025-09-10 02:09:39+00:00
- Approx. exact-duplicate rows (within 250k-row chunks, not global): 0

**label1 breakdown (attack vs benign contamination check):**

| label1 | row count |
|---|---|
| unknown | 808,302 |
| attack | 471,473 |

**Columns and dtypes:**

| column | dtype | null count | null % |
|---|---|---|---|
| window_start | str | 0 | 0.0% |
| device_mac | str | 0 | 0.0% |
| log_messages_count | int64 | 0 | 0.0% |
| log_data-ranges_avg | float64 | 0 | 0.0% |
| log_data-ranges_max | float64 | 0 | 0.0% |
| log_data-ranges_min | float64 | 0 | 0.0% |
| log_data-ranges_std_deviation | float64 | 0 | 0.0% |
| log_data-types_count | int64 | 0 | 0.0% |
| log_interval-messages_avg | float64 | 0 | 0.0% |
| source_json | str | 0 | 0.0% |
| label1 | str | 0 | 0.0% |
| label2 | str | 0 | 0.0% |
| label3 | str | 0 | 0.0% |
| label4 | str | 0 | 0.0% |
| target_device | str | 0 | 0.0% |

---

## benign_network  (`benign_network_features_corrected.csv`)

- File size: 20.6 MB (21,605,591 bytes)
- Total rows: 136,800
- Total columns: 27
- Unique device_mac values: 38
- window_start range: 2025-09-09 14:09:40.400000+00:00 to 2025-09-09 15:09:39.400000+00:00
- Approx. exact-duplicate rows (within 250k-row chunks, not global): 0

**Columns and dtypes:**

| column | dtype | null count | null % |
|---|---|---|---|
| window_start | str | 0 | 0.0% |
| window_index | int64 | 0 | 0.0% |
| device_mac | str | 0 | 0.0% |
| network_packets_all_count | int64 | 0 | 0.0% |
| network_packet-size_avg | float64 | 0 | 0.0% |
| network_packet-size_max | float64 | 0 | 0.0% |
| network_packet-size_min | float64 | 0 | 0.0% |
| network_packet-size_std_deviation | float64 | 0 | 0.0% |
| network_payload-length_avg | float64 | 0 | 0.0% |
| network_payload-length_max | float64 | 0 | 0.0% |
| network_payload-length_min | float64 | 0 | 0.0% |
| network_payload-length_std_deviation | float64 | 0 | 0.0% |
| network_ttl_avg | float64 | 0 | 0.0% |
| network_ttl_max | float64 | 0 | 0.0% |
| network_ttl_min | float64 | 0 | 0.0% |
| network_ttl_std_deviation | float64 | 0 | 0.0% |
| network_window-size_avg | float64 | 0 | 0.0% |
| network_window-size_max | float64 | 0 | 0.0% |
| network_window-size_min | float64 | 0 | 0.0% |
| network_window-size_std_deviation | float64 | 0 | 0.0% |
| network_ips_all_count | int64 | 0 | 0.0% |
| network_ports_all_count | int64 | 0 | 0.0% |
| network_tcp-flags-syn_count | int64 | 0 | 0.0% |
| network_tcp-flags-fin_count | int64 | 0 | 0.0% |
| network_tcp-flags-ack_count | int64 | 0 | 0.0% |
| network_tcp-flags-psh_count | int64 | 0 | 0.0% |
| network_tcp-flags-rst_count | int64 | 0 | 0.0% |

---
