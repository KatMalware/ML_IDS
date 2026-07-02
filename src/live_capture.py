"""
Real-time network packet capture and flow feature extraction.

Uses Scapy for packet sniffing and aggregates raw packets into
network flows with statistical features matching the CICIDS2017 dataset format.
Thread-safe design supports concurrent capture and feature retrieval.
"""

import sys
import time
import logging
import threading
import statistics
from pathlib import Path
from typing import Optional, Callable, Dict, List, Any, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup – allow running from project root or src/
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_INTERFACE, FLOW_TIMEOUT, CAPTURE_COUNT

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# Type alias for a 5-tuple flow key
FlowKey = Tuple[str, str, int, int, int]


class PacketCapture:
    """Capture live network traffic and extract per-flow statistical features.

    Features are aggregated to match the CICIDS2017 schema so that they
    can be fed directly into models trained on that dataset.
    """

    # TCP flag bit-masks (Scapy uses a FlagValue; we also accept ints)
    _FLAG_NAMES = ("S", "F", "R", "P", "A", "U")

    def __init__(self, interface: str = DEFAULT_INTERFACE, timeout: int = FLOW_TIMEOUT) -> None:
        """Initialise capture parameters.

        Args:
            interface: Network interface to capture on (e.g. ``eth0``).
            timeout:   Flow inactivity timeout in seconds.
        """
        self.interface: str = interface
        self.timeout: int = timeout

        # Flow table: FlowKey -> list of packet-info dicts
        self._flow_table: Dict[FlowKey, List[Dict[str, Any]]] = {}
        self._lock: threading.Lock = threading.Lock()
        self._packet_count: int = 0
        self._running: bool = False

        logger.info(
            "PacketCapture initialised  interface=%s  timeout=%ss",
            self.interface,
            self.timeout,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_capture(
        self,
        count: int = CAPTURE_COUNT,
        callback: Optional[Callable] = None,
    ) -> None:
        """Start sniffing packets on the configured interface.

        Args:
            count:    Number of packets to capture (``0`` = unlimited).
            callback: Optional function called after each packet is processed.
                      Receives the extracted packet-info dict.
        """
        # Lazy-import scapy so the rest of the module can be imported
        # even when scapy (or libpcap) is not installed.
        try:
            from scapy.all import sniff  # type: ignore[import-untyped]
        except ImportError as exc:
            logger.error("Scapy is required for live capture: %s", exc)
            raise

        self._running = True
        self._callback = callback
        logger.info(
            "Starting capture on %s  count=%s",
            self.interface,
            count if count else "unlimited",
        )

        try:
            sniff(
                iface=self.interface,
                count=count,
                store=0,
                prn=self._process_packet,
                stop_filter=lambda _: not self._running,
            )
        except PermissionError:
            logger.error(
                "Permission denied — live capture usually requires root / CAP_NET_RAW."
            )
            raise
        except Exception:
            logger.exception("Unexpected error during packet capture")
            raise
        finally:
            self._running = False

    def stop_capture(self) -> None:
        """Signal the sniffer to stop after the current packet."""
        self._running = False
        logger.info("Capture stop requested")

    def get_flow_features(self) -> pd.DataFrame:
        """Aggregate current flows and return features as a DataFrame.

        Each row represents one network flow.  Expired flows (older than
        ``self.timeout``) are removed from the flow table after aggregation.

        Returns:
            ``pd.DataFrame`` with CICIDS2017-compatible feature columns.
        """
        aggregated_flows: List[Dict[str, Any]] = []
        expired_keys: List[FlowKey] = []
        now = time.time()

        with self._lock:
            for key, packets in self._flow_table.items():
                if not packets:
                    continue
                flow = self._aggregate_flow(packets)
                flow["src_ip"] = key[0]
                flow["dst_ip"] = key[1]
                flow["src_port"] = key[2]
                flow["dst_port"] = key[3]
                flow["protocol"] = key[4]
                aggregated_flows.append(flow)

                # Mark expired flows for cleanup
                last_ts = packets[-1].get("timestamp", 0)
                if now - last_ts > self.timeout:
                    expired_keys.append(key)

            # Evict expired flows
            for key in expired_keys:
                del self._flow_table[key]

        if not aggregated_flows:
            logger.debug("No flows to aggregate")
            return pd.DataFrame()

        df = pd.DataFrame(aggregated_flows)
        logger.info("Aggregated %d flows  (%d expired & evicted)", len(df), len(expired_keys))
        return df

    @property
    def packet_count(self) -> int:
        """Total number of packets processed so far."""
        return self._packet_count

    @property
    def flow_count(self) -> int:
        """Number of active flows in the flow table."""
        with self._lock:
            return len(self._flow_table)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_packet(self, packet: Any) -> None:
        """Extract features from a single captured packet and store in the flow table.

        Args:
            packet: A Scapy packet object.
        """
        try:
            from scapy.layers.inet import IP, TCP, UDP  # type: ignore[import-untyped]
        except ImportError:
            return

        if not packet.haslayer(IP):
            return

        ip_layer = packet[IP]
        src_ip: str = ip_layer.src
        dst_ip: str = ip_layer.dst
        protocol: int = ip_layer.proto
        pkt_len: int = len(packet)

        src_port: int = 0
        dst_port: int = 0
        flags: Dict[str, bool] = {f: False for f in self._FLAG_NAMES}

        if packet.haslayer(TCP):
            tcp = packet[TCP]
            src_port = tcp.sport
            dst_port = tcp.dport
            flag_val = str(tcp.flags)
            for f in self._FLAG_NAMES:
                flags[f] = f in flag_val
        elif packet.haslayer(UDP):
            udp = packet[UDP]
            src_port = udp.sport
            dst_port = udp.dport

        pkt_info: Dict[str, Any] = {
            "timestamp": float(packet.time),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": protocol,
            "length": pkt_len,
            "flags": flags,
        }

        # Canonical flow key (ordered by first-seen direction)
        flow_key: FlowKey = (src_ip, dst_ip, src_port, dst_port, protocol)

        with self._lock:
            self._flow_table.setdefault(flow_key, []).append(pkt_info)
            self._packet_count += 1

        if self._packet_count % 500 == 0:
            logger.info("Processed %d packets  (%d active flows)", self._packet_count, self.flow_count)

        # Optional user callback
        cb = getattr(self, "_callback", None)
        if cb is not None:
            try:
                cb(pkt_info)
            except Exception:
                logger.exception("Error in user callback")

    def _aggregate_flow(self, packets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate a list of packet-info dicts into a single flow record.

        Forward packets originate from the source of the *first* packet in the
        list; all others are backward packets.

        Args:
            packets: Non-empty list of packet-info dictionaries.

        Returns:
            Dictionary of CICIDS2017-compatible flow features.
        """
        initiator_ip: str = packets[0]["src_ip"]

        fwd_lengths: List[int] = []
        bwd_lengths: List[int] = []
        fwd_times: List[float] = []
        bwd_times: List[float] = []

        flag_counts = {f: 0 for f in ("S", "F", "R", "P", "A", "U")}
        total_bytes = 0

        for pkt in packets:
            length = pkt["length"]
            total_bytes += length

            if pkt["src_ip"] == initiator_ip:
                fwd_lengths.append(length)
                fwd_times.append(pkt["timestamp"])
            else:
                bwd_lengths.append(length)
                bwd_times.append(pkt["timestamp"])

            for flag, present in pkt.get("flags", {}).items():
                if present:
                    flag_counts[flag] = flag_counts.get(flag, 0) + 1

        # --- Timing --------------------------------------------------
        timestamps = [p["timestamp"] for p in packets]
        flow_start = min(timestamps)
        flow_end = max(timestamps)
        flow_duration_sec = max(flow_end - flow_start, 1e-6)  # avoid /0

        # CICIDS2017 stores durations in MICROSECONDS
        flow_duration_us = flow_duration_sec * 1e6

        # Inter-arrival times (also in microseconds)
        fwd_iats = _inter_arrival_times(sorted(fwd_times))
        bwd_iats = _inter_arrival_times(sorted(bwd_times))
        fwd_iats_us = [t * 1e6 for t in fwd_iats]
        bwd_iats_us = [t * 1e6 for t in bwd_iats]

        # --- Build feature dict --------------------------------------
        flow: Dict[str, Any] = {
            "flow_duration": flow_duration_us,
            "total_fwd_packets": len(fwd_lengths),
            "total_bwd_packets": len(bwd_lengths),

            # Forward packet length stats
            "fwd_packet_length_mean": _safe_mean(fwd_lengths),
            "fwd_packet_length_std": _safe_std(fwd_lengths),
            "fwd_packet_length_max": max(fwd_lengths) if fwd_lengths else 0,
            "fwd_packet_length_min": min(fwd_lengths) if fwd_lengths else 0,

            # Backward packet length stats
            "bwd_packet_length_mean": _safe_mean(bwd_lengths),
            "bwd_packet_length_std": _safe_std(bwd_lengths),
            "bwd_packet_length_max": max(bwd_lengths) if bwd_lengths else 0,
            "bwd_packet_length_min": min(bwd_lengths) if bwd_lengths else 0,

            # Flow-level rate stats (bytes/s and packets/s use seconds)
            "flow_bytes_per_s": total_bytes / flow_duration_sec,
            "flow_packets_per_s": len(packets) / flow_duration_sec,

            # Inter-arrival times (microseconds to match CICIDS2017)
            "fwd_iat_mean": _safe_mean(fwd_iats_us),
            "bwd_iat_mean": _safe_mean(bwd_iats_us),

            # TCP flag counts
            "syn_flag_count": flag_counts["S"],
            "fin_flag_count": flag_counts["F"],
            "rst_flag_count": flag_counts["R"],
            "psh_flag_count": flag_counts["P"],
            "ack_flag_count": flag_counts["A"],
            "urg_flag_count": flag_counts["U"],
        }

        return flow


# ======================================================================
# Module-level helpers
# ======================================================================

def _inter_arrival_times(sorted_times: List[float]) -> List[float]:
    """Compute successive inter-arrival times from a sorted list of timestamps."""
    if len(sorted_times) < 2:
        return []
    return [sorted_times[i] - sorted_times[i - 1] for i in range(1, len(sorted_times))]


def _safe_mean(values: List[float]) -> float:
    """Return mean of *values*, or ``0.0`` if the list is empty."""
    return float(np.mean(values)) if values else 0.0


def _safe_std(values: List[float]) -> float:
    """Return (population) standard deviation, or ``0.0`` if empty."""
    return float(np.std(values)) if values else 0.0
