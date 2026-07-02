#!/usr/bin/env python3
"""
ML-IDS — Real-time Intrusion Detection CLI
===========================================

Entry point for live network monitoring and offline PCAP analysis.
Captures packets, extracts flow features, classifies them with a
pre-trained model, and prints colour-coded alerts to the terminal.

Usage examples
--------------
Live capture (requires root)::

    sudo python detect.py --model models/random_forest.joblib --interface eth0

Offline PCAP analysis::

    python detect.py --model models/random_forest.joblib --pcap data/sample.pcap

With scaler and label-encoder::

    sudo python detect.py \\
        --model   models/random_forest.joblib \\
        --scaler  models/scaler.joblib \\
        --label-encoder models/label_encoder.joblib
"""

import sys
import os
import time
import logging
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_INTERFACE,
    CAPTURE_COUNT,
    ALERT_LOG_FILE,
    MODELS_DIR,
    NORMAL_LABEL,
)
from src.live_capture import PacketCapture
from src.classifier import RealTimeClassifier

logger = logging.getLogger("ml_ids.detect")

# ======================================================================
# ANSI colour codes
# ======================================================================
COLOURS = {
    "CRITICAL": "\033[1;91m",   # bold red
    "HIGH":     "\033[1;33m",   # bold orange/yellow
    "MEDIUM":   "\033[1;93m",   # yellow
    "LOW":      "\033[1;92m",   # green
    "INFO":     "\033[1;96m",   # cyan
}
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[1;36m"
DIM    = "\033[2m"
GREEN  = "\033[1;92m"
RED    = "\033[1;91m"


# ======================================================================
# Banner
# ======================================================================
BANNER = rf"""
{CYAN}╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   ███╗   ███╗██╗         ██╗██████╗ ███████╗                     ║
║   ████╗ ████║██║         ██║██╔══██╗██╔════╝                     ║
║   ██╔████╔██║██║         ██║██║  ██║███████╗                     ║
║   ██║╚██╔╝██║██║         ██║██║  ██║╚════██║                     ║
║   ██║ ╚═╝ ██║███████╗    ██║██████╔╝███████║                     ║
║   ╚═╝     ╚═╝╚══════╝    ╚═╝╚═════╝ ╚══════╝                     ║
║                                                                  ║
║   {GREEN}Machine Learning Intrusion Detection System{CYAN}                    ║
║   {DIM}Real-time network threat detection powered by ML{RESET}{CYAN}              ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝{RESET}
"""


def print_banner() -> None:
    """Print the startup ASCII art banner."""
    print(BANNER)


# ======================================================================
# Alert formatting
# ======================================================================

def format_alert(alert: dict) -> str:
    """Produce a coloured, human-readable alert string.

    Args:
        alert: Alert dictionary from :class:`RealTimeClassifier`.

    Returns:
        Formatted string ready for terminal output.
    """
    severity = alert.get("severity", "INFO")
    colour = COLOURS.get(severity, COLOURS["INFO"])
    confidence_pct = alert.get("confidence", 0) * 100

    src = alert.get("src_ip", "—")
    dst = alert.get("dst_ip", "—")
    src_port = alert.get("src_port", "")
    dst_port = alert.get("dst_port", "")

    src_str = f"{src}:{src_port}" if src_port else src
    dst_str = f"{dst}:{dst_port}" if dst_port else dst

    ts = alert.get("timestamp", "")
    if "T" in str(ts):
        ts = str(ts).split("T")[1][:8]  # HH:MM:SS

    lines = (
        f"  {colour}┌──────────────────────────────────────────────────────┐{RESET}\n"
        f"  {colour}│  ⚠  ALERT  [{severity:^8s}]  {ts:>8s}                     {colour}│{RESET}\n"
        f"  {colour}├──────────────────────────────────────────────────────┤{RESET}\n"
        f"  {colour}│  Prediction : {alert.get('prediction', '?'):<38s} │{RESET}\n"
        f"  {colour}│  Category   : {alert.get('attack_type', '?'):<38s} │{RESET}\n"
        f"  {colour}│  Confidence : {confidence_pct:5.1f}%{' ' * 32}│{RESET}\n"
        f"  {colour}│  Source     : {src_str:<38s} │{RESET}\n"
        f"  {colour}│  Dest       : {dst_str:<38s} │{RESET}\n"
        f"  {colour}└──────────────────────────────────────────────────────┘{RESET}"
    )
    return lines


def print_status_line(pkt_count: int, flow_count: int, alert_count: int) -> None:
    """Overwrite the current terminal line with a live status summary."""
    status = (
        f"\r{DIM}[{GREEN}●{RESET}{DIM}]{RESET} "
        f"Packets: {BOLD}{pkt_count}{RESET}  "
        f"Flows: {BOLD}{flow_count}{RESET}  "
        f"Alerts: {RED}{alert_count}{RESET}  "
        f"{DIM}(Ctrl+C to stop){RESET}"
    )
    sys.stdout.write(status)
    sys.stdout.flush()


# ======================================================================
# PCAP (offline) analysis
# ======================================================================

def analyse_pcap(
    pcap_path: str,
    classifier: RealTimeClassifier,
    output_path: str | None = None,
) -> None:
    """Read a PCAP file, extract flows, and classify them.

    Args:
        pcap_path:   Path to the ``.pcap`` file.
        classifier:  An initialised :class:`RealTimeClassifier`.
        output_path: Optional override for the alert log file.
    """
    try:
        from scapy.all import rdpcap  # type: ignore[import-untyped]
    except ImportError:
        logger.error("Scapy is required for PCAP analysis")
        return

    pcap_file = Path(pcap_path)
    if not pcap_file.exists():
        logger.error("PCAP file not found: %s", pcap_file)
        return

    print(f"\n{CYAN}[*] Reading PCAP: {pcap_file}{RESET}")
    packets = rdpcap(str(pcap_file))
    print(f"{CYAN}[*] Loaded {len(packets)} packets{RESET}\n")

    # Feed packets through capture engine
    capture = PacketCapture()
    for pkt in packets:
        capture._process_packet(pkt)

    flows_df = capture.get_flow_features()
    if flows_df.empty:
        print(f"{RED}[!] No flows extracted from PCAP{RESET}")
        return

    print(f"{GREEN}[+] Extracted {len(flows_df)} flows{RESET}\n")

    # Classify
    results = classifier.classify_batch(flows_df)

    # Summary
    attacks = [r for r in results if r["prediction"] != NORMAL_LABEL]
    benign  = [r for r in results if r["prediction"] == NORMAL_LABEL]

    print(f"{BOLD}{'═' * 56}{RESET}")
    print(f"{BOLD}  ANALYSIS SUMMARY{RESET}")
    print(f"{BOLD}{'═' * 56}{RESET}")
    print(f"  Total flows analysed : {len(results)}")
    print(f"  {RED}Attacks detected     : {len(attacks)}{RESET}")
    print(f"  {GREEN}Benign flows         : {len(benign)}{RESET}")
    print(f"{BOLD}{'═' * 56}{RESET}\n")

    for alert in attacks:
        print(format_alert(alert))
        print()
        classifier.log_alert(alert)

    print(f"\n{DIM}Alerts logged to {ALERT_LOG_FILE}{RESET}")


# ======================================================================
# Live capture mode
# ======================================================================

def run_live(
    interface: str,
    classifier: RealTimeClassifier,
    count: int = 0,
    output_path: str | None = None,
) -> None:
    """Start live capture and classify flows in near real-time.

    Args:
        interface:   Network interface name (e.g. ``eth0``).
        classifier:  An initialised :class:`RealTimeClassifier`.
        count:       Packet limit (``0`` = unlimited).
        output_path: Optional override for the alert log file.
    """
    import threading

    print_banner()
    print(f"{CYAN}[*] Starting live capture on {BOLD}{interface}{RESET}")
    print(f"{DIM}    Press Ctrl+C to stop{RESET}\n")

    capture = PacketCapture(interface=interface)
    alert_count = 0

    # Run sniffer in a background thread so we can poll flows
    sniff_thread = threading.Thread(
        target=capture.start_capture,
        kwargs={"count": count},
        daemon=True,
    )
    sniff_thread.start()

    try:
        while sniff_thread.is_alive():
            time.sleep(2)  # poll interval

            flows_df = capture.get_flow_features()
            if flows_df.empty:
                print_status_line(capture.packet_count, capture.flow_count, alert_count)
                continue

            results = classifier.classify_batch(flows_df)

            for alert in results:
                if alert["prediction"] != NORMAL_LABEL:
                    print("\n")  # clear status line
                    print(format_alert(alert))
                    classifier.log_alert(alert)
                    alert_count += 1

            print_status_line(capture.packet_count, capture.flow_count, alert_count)

    except KeyboardInterrupt:
        print(f"\n\n{CYAN}[*] Stopping capture…{RESET}")
        capture.stop_capture()
        sniff_thread.join(timeout=3)

    # Final summary
    print(f"\n{BOLD}{'═' * 56}{RESET}")
    print(f"{BOLD}  SESSION SUMMARY{RESET}")
    print(f"{BOLD}{'═' * 56}{RESET}")
    print(f"  Packets captured : {capture.packet_count}")
    print(f"  Alerts raised    : {alert_count}")
    print(f"  Alert DB         : logs/alerts.db")
    print(f"{BOLD}{'═' * 56}{RESET}\n")


# ======================================================================
# CLI argument parser
# ======================================================================

def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the detection CLI."""
    parser = argparse.ArgumentParser(
        prog="detect.py",
        description="ML-IDS — Machine Learning Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Live capture:   sudo python detect.py --model models/rf.joblib\n"
            "  PCAP analysis:  python detect.py --model models/rf.joblib --pcap data/sample.pcap\n"
        ),
    )
    parser.add_argument(
        "--interface",
        default=DEFAULT_INTERFACE,
        help="Network interface for live capture (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to saved model file (.joblib / .h5 / .keras)",
    )
    parser.add_argument(
        "--scaler",
        default=None,
        help="Path to saved scaler file (.joblib)",
    )
    parser.add_argument(
        "--label-encoder",
        default=None,
        help="Path to saved LabelEncoder file (.joblib)",
    )
    parser.add_argument(
        "--pcap",
        default=None,
        help="Path to a PCAP file for offline analysis (omit for live capture)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override path for the alert log (default: from config)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=CAPTURE_COUNT,
        help="Number of packets to capture; 0 = unlimited (default: %(default)s)",
    )
    return parser


# ======================================================================
# Main
# ======================================================================

def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate mode."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    parser = build_parser()
    args = parser.parse_args()

    # Override alert log path if requested
    if args.output:
        import src.config as cfg
        cfg.ALERT_LOG_FILE = Path(args.output)

    # Load classifier
    try:
        classifier = RealTimeClassifier(
            model_path=args.model,
            scaler_path=args.scaler,
            label_encoder_path=args.label_encoder,
        )
    except FileNotFoundError as exc:
        print(f"{RED}[✗] {exc}{RESET}")
        sys.exit(1)

    # Dispatch
    if args.pcap:
        analyse_pcap(args.pcap, classifier, output_path=args.output)
    else:
        run_live(
            interface=args.interface,
            classifier=classifier,
            count=args.count,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
