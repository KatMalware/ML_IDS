import os
import subprocess
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class AlertManager:
    """
    Handles messaging and alerting admins when threats occur.
    Supports desktop notifications (notify-send) and acts as a hub for future modules (email, slack).
    """
    def __init__(self, enable_desktop: bool = True):
        self.enable_desktop = enable_desktop

    def notify(self, alert: Dict[str, Any]) -> None:
        """
        Send notifications based on the generated alert.
        """
        attack_type = alert.get("attack_type", "Unknown Attack")
        severity = alert.get("severity", "MEDIUM")
        confidence = alert.get("confidence", 1.0)
        
        # We can configure this to only notify for HIGH/CRITICAL if needed
        # For now, notify for all attacks
        
        title = f"🚨 IDS ALERT: {severity} Threat"
        body = f"Attack Type: {attack_type}\nConfidence: {confidence*100:.1f}%\nSource: {alert.get('src_ip', 'Unknown')} -> Dest: {alert.get('dst_ip', 'Unknown')}"
        
        if self.enable_desktop:
            self._desktop_notify(title, body, severity)

    def _desktop_notify(self, title: str, body: str, severity: str) -> None:
        """
        Uses notify-send on Linux to pop up a desktop alert.
        """
        try:
            # Urgency levels in notify-send: low, normal, critical
            urgency = "critical" if severity in ["HIGH", "CRITICAL"] else "normal"
            subprocess.run(
                ["notify-send", "-u", urgency, "-i", "dialog-warning", title, body],
                check=False,
                stderr=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL
            )
        except FileNotFoundError:
            logger.debug("notify-send not found. Desktop notifications are disabled.")
        except Exception as e:
            logger.error(f"Failed to send desktop notification: {e}")
