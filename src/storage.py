import sqlite3
import json
import logging
from typing import Dict, Any, List
from pathlib import Path
from .config import LOGS_DIR

logger = logging.getLogger(__name__)

class StorageUnit:
    """
    Logging & Storage Unit for the IDS.
    Stores alerts in an SQLite database for structured querying and forensics.
    """
    def __init__(self, db_name: str = "alerts.db"):
        self.db_path = LOGS_DIR / db_name
        self.conn = None
        self._init_db()

    def _init_db(self) -> None:
        try:
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            cursor = self.conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    prediction TEXT,
                    attack_type TEXT,
                    severity TEXT,
                    confidence REAL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    src_port INTEGER,
                    dst_port INTEGER,
                    protocol INTEGER,
                    metadata TEXT
                )
            ''')
            self.conn.commit()
            logger.info(f"StorageUnit initialised  db={self.db_path.name}")
        except Exception as e:
            logger.error(f"Failed to initialise database: {e}")

    def log_alert(self, alert: Dict[str, Any]) -> None:
        """
        Inserts an alert record into the SQLite database.
        """
        if self.conn is None:
            return
            
        try:
            # Extract main fields, dump the rest as JSON metadata
            timestamp = alert.get("timestamp")
            prediction = alert.get("prediction")
            attack_type = alert.get("attack_type")
            severity = alert.get("severity")
            confidence = alert.get("confidence")
            src_ip = alert.get("src_ip")
            dst_ip = alert.get("dst_ip")
            src_port = alert.get("src_port")
            dst_port = alert.get("dst_port")
            protocol = alert.get("protocol")
            
            # Remove keys we already extracted to form metadata
            meta_keys = [k for k in alert.keys() if k not in [
                "timestamp", "prediction", "attack_type", "severity", 
                "confidence", "src_ip", "dst_ip", "src_port", "dst_port", "protocol"
            ]]
            metadata = {k: alert[k] for k in meta_keys}
            
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO alerts 
                (timestamp, prediction, attack_type, severity, confidence, 
                 src_ip, dst_ip, src_port, dst_port, protocol, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                timestamp, prediction, attack_type, severity, confidence,
                src_ip, dst_ip, src_port, dst_port, protocol, json.dumps(metadata)
            ))
            self.conn.commit()
            logger.debug("Alert saved to database")
        except Exception as e:
            logger.error(f"Failed to log alert to database: {e}")

    def get_recent_alerts(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Retrieve recent alerts from the database.
        """
        if self.conn is None:
            return []
            
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM alerts ORDER BY id DESC LIMIT ?', (limit,))
            columns = [desc[0] for desc in cursor.description]
            results = []
            for row in cursor.fetchall():
                alert = dict(zip(columns, row))
                # Unpack metadata
                if alert.get("metadata"):
                    meta = json.loads(alert["metadata"])
                    del alert["metadata"]
                    alert.update(meta)
                results.append(alert)
            return results
        except Exception as e:
            logger.error(f"Failed to fetch recent alerts: {e}")
            return []
            
    def close(self):
        if self.conn:
            self.conn.close()
