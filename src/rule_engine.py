import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

class RuleEngine:
    """
    Signature Database / Rule Engine for matching known attack patterns.
    Evaluates raw flow features against predefined rules.
    """
    
    def __init__(self, rules_file: str = "rules/signatures.json"):
        self.rules_file = Path(rules_file)
        self.rules: List[Dict[str, Any]] = []
        self._load_rules()
        
    def _load_rules(self) -> None:
        if not self.rules_file.exists():
            logger.warning(f"Signature file not found: {self.rules_file}")
            return
            
        try:
            with open(self.rules_file, 'r', encoding='utf-8') as f:
                self.rules = json.load(f)
            logger.info(f"RuleEngine initialised  loaded={len(self.rules)} signatures")
        except Exception as e:
            logger.error(f"Failed to load signatures from {self.rules_file}: {e}")
            
    def _evaluate_condition(self, feature_val: float, operator: str, target_val: float) -> bool:
        if operator == "==": return feature_val == target_val
        if operator == "!=": return feature_val != target_val
        if operator == ">=": return feature_val >= target_val
        if operator == "<=": return feature_val <= target_val
        if operator == ">":  return feature_val > target_val
        if operator == "<":  return feature_val < target_val
        return False

    def match(self, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """
        Evaluate a single flow against all signature rules.
        Returns the matched rule dictionary if a match is found, else None.
        """
        if self.rules is None or len(self.rules) == 0:
            return None
            
        try:
            # Extract raw values for this flow
            # We assume df has only 1 row (iloc[0]) since it's called per-flow
            row = df.iloc[0]
        except IndexError:
            return None
            
        for rule in self.rules:
            matched_all = True
            for feature, condition in rule.get("conditions", {}).items():
                if feature not in row:
                    matched_all = False
                    break
                    
                val = float(row[feature])
                if not self._evaluate_condition(val, condition.get("operator", "=="), condition.get("value", 0)):
                    matched_all = False
                    break
                    
            if matched_all:
                return {
                    "rule_name": rule.get("name", "Unknown Rule"),
                    "attack_type": rule.get("attack_type", "Attack"),
                    "severity": rule.get("severity", "HIGH"),
                    "confidence": float(rule.get("confidence", 1.0))
                }
                
        return None
