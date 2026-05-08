# backend/agents/scoring_agent.py
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RiskScoringAgent:
    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        thresholds: Optional[Dict[str, float]] = None
    ):
        # Default weights (sum to 100 for interpretability)
        self.weights = weights or {
            "ocr": 15,        # Data extraction quality
            "validation": 25, # Format/logic checks
            "face_match": 30, # Identity verification
            "liveness": 15,   # Anti-spoofing
            "fraud": 15       # Document tamper detection
        }
        # Decision thresholds
        self.thresholds = thresholds or {
            "approve": 80,
            "review": 50
        }

    def _safe_get(self, data: Dict, *keys, default=None):
        """Safely navigate nested dicts without KeyError"""
        for key in keys:
            if isinstance(data, dict):
                data = data.get(key, default)
            else:
                return default
        return data

    def calculate_score(
        self,
        ocr_result: Dict,
        validation_result: Dict,
        face_result: Dict,
        fraud_result: Dict
    ) -> Dict:
        """Calculate weighted KYC risk score with transparent breakdown"""
        total_score = 0.0
        breakdown = {}
        reasons: List[str] = []

        # OCR Score (0-15)
        ocr_data = ocr_result.get("extracted_data", {})
        ocr_conf = ocr_result.get("confidence", 0)
        # Weight by both presence AND confidence
        ocr_score = self.weights["ocr"] * (1 if ocr_data else 0) * (ocr_conf or 0.5)
        breakdown["ocr"] = round(ocr_score, 2)
        total_score += ocr_score
        if not ocr_data:
            reasons.append("OCR_EXTRACTION_FAILED")

        # Validation Score (0-25) 
        val_status = validation_result.get("overall_status")
        val_flags = validation_result.get("flags", [])
        if val_status == "PASSED":
            val_score = self.weights["validation"]
        elif val_status == "PARTIAL":
            # Partial credit if some fields valid
            valid_count = sum([
                bool(validation_result.get("aadhaar_valid")),
                bool(validation_result.get("pan_valid")),
                bool(validation_result.get("dob_valid"))
            ])
            val_score = self.weights["validation"] * (valid_count / 3)
        else:
            val_score = 0
            reasons.extend(val_flags or ["VALIDATION_FAILED"])
        breakdown["validation"] = round(val_score, 2)
        total_score += val_score

        # Face Match Score (0-30)
        # Use confidence score if available, not just binary match
        face_match = face_result.get("match", False)
        face_conf = face_result.get("confidence_score", 100) / 100  # Normalize to 0-1
        if face_match:
            face_score = self.weights["face_match"] * face_conf
        else:
            face_score = 0
            reasons.append("FACE_MISMATCH")
        breakdown["face_match"] = round(face_score, 2)
        total_score += face_score

        # Liveness Score (0-15)
        # Graceful fallback if liveness not implemented
        liveness = face_result.get("liveness")
        liveness_score = face_result.get("score", 1.0)  # Default to 1.0 if missing
        if liveness == "LIVE":
            live_score = self.weights["liveness"] * liveness_score
        elif liveness == "NOT_IMPLEMENTED":
            # Don't penalize if feature not built yet (dev mode)
            live_score = self.weights["liveness"] * 0.8
        else:
            live_score = 0
            reasons.append("LIVENESS_CHECK_FAILED")
        breakdown["liveness"] = round(live_score, 2)
        total_score += live_score

        # Fraud Score (0-15)
        # Note: fraud_result.risk_score is 0-100 where HIGHER = less risky
        fraud_analysis = fraud_result.get("risk_analysis", {})
        fraud_risk = fraud_analysis.get("risk_score", 50)  # Default to medium risk
        fraud_flags = fraud_analysis.get("fraud_flags", [])
        # Normalize: 100 → full points, 0 → zero points
        fraud_score = self.weights["fraud"] * (fraud_risk / 100)
        breakdown["fraud"] = round(fraud_score, 2)
        total_score += fraud_score
        if fraud_flags:
            reasons.extend(fraud_flags)

        # Final Decision
        total_score = round(min(100, max(0, total_score)), 2)
        if total_score >= self.thresholds["approve"]:
            decision = "APPROVED"
        elif total_score >= self.thresholds["review"]:
            decision = "MANUAL_REVIEW"
        else:
            decision = "REJECTED"

        # Dedupe reasons while preserving order
        seen = set()
        unique_reasons = []
        for r in reasons:
            if r not in seen:
                seen.add(r)
                unique_reasons.append(r)

        return {
            "final_score": total_score,
            "decision": decision,
            "breakdown": breakdown,  # Audit trail: how score was computed
            "reasons": unique_reasons,
            "metadata": {
                "weights_used": self.weights,
                "thresholds_used": self.thresholds
            }
        }

    def explain_decision(self, result: Dict) -> str:
        """Human-readable explanation for audit logs or user feedback"""
        parts = [f"Score: {result['final_score']}/100 → {result['decision']}"]
        if result["breakdown"]:
            parts.append("Breakdown: " + ", ".join(
                f"{k}={v}" for k, v in result["breakdown"].items()
            ))
        if result["reasons"]:
            parts.append("Flags: " + ", ".join(result["reasons"]))
        return " | ".join(parts)


# Example Usage 
if __name__ == "__main__":
    agent = RiskScoringAgent()
    
    # Test Case 1: Strong KYC
    result1 = agent.calculate_score(
        ocr_result={"extracted_data": {"aadhaar": "1234"}, "confidence": 0.92},
        validation_result={"overall_status": "PASSED", "flags": []},
        face_result={"match": True, "confidence_score": 94.5, "liveness": "LIVE", "score": 0.88},
        fraud_result={"risk_analysis": {"risk_score": 88, "fraud_flags": []}}
    )
    print("\n=== Test 1: Strong KYC ===")
    print(agent.explain_decision(result1))
    
    # Test Case 2: Borderline (needs review)
    result2 = agent.calculate_score(
        ocr_result={"extracted_data": {}, "confidence": 0.3},  # Poor OCR
        validation_result={"overall_status": "PARTIAL", "aadhaar_valid": True},
        face_result={"match": True, "confidence_score": 72.0, "liveness": "NOT_IMPLEMENTED"},
        fraud_result={"risk_analysis": {"risk_score": 60, "fraud_flags": ["POOR_LIGHTING"]}}
    )
    print("\n=== Test 2: Borderline ===")
    print(agent.explain_decision(result2))
    
    # Test Case 3: Rejected
    result3 = agent.calculate_score(
        ocr_result={"extracted_data": {}},
        validation_result={"overall_status": "FAILED", "flags": ["INVALID_PAN"]},
        face_result={"match": False, "liveness": "SPOOF"},
        fraud_result={"risk_analysis": {"risk_score": 20, "fraud_flags": ["SCREENSHOT_DETECTED"]}}
    )
    print("\n=== Test 3: Rejected ===")
    print(agent.explain_decision(result3))