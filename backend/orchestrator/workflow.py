# backend/orchestration/workflow.py
import logging
from typing import TypedDict, Dict, Optional, Any
from langgraph.graph import StateGraph, END

from agents.ocr_agent import OCRAgent
from agents.validation_agent import ValidationAgent
from agents.face_agent import FaceMatchAgent
from agents.fraud_agent import FraudDetectionAgent
from agents.scoring_agent import RiskScoringAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

# State Schema
class KYCState(TypedDict, total=False):
    document_path: str
    selfie_path: str
    ocr_result: Dict[str, Any]
    validation_result: Dict[str, Any]
    face_result: Dict[str, Any]
    fraud_result: Dict[str, Any]
    scoring_result: Dict[str, Any]
    current_step: str
    error: Optional[str]
    trace_id: str  # For audit logs & debugging

# Agent Instances
ocr_agent = OCRAgent()
validation_agent = ValidationAgent()
face_agent = FaceMatchAgent()
fraud_agent = FraudDetectionAgent()
scoring_agent = RiskScoringAgent()

# Workflow Nodes (Return state updates, DO NOT mutate)
async def run_ocr(state: KYCState) -> dict:
    try:
        logger.info("▶️ Starting OCR extraction...")
        result = ocr_agent.process_document(state["document_path"])
        return {"ocr_result": result, "current_step": "OCR_COMPLETED"}
    except Exception as e:
        logger.error(f"❌ OCR failed: {e}")
        return {"error": f"OCR_FAILED: {str(e)}"}

async def run_validation(state: KYCState) -> dict:
    try:
        logger.info("▶️ Starting validation...")
        ocr_data = state.get("ocr_result", {})
        extracted = ocr_data.get("extracted_data", {})
        if not extracted:
            return {"error": "VALIDATION_FAILED: No extracted data from OCR"}
        result = validation_agent.validate_document(extracted)
        return {"validation_result": result, "current_step": "VALIDATION_COMPLETED"}
    except Exception as e:
        logger.error(f"❌ Validation failed: {e}")
        return {"error": f"VALIDATION_FAILED: {str(e)}"}

async def run_face_verification(state: KYCState) -> dict:
    try:
        logger.info("▶️ Starting face verification & liveness...")
        id_face = face_agent.extract_face_from_document(state["document_path"])

        if not id_face:
            return {"error": "FACE_FAILED: No face detected in ID document"}

        result = face_agent.verify_with_liveness(
            id_face,
            state.get("selfie_path", "")
        )
        return {"face_result": result, "current_step": "FACE_COMPLETED"}
    except Exception as e:
        logger.error(f"❌ Face verification failed: {e}")
        return {"error": f"FACE_FAILED: {str(e)}"}

async def run_fraud_detection(state: KYCState) -> dict:
    try:
        logger.info("▶️ Starting fraud analysis...")
        result = fraud_agent.analyze_document(state["document_path"])
        return {"fraud_result": result, "current_step": "FRAUD_COMPLETED"}
    except Exception as e:
        logger.error(f"❌ Fraud detection failed: {e}")
        return {"error": f"FRAUD_FAILED: {str(e)}"}

async def run_risk_scoring(state: KYCState) -> dict:
    try:
        logger.info("▶️ Calculating final risk score...")
        result = scoring_agent.calculate_score(
            ocr_result=state.get("ocr_result", {}),
            validation_result=state.get("validation_result", {}),
            face_result=state.get("face_result", {}),
            fraud_result=state.get("fraud_result", {})
        )
        return {"scoring_result": result, "current_step": "SCORING_COMPLETED"}
    except Exception as e:
        logger.error(f"❌ Scoring failed: {e}")
        return {"error": f"SCORING_FAILED: {str(e)}"}

# Routing Logic
def check_error(state: KYCState) -> str:
    return "error" if state.get("error") else "continue"

# Graph Construction
workflow = StateGraph(KYCState)

workflow.add_node("ocr", run_ocr)
workflow.add_node("validation", run_validation)
workflow.add_node("face", run_face_verification)
workflow.add_node("fraud", run_fraud_detection)
workflow.add_node("scoring", run_risk_scoring)

workflow.set_entry_point("ocr")

# Sequential chain with explicit error routing
workflow.add_conditional_edges("ocr", check_error, {"continue": "validation", "error": END})
workflow.add_conditional_edges("validation", check_error, {"continue": "face", "error": END})
workflow.add_conditional_edges("face", check_error, {"continue": "fraud", "error": END})
workflow.add_conditional_edges("fraud", check_error, {"continue": "scoring", "error": END})
workflow.add_edge("scoring", END)

kyc_app = workflow.compile()

# Async Runner (Matches FastAPI)
async def run_kyc_workflow(document_path: str, selfie_path: str, trace_id: str = "") -> dict:
    initial_state = KYCState(
        document_path=document_path,
        selfie_path=selfie_path,
        current_step="STARTED",
        trace_id=trace_id or "trace-001"
    )
    try:
        result = await kyc_app.ainvoke(initial_state)
        return result
    except Exception as e:
        logger.critical(f"Workflow execution crashed: {e}")
        return {"error": "WORKFLOW_CRASH", "details": str(e)}

# Local Testing
if __name__ == "__main__":
    import asyncio
    result = asyncio.run(run_kyc_workflow("sample_aadhaar.jpg", "selfie.jpg"))
    
    print("\n===== FINAL WORKFLOW RESULT =====\n")
    if result.get("error"):
        print(f"⚠️  Error: {result['error']}")
    else:
        print(f"✅ Status: {result.get('current_step')}")
        print(f"📊 Final Score: {result.get('scoring_result', {}).get('final_score', 'N/A')}/100")
        print(f"🏁 Decision: {result.get('scoring_result', {}).get('decision', 'N/A')}")
        print(f"📝 Reasons: {result.get('scoring_result', {}).get('reasons', [])}")