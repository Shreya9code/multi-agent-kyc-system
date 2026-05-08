# backend/main.py
import os
import uuid
import shutil
import logging
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from orchestrator.workflow import run_kyc_workflow

# Config (Simple env-based)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s"
)
logger = logging.getLogger(__name__)

# FastAPI App
app = FastAPI(
    title="Multi-Agent KYC Verification System",
    version="1.0.0",
    description="AI-powered KYC verification using OCR, face matching, fraud detection, and risk scoring."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response Models (Type Safety)
class KYCResponse(BaseModel):
    trace_id: str
    status: str
    decision: Optional[str]
    final_score: Optional[float]
    reasons: Optional[list[str]]
    workflow_step: Optional[str]

class ErrorResponse(BaseModel):
    detail: str

# Health Check
@app.get("/", tags=["health"])
async def health_check():
    return {"status": "running", "service": "Multi-Agent KYC System"}

# KYC Verification Endpoint
@app.post("/verify", response_model=KYCResponse, responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def verify_kyc(
    document: UploadFile = File(...),
    selfie: UploadFile = File(...)
):
    trace_id = str(uuid.uuid4())
    logger.info(f"[{trace_id}] KYC verification started")

    # File Validation 
    for file, name in [(document, "document"), (selfie, "selfie")]:
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(status_code=400, detail=f"Invalid {name} file type")
        # Simple size check (read first chunk)
        chunk = await file.read(1024)
        if not chunk:
            raise HTTPException(status_code=400, detail=f"Empty {name} file")
        file.file.seek(0)  # Reset for later read

    # Save Files 
    doc_path = UPLOAD_DIR / f"{trace_id}_doc.jpg"
    self_path = UPLOAD_DIR / f"{trace_id}_selfie.jpg"
    
    try:
        with open(doc_path, "wb") as f:
            shutil.copyfileobj(document.file, f)
        with open(self_path, "wb") as f:
            shutil.copyfileobj(selfie.file, f)

        # Run Workflow 
        result = await run_kyc_workflow(str(doc_path), str(self_path), trace_id)

        if result.get("error"):
            logger.error(f"[{trace_id}] Workflow failed: {result['error']}")
            raise HTTPException(status_code=500, detail=result["error"])

        scoring = result.get("scoring_result", {})
        logger.info(f"[{trace_id}] Decision: {scoring.get('decision')} (score: {scoring.get('final_score')})")

        return KYCResponse(
            trace_id=trace_id,
            status="success",
            decision=scoring.get("decision"),
            final_score=scoring.get("final_score"),
            reasons=scoring.get("reasons"),
            workflow_step=result.get("current_step")
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[{trace_id}] Unexpected error")
        raise HTTPException(status_code=500, detail="Internal server error")
    
    finally:
        # Cleanup (best-effort)
        for path in [doc_path, self_path]:
            try:
                if path.exists():
                    path.unlink()
            except Exception as err:
                logger.warning(f"Cleanup failed for {path}: {err}")