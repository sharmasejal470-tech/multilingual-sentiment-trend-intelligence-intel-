from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any
from backend.app.database.db import get_db
from backend.app.services.report_service import report_service

router = APIRouter(prefix="/reports", tags=["Research Reports"])

@router.get("/summary/{dataset_id}")
def get_research_summary(dataset_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return report_service.generate_research_summary(db, dataset_id)
