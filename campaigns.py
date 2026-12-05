from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import CampaignComparisonRequest, CampaignComparisonResponse
from backend.app.services.campaign_service import campaign_service

router = APIRouter(prefix="/campaigns", tags=["Campaign Intelligence"])

@router.get("/list/{dataset_id}", response_model=List[str])
def list_campaigns_in_dataset(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    campaigns = sorted(list(set(p.campaign_name for p in posts if p.campaign_name)))
    return campaigns

@router.post("/compare", response_model=CampaignComparisonResponse)
def compare_campaigns(request: CampaignComparisonRequest, db: Session = Depends(get_db)):
    result = campaign_service.compare_campaigns(
        db=db,
        dataset_id=request.dataset_id,
        campaign_a=request.campaign_a,
        campaign_b=request.campaign_b
    )
    return result
