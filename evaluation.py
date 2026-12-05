from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import ModelEvaluationRunRequest, ModelEvaluationResponse
from backend.app.models.model_evaluator import model_evaluator

router = APIRouter(prefix="/evaluation", tags=["Model Evaluation & Experiments"])

@router.post("/run", response_model=ModelEvaluationResponse)
def run_model_evaluation(request: ModelEvaluationRunRequest, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == request.dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    post_dicts = [{
        "original_text": p.original_text,
        "sentiment_label": p.sentiment_label,
        "language": p.language
    } for p in posts]

    res = model_evaluator.run_benchmark(
        posts=post_dicts,
        models_to_test=request.models_to_evaluate,
        test_size=request.test_size,
        random_seed=request.random_seed
    )

    return res
