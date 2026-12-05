import io
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Response
from sqlalchemy.orm import Session
from typing import List, Optional
from backend.app.database.db import get_db
from backend.app.database.models import Dataset, Post
from backend.app.schemas.schemas import DatasetOut, DatasetValidationReport, PostOut, PaginatedResponse
from backend.app.services.dataset_service import dataset_service

router = APIRouter(prefix="/datasets", tags=["Datasets"])

@router.get("", response_model=List[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.id.desc()).all()
    if not datasets:
        # Auto-seed demo dataset if empty
        demo = dataset_service.load_or_create_demo_dataset(db)
        return [demo]
    return datasets

@router.post("/seed-demo", response_model=DatasetOut)
def seed_demo_dataset(db: Session = Depends(get_db)):
    demo = dataset_service.load_or_create_demo_dataset(db)
    return demo

@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: Optional[str] = None,
    db: Session = Depends(get_db)
):
    contents = await file.read()
    filename = file.filename
    name = dataset_name or filename.rsplit(".", 1)[0]

    try:
        df = dataset_service.parse_uploaded_file(contents, filename)
        processed_posts, report = dataset_service.validate_and_process_dataframe(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process file: {str(e)}")

    file_format = filename.split(".")[-1].lower()
    dataset = Dataset(
        name=name,
        description=f"Uploaded dataset from {filename} with {len(processed_posts)} valid records.",
        file_format=file_format,
        num_rows=len(processed_posts),
        is_demo=False
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    post_objs = []
    for p in processed_posts:
        post_objs.append(Post(
            dataset_id=dataset.id,
            post_id=p["post_id"],
            original_text=p["original_text"],
            cleaned_text=p["cleaned_text"],
            platform=p["platform"],
            timestamp=pd.to_datetime(p["timestamp"]).to_pydatetime(),
            language=p["language"],
            script=p["script"],
            campaign_type=p["campaign_type"],
            campaign_name=p["campaign_name"],
            hashtags=p["hashtags"],
            likes=p["likes"],
            retweets=p["retweets"],
            replies=p["replies"],
            shares=p["shares"],
            sentiment_label=p["sentiment_label"],
            emotion_label=p["emotion_label"],
            stance_label=p["stance_label"],
            is_duplicate=p["is_duplicate"]
        ))

    db.add_all(post_objs)
    db.commit()

    return {
        "dataset_id": dataset.id,
        "name": dataset.name,
        "num_rows": dataset.num_rows,
        "validation_report": report
    }

@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds

@router.get("/{dataset_id}/validation-report", response_model=DatasetValidationReport)
def get_dataset_validation(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="No posts found for this dataset")

    total = len(posts)
    dups = sum(1 for p in posts if p.is_duplicate)
    lang_dist = {}
    camp_dist = {}
    plat_dist = {}

    for p in posts:
        lang_dist[p.language] = lang_dist.get(p.language, 0) + 1
        camp_dist[p.campaign_name] = camp_dist.get(p.campaign_name, 0) + 1
        plat_dist[p.platform] = plat_dist.get(p.platform, 0) + 1

    return {
        "total_rows": total,
        "valid_rows": total,
        "duplicate_rows": dups,
        "missing_fields_count": {},
        "language_distribution": lang_dist,
        "campaign_distribution": camp_dist,
        "platform_distribution": plat_dist
    }

@router.get("/{dataset_id}/posts", response_model=PaginatedResponse)
def get_dataset_posts(
    dataset_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    platform: Optional[str] = None,
    language: Optional[str] = None,
    campaign_name: Optional[str] = None,
    sentiment: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(Post).filter(Post.dataset_id == dataset_id)

    if platform:
        query = query.filter(Post.platform == platform)
    if language:
        query = query.filter(Post.language == language)
    if campaign_name:
        query = query.filter(Post.campaign_name == campaign_name)
    if sentiment:
        query = query.filter(Post.sentiment_label == sentiment)
    if search:
        query = query.filter(Post.original_text.ilike(f"%{search}%"))

    total = query.count()
    items = query.order_by(Post.id.asc()).offset((page - 1) * page_size).limit(page_size).all()

    # Convert to schema dict
    serialized_items = []
    for item in items:
        serialized_items.append({
            "id": item.id,
            "dataset_id": item.dataset_id,
            "post_id": item.post_id,
            "original_text": item.original_text,
            "cleaned_text": item.cleaned_text,
            "platform": item.platform,
            "timestamp": item.timestamp.isoformat() if item.timestamp else None,
            "language": item.language,
            "script": item.script,
            "campaign_type": item.campaign_type,
            "campaign_name": item.campaign_name,
            "hashtags": item.hashtags,
            "likes": item.likes,
            "retweets": item.retweets,
            "replies": item.replies,
            "shares": item.shares,
            "sentiment_label": item.sentiment_label,
            "emotion_label": item.emotion_label,
            "stance_label": item.stance_label,
            "is_duplicate": item.is_duplicate
        })

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": serialized_items
    }

@router.get("/{dataset_id}/export")
def export_dataset(dataset_id: int, format: str = Query("csv", pattern="^(csv|json)$"), db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset empty or not found")

    data = [{
        "post_id": p.post_id,
        "original_text": p.original_text,
        "platform": p.platform,
        "timestamp": p.timestamp.isoformat() if p.timestamp else "",
        "language": p.language,
        "campaign_name": p.campaign_name,
        "sentiment_label": p.sentiment_label,
        "emotion_label": p.emotion_label,
        "stance_label": p.stance_label,
        "likes": p.likes,
        "retweets": p.retweets
    } for p in posts]

    df = pd.DataFrame(data)

    if format == "csv":
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        return Response(
            content=csv_buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=dataset_{dataset_id}_export.csv"}
        )
    else:
        return Response(
            content=df.to_json(orient="records", indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=dataset_{dataset_id}_export.json"}
        )
