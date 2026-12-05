import os
from typing import List
from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "Multilingual Campaign & Social Trend Intelligence Engine"
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "super-research-grade-secret-key-2025")
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./campaign_intel.db")
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "*"
    ]
    DATA_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    DEMO_MODE: bool = True
    RANDOM_SEED: int = 42

settings = Settings()
os.makedirs(settings.DATA_DIR, exist_ok=True)
