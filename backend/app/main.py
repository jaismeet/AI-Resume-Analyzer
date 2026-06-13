from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .analyzer import analyze_resume, keyword_frequency
from .parsers import extract_resume_text

load_dotenv()


class HealthResponse(BaseModel):
    status: str
    google_ai_enabled: bool


app = FastAPI(
    title="AI Resume Analyzer API",
    description="ATS-style resume analysis with semantic similarity and keyword recommendations.",
    version="1.0.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1):\d+$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        google_ai_enabled=bool(os.getenv("GOOGLE_API_KEY"))
        and os.getenv("USE_GOOGLE_AI", "false").lower() in {"1", "true", "yes"},
    )


@app.post("/api/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
) -> dict:
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description is required.")

    resume_text = await extract_resume_text(resume)

    try:
        result = analyze_resume(resume_text=resume_text, job_description=job_description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        **result,
        "resume_preview": resume_text[:1200],
        "job_keyword_frequency": keyword_frequency(job_description),
    }
