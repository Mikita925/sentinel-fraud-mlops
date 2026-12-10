"""Sentinel · fraud-scoring API for bank account opening (FastAPI).

Run (from the backend/ folder):
    MODEL_DIR=./model uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000
Web: http://localhost:8000/      Swagger: http://localhost:8000/docs
"""
import os
import sys
import time
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import Engine, read_csv  # noqa: E402


def _first_dir(*paths):
    return next((p for p in paths if p and os.path.isdir(p)), paths[-1])


MODEL_DIR = _first_dir(os.environ.get("MODEL_DIR"), os.path.join(HERE, "model"),
                       os.path.join(HERE, "..", "model"), "./model")
FRONTEND_DIR = _first_dir(os.environ.get("FRONTEND_DIR"), os.path.join(HERE, "frontend"),
                          os.path.join(HERE, "..", "..", "frontend"))

engine = Engine(MODEL_DIR, os.environ.get("LOG_DIR", "./logs"))

app = FastAPI(
    title="Sentinel · Account-opening fraud API",
    version="1.0",
    description=(
        "Scores bank account opening applications and returns a **fraud score**, a **decision** "
        "(APPROVE / REVIEW / BLOCK) and the main **reasons**. Model registered with MLflow / Azure ML, "
        "trained on the *Bank Account Fraud Dataset Suite* (NeurIPS 2022). "
        f"Model in production: **{engine.version}**.\n\n"
        "Developed by Isabel Makishi and Beatriz Landeo for the *Analytics as a Service (AaaS)* course, "
        "Data Science Diploma, Pacífico Business School."),
)
# CORS: lets other websites (e.g. the frontend on GitHub Pages) call this API.
# Restrict with ALLOWED_ORIGINS="https://user.github.io,https://other.site"; default: any origin.
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        engine.counter["errors"] += 1
        raise
    resp.headers["X-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return resp


class Application(BaseModel):
    """One account opening application (the same 29 features as the dataset)."""
    income: float = Field(..., ge=0, le=1, examples=[0.6])
    name_email_similarity: float = Field(..., ge=0, le=1, examples=[0.12])
    prev_address_months_count: Optional[float] = Field(None, description="null or -1 = missing")
    current_address_months_count: Optional[float] = Field(None, examples=[30])
    customer_age: float = Field(..., ge=10, le=90, examples=[30])
    days_since_request: float = Field(..., ge=0, examples=[0.01])
    intended_balcon_amount: Optional[float] = Field(None, description="null or negative = missing")
    payment_type: str = Field(..., examples=["AB"])
    zip_count_4w: float = Field(..., ge=0, examples=[1200])
    velocity_6h: float = Field(..., examples=[5000])
    velocity_24h: float = Field(..., examples=[4800])
    velocity_4w: float = Field(..., examples=[4900])
    bank_branch_count_8w: float = Field(..., ge=0, examples=[5])
    date_of_birth_distinct_emails_4w: float = Field(..., ge=0, examples=[6])
    employment_status: str = Field(..., examples=["CA"])
    credit_risk_score: float = Field(..., examples=[180])
    email_is_free: int = Field(..., ge=0, le=1, examples=[1])
    housing_status: str = Field(..., examples=["BA"])
    phone_home_valid: int = Field(..., ge=0, le=1, examples=[0])
    phone_mobile_valid: int = Field(..., ge=0, le=1, examples=[1])
    bank_months_count: Optional[float] = Field(None, examples=[None])
    has_other_cards: int = Field(..., ge=0, le=1, examples=[0])
    proposed_credit_limit: float = Field(..., ge=0, examples=[1500])
    foreign_request: int = Field(..., ge=0, le=1, examples=[0])
    source: Literal["INTERNET", "TELEAPP"] = Field(..., examples=["INTERNET"])
    session_length_in_minutes: Optional[float] = Field(None, examples=[4.5])
    device_os: str = Field(..., examples=["windows"])
    keep_alive_session: int = Field(..., ge=0, le=1, examples=[0])
    device_distinct_emails_8w: Optional[float] = Field(None, examples=[1])


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/app/")


@app.get("/health", tags=["Operations"], summary="Service health: uptime, latency, decision counts")
def health():
    return engine.health()


@app.get("/v1/model", tags=["Model governance"], summary="Model card (lineage, metrics, fairness)")
def model_card():
    return engine.card


@app.get("/v1/schema", tags=["Model governance"], summary="Features, ranges and valid categories")
def schema():
    return engine.schema


@app.get("/v1/example/{kind}", tags=["Applications"], summary="Real example application (legitimate or suspicious)")
def example(kind: Literal["legitimate", "suspicious"]):
    return engine.example(kind)


@app.post("/v1/applications/score", tags=["Applications"], summary="Score one application in real time")
def score(a: Application):
    try:
        return engine.score(a.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/v1/applications/batch", tags=["Applications"],
          summary="Score a CSV of applications and return the alert queue")
async def batch(file: UploadFile = File(...), format: Literal["json", "csv"] = "json", top: int = 50):
    try:
        res, summary = engine.score_batch(read_csv(await file.read()))
    except ValueError as e:
        raise HTTPException(422, str(e))
    if format == "csv":
        return Response(res.to_csv(index=False), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=alert_queue.csv"})
    cols = ["score", "decision"] + [c for c in ("fraud_bool", "month", "customer_age", "income",
                                                "device_os", "source", "credit_risk_score") if c in res.columns]
    return {"summary": summary, "alerts": res[cols].head(top).fillna("").to_dict("records")}


@app.post("/v1/monitoring/drift", tags=["Monitoring"],
          summary="Compare a CSV of new applications against the training data (PSI)")
async def drift(file: UploadFile = File(...)):
    df = read_csv(await file.read())
    out = engine.drift(df)
    if "fraud_bool" in df.columns:
        try:
            _, out["performance"] = engine.score_batch(df)
        except ValueError:
            pass
    return out


if os.path.isdir(FRONTEND_DIR):
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
