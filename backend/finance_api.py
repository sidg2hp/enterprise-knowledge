"""HTTP endpoints for request-scoped transaction batches."""

import csv

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool

if __package__:
    from .finance import DEMO_CSV, analyze_transactions
else:
    from finance import DEMO_CSV, analyze_transactions

router = APIRouter(prefix="/finance", tags=["finance"])
MAX_BYTES = 256 * 1024


@router.get("/sample", response_class=PlainTextResponse)
def sample_transactions() -> PlainTextResponse:
    return PlainTextResponse(DEMO_CSV, media_type="text/csv")


@router.post("/analyze")
async def analyze_file(file: UploadFile) -> dict:
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="CSV files may be up to 256 KiB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Upload a UTF-8 CSV file.") from exc
    try:
        return await run_in_threadpool(analyze_transactions, text)
    except csv.Error as exc:
        raise HTTPException(status_code=422, detail="The file contains invalid CSV syntax.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
