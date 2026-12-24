"""Small FastAPI service: POST a JSONL file, get a schema validation report back."""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile

from .schema import validate_lines

MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Fine-tuning JSONL validator", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/validate")
async def validate(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="file larger than 20 MB")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file must be UTF-8 text")
    report = validate_lines(text.splitlines())
    if report.total_lines == 0:
        raise HTTPException(status_code=400, detail="file contains no JSONL lines")
    return {"filename": file.filename, **report.to_dict()}
