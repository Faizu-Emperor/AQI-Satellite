"""Optional FastAPI endpoints — implemented with the web app (PLAN.md §7)."""

from fastapi import FastAPI

app = FastAPI(title="AQI Satellite API")


@app.get("/health")
def health():
    return {"status": "ok"}