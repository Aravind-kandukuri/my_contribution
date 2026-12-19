from pathlib import Path
import json
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from backend.scorer import evaluate_state, write_fallback

BASE_DIR = Path(__file__).resolve().parent.parent
FRAMES_DIR = BASE_DIR / "data" / "frames"
FALLBACK_PATH = BASE_DIR / "data" / "fallback.json"
INDEX_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Stark Protocol Radar")

STATE = {
    "surge_universe": "C-137",
    "surge_level": 0.2,
    "damping": 0.0,
}


class ControlInput(BaseModel):
    surge_universe: str | None = None
    surge_level: float | None = None
    damping: float | None = None


@app.get("/")
def home():
    return FileResponse(INDEX_PATH)


@app.get("/state")
def get_state():
    try:
        payload = evaluate_state(
            FRAMES_DIR,
            surge_universe=STATE["surge_universe"],
            surge_level=STATE["surge_level"],
            damping=STATE["damping"],
        )
        write_fallback(FALLBACK_PATH, payload)
        return payload
    except Exception:
        if FALLBACK_PATH.exists():
            return JSONResponse(
                content=json.loads(FALLBACK_PATH.read_text(encoding="utf-8"))
            )
        raise


@app.post("/control")
def update_control(ctrl: ControlInput):
    if ctrl.surge_universe is not None:
        STATE["surge_universe"] = ctrl.surge_universe
    if ctrl.surge_level is not None:
        STATE["surge_level"] = max(0.0, min(1.5, ctrl.surge_level))
    if ctrl.damping is not None:
        STATE["damping"] = max(0.0, min(0.85, ctrl.damping))
    return get_state()
