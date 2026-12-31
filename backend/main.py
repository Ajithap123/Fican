"""FastAPI server for FitScan — Camera-Based Clothing Measurement Estimator."""

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.estimator import decode_upload, estimate_measurements, generate_sample_pair

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"

app = FastAPI(title="FitScan Clothing Measurement Estimator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_PATH)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/sample")
def run_sample(height_cm: float = 175.0, fit_preference: str = "regular"):
    """Run measurement estimation on built-in synthetic front + side silhouettes."""
    try:
        front, side = generate_sample_pair()
        result = estimate_measurements(front, side, height_cm=height_cm, fit_preference=fit_preference)
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/measure")
async def measure_endpoint(
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    height_cm: float = Form(175.0),
    fit_preference: str = Form("regular"),
):
    """Estimate body & clothing measurements from uploaded front and side photos."""
    try:
        f_bgr = decode_upload(await front.read())
        s_bgr = decode_upload(await side.read())
        result = estimate_measurements(
            f_bgr,
            s_bgr,
            height_cm=float(height_cm),
            fit_preference=fit_preference,
        )
        return JSONResponse(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Measurement failed: {exc}")
