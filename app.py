from fastapi import FastAPI, File, Form, Response, UploadFile
from crop import crop_document

app = FastAPI(title="doc-crop")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/crop")
async def process_crop(
    file: UploadFile = File(...),
    area_min: float = Form(0.12),
    area_max: float = Form(0.95),
    pad_ratio: float = Form(0.02),
    jpeg_quality: int = Form(92),
):
    raw = await file.read()
    out_bytes, meta = crop_document(
        raw,
        area_min=area_min,
        area_max=area_max,
        pad_ratio=pad_ratio,
        jpeg_quality=jpeg_quality,
    )
    headers = {
        "X-Crop-Applied": str(meta.get("applied", False)).lower(),
        "X-Crop-Reason": str(meta.get("reason", "unknown")),
        "X-Crop-Orig-Size": str(meta.get("orig_size", "")),
        "X-Crop-Out-Size": str(meta.get("out_size", "")),
        "X-Crop-Area-Ratio": str(meta.get("area_ratio", "")),
    }
    return Response(content=out_bytes, media_type="image/jpeg", headers=headers)
