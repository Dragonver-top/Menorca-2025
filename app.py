import os, time, base64, yaml, cv2, numpy as np, requests
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from bs4 import BeautifulSoup
from datetime import datetime
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except Exception:
    ZoneInfo = None

app = FastAPI(title="Menorca Beach Occupancy API", version="0.3.0")

CFG_PATH = os.environ.get("MBO_CONFIG", "config.yaml")
if not os.path.exists(CFG_PATH):
    raise RuntimeError(f"Config file not found at {CFG_PATH}")
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

USE_YOLO = False
YOLO_MODEL = None
if CFG.get("model", {}).get("prefer", "yolo") == "yolo":
    try:
        from ultralytics import YOLO
        YOLO_MODEL = YOLO(CFG.get("model", {}).get("yolo_model", "yolov8n.pt"))
        USE_YOLO = True
    except Exception:
        USE_YOLO = False

HOG = cv2.HOGDescriptor()
HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

IMG_MIME = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

def _fetch(url: str, timeout: int = 12):
    r = requests.get(url, timeout=timeout, headers={"User-Agent":"Mozilla/5.0"})
    return r

def _extract_image_from_html(html: str, base_url: str) -> Optional[str]:
    soup = BeautifulSoup(html, "html.parser")
    # 1) og:image
    og = soup.find("meta", property="og:image")
    if og and og.get("content"):
        from requests.compat import urljoin
        return urljoin(base_url, og["content"])
    # 2) first <img> with plausible src
    from requests.compat import urljoin
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src")
        if not src:
            continue
        src = urljoin(base_url, src)
        if any(ext in src.lower() for ext in [".jpg", ".jpeg", ".png", ".webp"]):
            return src
    return None

def download_image(url: str, timeout: int = 12):
    r = _fetch(url, timeout=timeout)
    ctype = r.headers.get("Content-Type","").split(";")[0].strip().lower()
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"HTTP {r.status_code} for {url}")
    # If direct image
    if ctype in IMG_MIME:
        data = np.frombuffer(r.content, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=500, detail="Could not decode image")
        return img
    # If HTML, try to extract a snapshot image
    img_url = _extract_image_from_html(r.text, url)
    if not img_url:
        raise HTTPException(status_code=500, detail="No image found in page")
    r2 = _fetch(img_url, timeout=timeout)
    if r2.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Snapshot HTTP {r2.status_code}")
    ctype2 = r2.headers.get("Content-Type","").split(";")[0].strip().lower()
    if ctype2 not in IMG_MIME:
        raise HTTPException(status_code=500, detail=f"Found non-image URL: {img_url}")
    data = np.frombuffer(r2.content, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=500, detail="Could not decode extracted image")
    return img

def apply_roi(img, polygon_norm):
    if not polygon_norm:
        return img
    h, w = img.shape[:2]
    pts = np.array([[int(x*w), int(y*h)] for x, y in polygon_norm], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(img, img, mask=mask)

def detect_people(img):
    boxes = []
    if USE_YOLO and YOLO_MODEL is not None:
        results = YOLO_MODEL.predict(source=img, imgsz=640, conf=0.35, verbose=False)
        for r in results:
            if hasattr(r, "boxes"):
                for b in r.boxes:
                    cls_id = int(b.cls[0].item())
                    # COCO class 0 = person
                    if cls_id == 0:
                        xyxy = b.xyxy[0].cpu().numpy().astype(int).tolist()
                        boxes.append(xyxy)
        return boxes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rects, _ = HOG.detectMultiScale(gray, winStride=(8,8), padding=(8,8), scale=1.05)
    for (x, y, w, h) in rects:
        boxes.append([x, y, x+w, y+h])
    return boxes

def occupancy_from_count(n_people: int, cfg: Dict[str, Any]) -> float:
    max_people = max(1, int(cfg.get("occupancy", {}).get("max_people", 150)))
    occ = min(100.0, (n_people / max_people) * 100.0)
    return round(occ, 1)

def local_time_str(ts: float) -> str:
    try:
        if ZoneInfo:
            dt = datetime.fromtimestamp(ts, tz=ZoneInfo("Europe/Madrid"))
        else:
            dt = datetime.fromtimestamp(ts)  # fallback naive
        return dt.strftime("%H:%M")
    except Exception:
        return ""

def make_recommendation(occ: float, ts: float) -> str:
    try:
        hour = int(local_time_str(ts).split(":")[0])
    except Exception:
        hour = 12
    if occ >= 90:
        return "Playa muy llena, no recomendable en este momento."
    if occ > 70:
        if hour < 11:
            return "Alta ocupación, si vas hazlo ya antes de que se llene más."
        return "Alta ocupación, mejor buscar otra playa o esperar a la tarde."
    if occ > 40:
        if 11 <= hour <= 17:
            return "Ocupación moderada en hora punta, podría llenarse; decide rápido."
        return "Ocupación moderada, puedes ir sin problemas."
    return "Ocupación baja, momento perfecto para ir ahora."

class OccupancyResponse(BaseModel):
    source_id: str
    name: str
    timestamp: float
    people_count: int
    occupancy_pct: float
    method: str
    snapshot_used: str
    local_time: Optional[str] = None
    recommendation: Optional[str] = None
    debug_image_b64: Optional[str] = None

@app.get("/health")
def health():
    return {"ok": True, "yolo": USE_YOLO}

@app.get("/sources")
def list_sources():
    return CFG.get("sources", [])

@app.get("/occupancy", response_model=OccupancyResponse)
def occupancy(source_id: str, return_debug_image: bool = False):
    sources = CFG.get("sources", [])
    src = next((s for s in sources if s.get("id") == source_id), None)
    if not src:
        raise HTTPException(status_code=404, detail=f"Unknown source_id '{source_id}'")
    url = src.get("snapshot_url")
    if not url:
        raise HTTPException(status_code=400, detail="snapshot_url missing")

    img = download_image(url)
    roi_img = apply_roi(img, CFG.get("roi", {}).get("polygon", []))
    boxes = detect_people(roi_img)

    debug_b64 = None
    if return_debug_image:
        out = roi_img.copy()
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 2)
        ok, buf = cv2.imencode(".png", out)
        if ok:
            debug_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    ts = time.time()
    occ = occupancy_from_count(len(boxes), CFG)
    lt = local_time_str(ts)
    rec = make_recommendation(occ, ts)

    return {
        "source_id": source_id,
        "name": src.get("name", source_id),
        "timestamp": ts,
        "people_count": len(boxes),
        "occupancy_pct": occ,
        "method": "yolo" if USE_YOLO else "hog",
        "snapshot_used": url,
        "local_time": lt,
        "recommendation": rec,
        "debug_image_b64": debug_b64
    }
