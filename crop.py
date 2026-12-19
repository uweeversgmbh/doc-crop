import cv2
import numpy as np


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # oben links
    rect[2] = pts[np.argmax(s)]      # unten rechts
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # oben rechts
    rect[3] = pts[np.argmax(diff)]    # unten links
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray, pad_ratio: float = 0.02) -> np.ndarray:
    rect = _order_points(pts)
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(int(max(width_a, width_b)), 1)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(int(max(height_a, height_b)), 1)

    pad_x = int(max_w * pad_ratio)
    pad_y = int(max_h * pad_ratio)

    dst = np.array([
        [pad_x, pad_y],
        [max_w + pad_x - 1, pad_y],
        [max_w + pad_x - 1, max_h + pad_y - 1],
        [pad_x, max_h + pad_y - 1],
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_w + 2 * pad_x, max_h + 2 * pad_y))


def crop_document(
    img_bytes: bytes,
    area_min: float = 0.12,
    area_max: float = 0.95,
    pad_ratio: float = 0.02,
    jpeg_quality: int = 92,
) -> tuple[bytes, dict]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes, {"applied": False, "reason": "decode_failed", "box": None}

    h, w = img.shape[:2]
    img_area = float(h * w)

    # Auf Arbeitsbreite skalieren für stabile Konturen
    scale = min(1.0, 1400.0 / max(h, w))
    work = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    wh, ww = work.shape[:2]
    work_area = float(wh * ww)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    best_quad = None
    best_ratio = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        ratio = area / work_area
        if ratio < area_min or ratio > area_max:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best_quad = approx.reshape(4, 2).astype("float32") / scale
            best_ratio = ratio
            break

    if best_quad is None:
        return img_bytes, {
            "applied": False,
            "reason": "no_quad_in_area_range",
            "box": None,
            "orig_size": f"{w}x{h}",
        }

    warped = _four_point_transform(img, best_quad, pad_ratio=pad_ratio)
    out_h, out_w = warped.shape[:2]
    ok, enc = cv2.imencode(".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return img_bytes, {"applied": False, "reason": "encode_failed", "box": None}

    box_str = ",".join(f"{int(x)}:{int(y)}" for x, y in best_quad)
    return enc.tobytes(), {
        "applied": True,
        "reason": "ok",
        "area_ratio": round(best_ratio, 3),
        "orig_size": f"{w}x{h}",
        "out_size": f"{out_w}x{out_h}",
        "box": box_str,
    }
