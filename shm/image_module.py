# -*- coding: utf-8 -*-
"""
Image module: images -> quality checks (blur, exposure, contrast, noise, resolution)
-> SELECTABLE damage estimator -> damage score + uncertainty + reliability
-> data/image_assessments.csv

Damage estimators (DETECTORS) - all return a "crack-like pixel fraction",
mapped to [0,1] by 1-exp(-frac/0.03); replace with a CNN later:
  blackhat_otsu - black-hat morphology + Otsu + elongation filter (default)
  canny         - Canny edges + elongation filter
  adaptive      - adaptive local threshold + elongation filter
Optional: data/image_manifest.csv  (file,component) to assign images to components.
"""
import argparse
import datetime
from pathlib import Path
import cv2, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BLUR_OK = 100.0          # Laplacian variance >= this -> sharp (on 512-px-wide normalised image)
MIN_SIDE = 256
RANK_BANDS = [(0.2, "Good"), (0.4, "Fair"), (0.6, "Moderate"), (0.8, "Poor"), (1.01, "Severe")]
DETECTORS = ["blackhat_otsu", "canny", "adaptive"]

def band(score):
    return next(n for t, n in RANK_BANDS if score < t)

def quality(gray):
    h, w = gray.shape
    g = cv2.resize(gray, (512, int(512 * h / w))) if w != 512 else gray
    blur_var = float(cv2.Laplacian(g, cv2.CV_64F).var())
    sharp = float(np.clip(np.log1p(blur_var) / np.log1p(BLUR_OK), 0, 1))
    mean = float(g.mean()) / 255
    expo = float(1 - min(1, abs(mean - 0.5) / 0.4))                 # too dark / too bright
    contrast = float(np.clip(g.std() / 60, 0, 1))
    sat = float(((g < 3) | (g > 252)).mean())
    sat_score = float(1 - min(1, sat * 4))
    noise = float(np.median(np.abs(g.astype(float) - cv2.medianBlur(g, 3))) / 255)  # crude
    noise_score = float(1 - min(1, noise * 20))
    res = float(min(1, min(h, w) / MIN_SIDE))
    return dict(blur_laplacian_var=round(blur_var, 2), sharpness=round(sharp, 3),
                is_blurry=blur_var < BLUR_OK * 0.3, brightness=round(mean, 3),
                exposure=round(expo, 3), contrast=round(contrast, 3),
                noise_score=round(noise_score, 3), resolution_score=round(res, 3),
                saturation_score=round(sat_score, 3))

def _elongated_cracks(mask):
    """Keep elongated connected components; return crack-pixel fraction."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= 30 and max(w, h) / (min(w, h) + 1) >= 3: keep[lab == i] = 255
    return float((keep > 0).mean())

def damage_score(gray, detector="blackhat_otsu"):
    """Fraction of 'crack-like' pixels per selected estimator -> [0,1] score."""
    g = cv2.resize(gray, (512, int(512 * gray.shape[0] / gray.shape[1])))
    g = cv2.GaussianBlur(g, (3, 3), 0)
    if detector == "blackhat_otsu":
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        _, m = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    elif detector == "canny":
        m = cv2.Canny(g, 50, 150)
        m = cv2.dilate(m, np.ones((2, 2), np.uint8))
    elif detector == "adaptive":
        m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 15, 5)
        m = cv2.medianBlur(m, 3)
    else:
        raise ValueError(f"unknown detector: {detector}")
    frac = _elongated_cracks(m)
    return float(1 - np.exp(-frac / 0.03)), frac                    # saturating map to 0..1

def analyse(path, component, detector="blackhat_otsu", timestamp=None):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    if timestamp is None:      # default: file modification time (or manifest override)
        timestamp = datetime.datetime.fromtimestamp(Path(path).stat().st_mtime)
    q = quality(img)
    score, frac = damage_score(img, detector)
    # reliability: blend of quality factors (sharpness weighs most)
    f = lambda k: max(q[k], 0.05)      # floor so one bad factor does not zero everything
    rel = float(np.clip(f("sharpness") ** 0.4 * f("exposure") ** 0.2 * f("contrast") ** 0.15 *
                        f("noise_score") ** 0.1 * f("resolution_score") ** 0.1 * f("saturation_score") ** 0.05, 0, 1))
    if q["is_blurry"]: rel *= 0.6
    # uncertainty: lack of reliability + score sitting near a band boundary
    edges = np.array([0.2, 0.4, 0.6, 0.8])
    near = 1 - min(1, np.abs(edges - score).min() / 0.1)
    unc = float(np.clip(0.7 * (1 - rel) + 0.3 * near, 0, 1))
    return dict(record_id=f"Image_{Path(path).stem}", source="Image_Inspection", file=Path(path).name,
                component=component, detector=detector, damage_score=round(score, 4),
                timestamp=pd.Timestamp(timestamp).isoformat(timespec="seconds"),
                crack_pixel_fraction=round(frac, 5),
                pred_state=band(score), uncertainty=round(unc, 4), reliability=round(rel, 4), **q)

def run(folder=DATA / "images", out_csv=DATA / "image_assessments.csv",
        default_component="Braced_Frame", detector="blackhat_otsu"):
    folder = Path(folder)
    man, tsman = {}, {}
    mf = DATA / "image_manifest.csv"
    if mf.exists():
        md = pd.read_csv(mf)
        man = dict(zip(md.iloc[:, 0], md.iloc[:, 1]))
        if md.shape[1] >= 3:      # optional third column: timestamp override
            tsman = dict(zip(md.iloc[:, 0], pd.to_datetime(md.iloc[:, 2]).dt.isoformat(timespec="seconds")))
    rows = [analyse(p, man.get(p.name, default_component), detector, tsman.get(p.name))
            for p in sorted(folder.iterdir()) if p.suffix.lower() in EXTS]
    out = pd.DataFrame([r for r in rows if r])
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} image records -> {out_csv}  (detector={detector})")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(DATA / "images"))
    ap.add_argument("--component", default="Braced_Frame")
    ap.add_argument("--detector", default="blackhat_otsu", choices=DETECTORS)
    a = ap.parse_args()
    print(run(a.folder, default_component=a.component, detector=a.detector).T)
