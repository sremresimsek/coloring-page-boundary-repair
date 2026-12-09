"""Experimental local bridge validator for coloring pages.
Requires candidates.py, NumPy, OpenCV, SciPy and scikit-image.
The model maps must be aligned with the original image. No test seeds are used.
"""
import cv2
import numpy as np
from .candidates import propose


def _dominant_label(neural, child):
    """Most frequent positive neural label and fraction of child it occupies."""
    ids, counts = np.unique(neural[child], return_counts=True)
    valid = ids > 0
    if not np.any(valid):
        return 0, 0.0
    ids, counts = ids[valid], counts[valid]
    i = int(np.argmax(counts))
    return int(ids[i]), float(counts[i] / child.sum())


def repair_hybrid(image, udf, flat_prediction, max_gap=40, min_area=100,
                  min_fraction=0.003, max_repairs=40, udf_threshold=1.5,
                  flat_threshold=200, cad_min=0.65, flat_min=0.75,
                  flat_purity=0.50, mode="hybrid"):
    """Return repaired image, flood-fill labels, accepted and candidate logs.

    Modes: 'geometry', 'cadmium', 'flatmagic', 'hybrid'. In hybrid, strong
    Cadmium support OR FlatMagic line + region evidence is required.
    All modes require a topological split. Thresholds are initial heuristics.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError('image must be grayscale uint8')
    if mode not in {'geometry', 'cadmium', 'flatmagic', 'hybrid'}:
        raise ValueError('Unknown mode')
    udf = np.asarray(udf, dtype=np.float32)
    flat_prediction = np.asarray(flat_prediction)
    if udf.shape != image.shape or flat_prediction.shape != image.shape:
        raise ValueError('Model maps must have the original image shape')
    if not np.isfinite(udf).all() or not np.isfinite(flat_prediction).all():
        raise ValueError('Model maps contain non-finite values')
    ink = (image <= 127).astype(np.uint8)
    original_ink = ink.copy()
    _, neural = cv2.connectedComponents((flat_prediction > flat_threshold).astype(np.uint8), connectivity=4)
    proposals = propose(image, max_gap=max_gap)
    ranked = []
    for geometric_score, a, b, gap in proposals:
        # Sample only the missing part of the proposed bridge; ignore ink endpoints.
        x0, y0 = a; x1, y1 = b
        bx, by = min(x0, x1), min(y0, y1)
        bw, bh = abs(x1-x0)+1, abs(y1-y0)+1
        patch = np.zeros((bh, bw), np.uint8)
        cv2.line(patch, (x0-bx,y0-by), (x1-bx,y1-by), 1, 1, cv2.LINE_8)
        sy, sx = np.nonzero(patch)
        sy, sx = sy+by, sx+bx
        missing = original_ink[sy,sx] == 0
        sy, sx = sy[missing], sx[missing]
        if len(sy) < 2:
            continue
        # The model must support the bridge interior, not just existing ink.
        # Strict samples at exact bridge pixels (no artificial mask dilation).
        cad = float(np.mean(udf[sy,sx] < udf_threshold))
        flat = float(np.mean(flat_prediction[sy,sx] <= flat_threshold))
        if mode == 'geometry': priority = 0.0
        elif mode == 'cadmium': priority = cad
        elif mode == 'flatmagic': priority = flat
        else: priority = max(cad, flat) + 0.25 * min(cad, flat)
        ranked.append((-priority, float(geometric_score), a, b, int(gap), cad, flat, sy, sx))
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1-ink, connectivity=4)
    accepted, logs = [], []
    for _, geo, a, b, gap, cad, flat, sy, sx in ranked:
        if len(accepted) >= max_repairs:
            break
        record = dict(a=a, b=b, gap=gap, geometry_score=geo,
                      cad_support=cad, flat_support=flat, flat_region_evidence=False,
                      flat_child_purity=None, accepted=False, reason='')
        logs.append(record)
        cad_ok = cad >= cad_min
        flat_possible = flat >= flat_min
        if ((mode == 'cadmium' and not cad_ok) or
            (mode == 'flatmagic' and not flat_possible) or
            (mode == 'hybrid' and not (cad_ok or flat_possible))):
            record['reason'] = 'weak_model_support'; continue
        still_white = ink[sy,sx] == 0
        yy, xx = sy[still_white], sx[still_white]
        if len(yy) == 0:
            record['reason'] = 'already_closed'; continue
        ids = np.unique(labels[yy,xx]); ids = ids[ids > 0]
        if len(ids) != 1:
            record['reason'] = 'multiple_components'; continue
        r = int(ids[0]); x,y,w,h,area = map(int,stats[r])
        minimum = max(min_area, int(np.ceil(min_fraction * area)))
        if area < 2*minimum:
            record['reason'] = 'small_parent'; continue
        region = (labels[y:y+h,x:x+w] == r).astype(np.uint8)
        region[yy-y,xx-x] = 0
        k, children, child_stats, _ = cv2.connectedComponentsWithStats(region, connectivity=4)
        large = np.flatnonzero(child_stats[1:,cv2.CC_STAT_AREA] >= minimum)+1
        record['large_children'] = len(large)
        if len(large) < 2 or (len(large) > 2 and (np.sort(child_stats[large, cv2.CC_STAT_AREA])[:-2].sum() > 0.01 * area)):
            record['reason'] = 'not_two_meaningful_children'; continue
        large = large[np.argsort(child_stats[large, cv2.CC_STAT_AREA])[-2:]]
        if flat_possible and mode in {'flatmagic','hybrid'}:
            neural_roi = neural[y:y+h,x:x+w]
            f1,p1 = _dominant_label(neural_roi, children == large[0])
            f2,p2 = _dominant_label(neural_roi, children == large[1])
            record['flat_child_purity'] = (p1,p2)
            record['flat_region_evidence'] = bool(f1>0 and f2>0 and f1!=f2 and min(p1,p2)>=flat_purity)
        flat_ok = flat_possible and record['flat_region_evidence']
        if ((mode == 'flatmagic' and not flat_ok) or
            (mode == 'hybrid' and not (cad_ok or flat_ok))):
            record['reason'] = 'weak_region_evidence'; continue
        ink[yy,xx] = 1
        n, labels, stats, _ = cv2.connectedComponentsWithStats(1-ink, connectivity=4)
        record['accepted'] = True
        record['reason'] = 'geometry' if mode=='geometry' else ('both' if cad_ok and flat_ok else ('cadmium' if cad_ok and mode!='flatmagic' else 'flatmagic'))
        record['added_pixels'] = len(yy)
        accepted.append(record.copy())
    added = (ink > 0) & (original_ink == 0)
    repaired = image.copy()
    repaired[added] = 0
    return repaired, labels, accepted, logs
