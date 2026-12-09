"""Cadmium-guided local repair, isolated from the evaluated V2 implementation."""
import cv2
import numpy as np
from .candidates import propose


def repair(image, udf, max_gap=40, min_area=100, min_fraction=0.003,
           max_repairs=40, udf_threshold=1.5, cad_min=0.65):
    """Return repaired grayscale image, 4-connected labels, and bridge logs.

    Only add ink supported by the UDF and a topological split; semantics are
    not guaranteed. Defaults match V2's benchmarked Cadmium mode.
    """
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected nonempty grayscale uint8 image")
    udf = np.asarray(udf, dtype=np.float32)
    if udf.shape != image.shape or not np.isfinite(udf).all():
        raise ValueError("UDF must be finite and aligned with the image")
    ink = (image <= 127).astype(np.uint8)
    original_ink = ink.copy()
    ranked = []
    for geo, a, b, gap in propose(image, max_gap=max_gap):
        x0,y0 = a; x1,y1 = b
        bx,by = min(x0,x1),min(y0,y1)
        patch = np.zeros((abs(y1-y0)+1,abs(x1-x0)+1),np.uint8)
        cv2.line(patch,(x0-bx,y0-by),(x1-bx,y1-by),1,1,cv2.LINE_8)
        sy,sx = np.nonzero(patch)
        sy,sx = sy+by,sx+bx
        missing = original_ink[sy,sx] == 0
        sy,sx = sy[missing],sx[missing]
        if len(sy) < 2:
            continue
        support = float(np.mean(udf[sy,sx] < udf_threshold))
        ranked.append((-support,float(geo),a,b,int(gap),sy,sx))
    ranked.sort(key=lambda item:(item[0],item[1],item[2],item[3]))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(1-ink,connectivity=4)
    accepted, logs = [], []
    for neg,geo,a,b,gap,sy,sx in ranked:
        if len(accepted) >= max_repairs:
            break
        support = -neg
        record = dict(a=a,b=b,gap=gap,geometry_score=geo,cad_support=support,accepted=False,reason='')
        logs.append(record)
        if support < cad_min:
            record['reason']='weak_model_support'; continue
        white = ink[sy,sx] == 0
        yy,xx=sy[white],sx[white]
        if len(yy)==0:
            record['reason']='already_closed'; continue
        ids=np.unique(labels[yy,xx]); ids=ids[ids>0]
        if len(ids)!=1:
            record['reason']='multiple_components'; continue
        r=int(ids[0]); x,y,w,h,area=map(int,stats[r])
        minimum=max(min_area,int(np.ceil(min_fraction*area)))
        if area<2*minimum:
            record['reason']='small_parent'; continue
        region=(labels[y:y+h,x:x+w]==r).astype(np.uint8)
        region[yy-y,xx-x]=0
        _,children,child_stats,_=cv2.connectedComponentsWithStats(region,connectivity=4)
        large=np.flatnonzero(child_stats[1:,cv2.CC_STAT_AREA]>=minimum)+1
        record['large_children']=int(len(large))
        if len(large)<2 or (len(large)>2 and np.sort(child_stats[large,cv2.CC_STAT_AREA])[:-2].sum()>0.01*area):
            record['reason']='not_two_meaningful_children'; continue
        ink[yy,xx]=1
        _,labels,stats,_=cv2.connectedComponentsWithStats(1-ink,connectivity=4)
        record.update(accepted=True,reason='cadmium',added_pixels=int(len(yy)))
        accepted.append(record.copy())
    repaired=image.copy()
    repaired[(ink>0)&(original_ink==0)]=0
    return repaired,labels,accepted,logs
