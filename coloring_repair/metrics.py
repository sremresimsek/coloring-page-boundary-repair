"""Metric definitions used in the original benchmark."""
import numpy as np

def pair_count(counts):
    counts = np.asarray(counts, dtype=np.int64)
    return int(np.sum(counts * (counts - 1) // 2))

def evaluate(gt, pred, image, repaired, deleted, a, b):
    assert gt.shape == pred.shape == image.shape == repaired.shape
    def target(point):
        x,y = point
        g,p = int(gt[y,x]),int(pred[y,x])
        assert g > 0
        ref = gt == g
        actual = (pred == p) if p > 0 else np.zeros_like(ref)
        tp = np.count_nonzero(ref & actual)
        fp = np.count_nonzero(~ref & actual)
        fn = np.count_nonzero(ref & ~actual)
        return p, tp / max(1, tp+fp+fn), fp / max(1, tp+fp), fn / ref.sum()
    pa, ia, la, ma = target(a)
    pb, ib, lb, mb = target(b)
    assert gt[a[1],a[0]] != gt[b[1],b[0]]
    common = (gt > 0) & (pred > 0)
    g,p = gt[common].astype(np.int64),pred[common].astype(np.int64)
    _, gc = np.unique(g, return_counts=True)
    _, pc = np.unique(p, return_counts=True)
    _, both = np.unique(g*(int(pred.max())+1)+p, return_counts=True)
    gp, pp, tp = pair_count(gc),pair_count(pc),pair_count(both)
    split = (gp-tp)/max(1,gp)
    merge = (pp-tp)/max(1,pp)
    lost = int(np.count_nonzero((gt>0)&(pred==0)))
    extra_white = int(np.count_nonzero((gt==0)&(pred>0)))
    added = (image>127)&(repaired<=127)
    removed = (image<=127)&(repaired>127)
    return dict(iou_a=ia,iou_b=ib,mean_target_iou=(ia+ib)/2,
                leakage_a=la,leakage_b=lb,missing_a=ma,missing_b=mb,
                separated=bool(pa>0 and pb>0 and pa!=pb),
                target_pass=bool(pa>0 and pb>0 and pa!=pb and min(ia,ib)>=0.98),
                split_pair_rate=split,merge_pair_rate=merge,lost_reference_white=lost,
                extra_white=extra_white,added_pixels=int(added.sum()),
                added_outside_deleted=int((added & ~deleted).sum()),
                removed_ink=int(removed.sum()),
                exact_partition=bool(lost==0 and extra_white==0 and gp==tp==pp))


