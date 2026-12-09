import cv2
import numpy as np
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree
from scipy.ndimage import convolve

def propose(image, max_gap=40, min_cos=.70):
    """Propose straight bridges from skeleton endpoints in the forward cone."""
    ink=image<=127
    sk=skeletonize(ink)
    nbr=convolve(sk.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')-sk
    pts=np.argwhere(sk)
    if not len(pts):
        return []
    tree=cKDTree(pts)
    ends=np.argwhere(sk & (nbr==1))
    proposals={}
    h,w=ink.shape
    for p in ends:
        y,x=p
        if min(y,x,h-1-y,w-1-x)<3:continue
        path=[tuple(p)]
        for _ in range(9):
            a,b=path[-1]
            neigh=[(a+dy,b+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and 0<=a+dy<h and 0<=b+dx<w and sk[a+dy,b+dx] and (a+dy,b+dx) not in path]
            if len(neigh)!=1: break
            path.append(neigh[0])
        if len(path)<4:continue
        vec=p-np.array(path[-1]); norm=np.linalg.norm(vec)
        if norm<2:continue
        vec=vec/norm
        inds=tree.query_ball_point(p,max_gap)
        q=pts[inds]; delta=q-p; d=np.linalg.norm(delta,axis=1)
        with np.errstate(invalid='ignore',divide='ignore'): align=delta@vec/d
        good=(d>=3)&(align>=min_cos)
        if not good.any():continue
        q=q[good]; d=d[good]; align=align[good]
        order=np.argsort(d/(align**2))
        # choose candidates distinct by direction/destination; no full ink interior
        for i in order[:20]:
            yy,xx=q[i]
            L=max(abs(yy-y),abs(xx-x))+1
            rr=np.rint(np.linspace(y,yy,L)).astype(int); cc=np.rint(np.linspace(x,xx,L)).astype(int)
            white=~ink[rr,cc]
            if not white.any():continue
            where=np.flatnonzero(white)
            if where[-1]-where[0]+1!=len(where):continue
            # width enough for 4-connected fill, conservative 1-2 px
            a=(int(x),int(y)); b=(int(xx),int(yy)); key=tuple(sorted([a,b]))
            gap=int(white.sum()); score=gap/(float(align[i])**2)
            if gap<2: continue
            if key not in proposals or score<proposals[key][0]:proposals[key]=(score,a,b,gap)
    return sorted(proposals.values())

