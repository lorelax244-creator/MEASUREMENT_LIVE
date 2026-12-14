import numpy as np
from scipy import ndimage as nd
def norm(mask):
    """binary mask (H,W bool) -> 28x28 float like JS: fit longest side to 20, centre by mass"""
    ys,xs=np.nonzero(mask)
    if len(ys)==0: return np.zeros((28,28),np.float32)
    m=mask[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.float32)
    h,w=m.shape; sc=20.0/max(h,w)
    nh,nw=max(1,round(h*sc)),max(1,round(w*sc))
    # area-average resize
    from PIL import Image
    r=np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((nw,nh),Image.BOX),np.float32)/255
    out=np.zeros((28,28),np.float32)
    cy,cx=nd.center_of_mass(r) if r.sum()>0 else (nh/2,nw/2)
    oy=int(round(14-cy)); ox=int(round(14-cx))
    oy=min(max(oy,0),28-nh); ox=min(max(ox,0),28-nw)
    out[oy:oy+nh,ox:ox+nw]=r
    return out
