import numpy as np,sys
sys.path.insert(0,'/tmp/hwsrc')
from prep import norm
from scipy import ndimage as nd
from PIL import Image
d=np.load('/tmp/hw/mnist.npz')
X,Y,Xt,Yt=d['x_train'],d['y_train'],d['x_test'],d['y_test']
rng=np.random.default_rng(1)
def aug(img,a=True):
    big=np.asarray(Image.fromarray(img).resize((84,84),Image.BILINEAR))>100
    if a:
        k=rng.integers(-3,3)
        if k>0: big=nd.binary_dilation(big,iterations=int(k))
        elif k<0:
            e=nd.binary_erosion(big,iterations=int(-k))
            if e.sum()>30: big=e
        ang=rng.uniform(-14,14); sh=rng.uniform(-.25,.25); sy=rng.uniform(.8,1.2)
        c=np.array([42,42]); M=np.array([[sy,0],[sh,1]])@np.array([[np.cos(np.radians(ang)),-np.sin(np.radians(ang))],[np.sin(np.radians(ang)),np.cos(np.radians(ang))]])
        big=nd.affine_transform(big.astype(np.float32),M,offset=c-M@c,order=1,output_shape=(84,84))>.5
        if rng.random()<.35:
            ys,xs=np.nonzero(big)
            if len(ys)>50:
                yy,xx=np.mgrid[:84,:84]
                for _ in range(int(rng.integers(1,3))):
                    k=rng.integers(len(ys));r=rng.uniform(2,4)
                    big=big&(((yy-ys[k])**2+(xx-xs[k])**2)>r*r)
    return norm(big).ravel()
import multiprocessing as mp
def build(args):
    i0,i1,a,seed=args
    global rng; rng=np.random.default_rng(seed)
    src=X if a!=2 else Xt
    return np.array([aug(src[i],a==1) for i in range(i0,i1)],np.float32)
if __name__=='__main__':
    with mp.Pool(4) as p:
        parts=p.map(build,[(i,i+5000,1,s*100+i) for s in range(3) for i in range(0,60000,5000)])
        tparts=p.map(build,[(i,i+2500,2,0) for i in range(0,10000,2500)])
    XA=np.concatenate(parts); YA=np.concatenate([Y]*3); XT=np.concatenate(tparts)
    np.savez_compressed('/tmp/hw/aug.npz',XA=XA,YA=YA,XT=XT,YT=Yt)
    print(XA.shape)
