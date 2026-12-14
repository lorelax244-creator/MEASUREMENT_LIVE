# synthetic European "1" (with up-stroke flag) added to training set
import numpy as np,sys
sys.path.insert(0,'/tmp/hwsrc')
from prep import norm
from scipy import ndimage as nd
from PIL import Image,ImageDraw
d=np.load('/tmp/hw/mnist.npz');X,Y=d['x_train'],d['y_train']
rng=np.random.default_rng(5)
ones=np.nonzero(Y==1)[0]
out=[]
for i in rng.choice(ones,25000):
    big=np.asarray(Image.fromarray(X[i]).resize((84,84),Image.BILINEAR))>100
    ys,xs=np.nonzero(big)
    top=ys.min(); xt=xs[ys<top+4].mean(); h=ys.max()-top
    im=Image.fromarray(big.astype(np.uint8)*255);dr=ImageDraw.Draw(im)
    L=h*rng.uniform(.2,.6);a=np.radians(rng.uniform(10,70))
    t=int(rng.integers(2,9))
    dr.line((xt,top+1,xt-L*np.cos(a),top+L*np.sin(a)),fill=255,width=t)
    if rng.random()<.25: # base serif
        yb=ys.max();xb=xs[ys>yb-4].mean();wb=h*rng.uniform(.2,.35)
        dr.line((xb-wb,yb,xb+wb,yb),fill=255,width=t)
    b=np.asarray(im)>0
    k=rng.integers(-4,3)
    if k>0:b=nd.binary_dilation(b,iterations=int(k))
    elif k<0:
        e=nd.binary_erosion(b,iterations=int(-k))
        if e.sum()>30:b=e
    ang=rng.uniform(-12,12);sh=rng.uniform(-.25,.25);c=np.array([42,42])
    M=np.array([[1,0],[sh,1]])@np.array([[np.cos(np.radians(ang)),-np.sin(np.radians(ang))],[np.sin(np.radians(ang)),np.cos(np.radians(ang))]])
    b=nd.affine_transform(b.astype(np.float32),M,offset=c-M@c,order=1)>.5
    out.append(norm(b).ravel())
np.save('/tmp/hw/ones.npy',np.array(out,np.float32))
Image.fromarray((np.array(out[:8]).reshape(-1,28)*255).astype(np.uint8)).save('/tmp/hw/ones.png')
