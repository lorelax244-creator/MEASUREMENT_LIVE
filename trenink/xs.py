# synthetic handwritten "x" (class 10) and dash/other strokes are not needed
import numpy as np,sys
sys.path.insert(0,'/tmp/hwsrc')
from prep import norm
from scipy import ndimage as nd
from PIL import Image,ImageDraw
rng=np.random.default_rng(7)
def stroke(dr,p0,p1,bend,t):
    pts=[]
    for u in np.linspace(0,1,20):
        x=p0[0]+(p1[0]-p0[0])*u;y=p0[1]+(p1[1]-p0[1])*u
        nx,ny=-(p1[1]-p0[1]),(p1[0]-p0[0]);n=np.hypot(nx,ny)
        k=bend*4*u*(1-u);pts.append((x+nx/n*k,y+ny/n*k))
    dr.line(pts,fill=255,width=t,joint='curve')
out=[]
for _ in range(9000):
    im=Image.new('L',(84,84));dr=ImageDraw.Draw(im)
    w=rng.uniform(30,60);h=rng.uniform(30,55);cx,cy=42+rng.uniform(-4,4),42+rng.uniform(-4,4)
    t=int(rng.integers(3,10))
    j=lambda:rng.uniform(-6,6)
    stroke(dr,(cx-w/2+j(),cy-h/2+j()),(cx+w/2+j(),cy+h/2+j()),rng.uniform(-8,8),t)
    stroke(dr,(cx+w/2+j(),cy-h/2+j()),(cx-w/2+j(),cy+h/2+j()),rng.uniform(-8,8),t)
    b=np.asarray(im)>0
    ang=rng.uniform(-15,15);c=np.array([42,42]);a=np.radians(ang)
    M=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    b=nd.affine_transform(b.astype(np.float32),M,offset=c-M@c,order=1)>.5
    out.append(norm(b).ravel())
np.save('/tmp/hw/xs.npy',np.array(out,np.float32))
Image.fromarray((np.array(out[:8]).reshape(-1,28)*255).astype(np.uint8)).save('/tmp/hw/xs.png')
