# tištěné číslice 0-9, x (10) a + (11) z písem v systému; ručně psané + (11)
import numpy as np,sys,glob,subprocess
sys.path.insert(0,'/tmp/hwsrc')
from prep import norm
from scipy import ndimage as nd
from PIL import Image,ImageDraw,ImageFont
rng=np.random.default_rng(11)
fonts=[f for f in subprocess.run(['fc-list',':','file'],capture_output=True,text=True).stdout.split('\n') if f.strip()]
fonts=sorted(set(f.strip().rstrip(':') for f in fonts if f.strip().lower().endswith(('.ttf',':','.otf:')) or f.strip().endswith('.ttf:') or f.strip().endswith('.otf:')))
fonts=[f for f in fonts if 'Emoji' not in f and 'IPA' not in f and 'unifont' not in f.lower()]
print(len(fonts),'fonts')
chars=[(str(d),d) for d in range(10)]+[('x',10),('+',11)]
def jitter(b):
    k=int(rng.integers(-2,3))
    if k>0:b=nd.binary_dilation(b,iterations=k)
    elif k<0:
        e=nd.binary_erosion(b,iterations=-k)
        if e.sum()>30:b=e
    a=np.radians(rng.uniform(-8,8));sh=rng.uniform(-.15,.15);c=np.array([42,42])
    M=np.array([[1,0],[sh,1]])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return nd.affine_transform(b.astype(np.float32),M,offset=c-M@c,order=1)>.5
X=[];Y=[];F=[]
for fi,f in enumerate(fonts):
    for size in (44,58):
        try:font=ImageFont.truetype(f,size)
        except Exception:continue
        for ch,lab in chars:
            for r in range(12):
                im=Image.new('L',(84,84));dr=ImageDraw.Draw(im)
                bb=dr.textbbox((0,0),ch,font=font);w,h=bb[2]-bb[0],bb[3]-bb[1]
                if w<2 or h<2:continue
                dr.text((42-w/2-bb[0],42-h/2-bb[1]),ch,font=font,fill=255)
                b=np.asarray(im)>100
                if b.sum()<10:continue
                X.append(norm(jitter(b)).ravel());Y.append(lab);F.append(fi)
# ručně psané +
def stroke(dr,p0,p1,bend,t):
    pts=[]
    for u in np.linspace(0,1,16):
        x=p0[0]+(p1[0]-p0[0])*u;y=p0[1]+(p1[1]-p0[1])*u
        nx,ny=-(p1[1]-p0[1]),(p1[0]-p0[0]);n=np.hypot(nx,ny);k=bend*4*u*(1-u);pts.append((x+nx/n*k,y+ny/n*k))
    dr.line(pts,fill=255,width=t,joint='curve')
for _ in range(9000):
    im=Image.new('L',(84,84));dr=ImageDraw.Draw(im)
    w=rng.uniform(28,56);h=w*rng.uniform(.8,1.25);cx,cy=42+rng.uniform(-3,3),42+rng.uniform(-3,3);t=int(rng.integers(2,10));j=lambda:rng.uniform(-5,5)
    ox,oy=rng.uniform(-.15,.15)*w,rng.uniform(-.15,.15)*h  # křížení mimo střed
    stroke(dr,(cx-w/2+j(),cy+oy+j()),(cx+w/2+j(),cy+oy+j()),rng.uniform(-4,4),t)
    stroke(dr,(cx+ox+j(),cy-h/2+j()),(cx+ox+j(),cy+h/2+j()),rng.uniform(-4,4),t)
    b=np.asarray(im)>0;a=np.radians(rng.uniform(-12,12));c=np.array([42,42])
    M=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    X.append(norm(nd.affine_transform(b.astype(np.float32),M,offset=c-M@c,order=1)>.5).ravel());Y.append(11);F.append(-1)
np.savez_compressed('/tmp/hw/printed.npz',X=np.array(X,np.float32),Y=np.array(Y),F=np.array(F))
print(len(X))
