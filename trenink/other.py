# třída 12 = „něco jiného“: písmena (tištěná i ručně psané E) a číslice otočené o 90/180/270°
import numpy as np,sys,subprocess
sys.path.insert(0,'/tmp/hwsrc')
from prep import norm
from scipy import ndimage as nd
from PIL import Image,ImageDraw,ImageFont
rng=np.random.default_rng(21)
fonts=[f for f in subprocess.run(['fc-list',':','file'],capture_output=True,text=True).stdout.split('\n') if f.strip()]
fonts=sorted(set(f.strip().rstrip(':') for f in fonts if f.strip().endswith(('.ttf:','.otf:'))))
fonts=[f for f in fonts if 'Emoji' not in f and 'IPA' not in f and 'unifont' not in f.lower()]
letters='ACDEFHJKLMNPRTUVWYacdefhjkmnprsuvwyEEEE'
def rot(b,k):return np.rot90(b,k)
def jit(b):
    a=np.radians(rng.uniform(-10,10));c=np.array([42,42]);M=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return nd.affine_transform(b.astype(np.float32),M,offset=c-M@c,order=1)>.5
X=[];F=[]
for fi,f in enumerate(fonts):
    try:font=ImageFont.truetype(f,52)
    except Exception:continue
    for ch in rng.choice(list(letters),14):
        im=Image.new('L',(84,84));dr=ImageDraw.Draw(im);bb=dr.textbbox((0,0),ch,font=font);w,h=bb[2]-bb[0],bb[3]-bb[1]
        if w<2 or h<2:continue
        dr.text((42-w/2-bb[0],42-h/2-bb[1]),ch,font=font,fill=255);b=np.asarray(im)>100
        if b.sum()<10:continue
        X.append(norm(jit(rot(b,int(rng.integers(0,4))))).ravel());F.append(fi)
    for dgt,ks in [('2',(1,2,3)),('3',(1,2,3)),('4',(1,2,3)),('5',(1,2,3)),('7',(1,2,3)),('6',(1,3)),('9',(1,3))]:
        im=Image.new('L',(84,84));dr=ImageDraw.Draw(im);bb=dr.textbbox((0,0),dgt,font=font);w,h=bb[2]-bb[0],bb[3]-bb[1]
        if w<2 or h<2:continue
        dr.text((42-w/2-bb[0],42-h/2-bb[1]),dgt,font=font,fill=255);b=np.asarray(im)>100
        if b.sum()<10:continue
        X.append(norm(jit(rot(b,int(rng.choice(ks))))).ravel());F.append(fi)
# MNIST otočené
d=np.load('/tmp/hw/mnist.npz');MX,MY=d['x_train'],d['y_train']
rules={2:(1,2,3),3:(1,2,3),4:(1,2,3),5:(1,2,3),7:(1,2,3),6:(1,3),9:(1,3)}
for i in rng.choice(len(MX),30000):
    y=int(MY[i])
    if y not in rules:continue
    b=np.asarray(Image.fromarray(MX[i]).resize((84,84),Image.BILINEAR))>100
    X.append(norm(jit(rot(b,int(rng.choice(rules[y]))))).ravel());F.append(-1)
# ručně psané E (svislý tah + 3 vodorovné), ve všech natočeních
def stroke(dr,p0,p1,bend,t):
    pts=[]
    for u in np.linspace(0,1,16):
        x=p0[0]+(p1[0]-p0[0])*u;y=p0[1]+(p1[1]-p0[1])*u;nx,ny=-(p1[1]-p0[1]),(p1[0]-p0[0]);n=np.hypot(nx,ny)+1e-9;k=bend*4*u*(1-u);pts.append((x+nx/n*k,y+ny/n*k))
    dr.line(pts,fill=255,width=t,joint='curve')
for _ in range(8000):
    im=Image.new('L',(84,84));dr=ImageDraw.Draw(im);w=rng.uniform(25,45);h=rng.uniform(40,60);x0=42-w/2;y0=42-h/2;t=int(rng.integers(3,9));j=lambda:rng.uniform(-4,4)
    stroke(dr,(x0+j(),y0+j()),(x0+j(),y0+h+j()),rng.uniform(-3,3),t)
    for yy,ww in ((y0,w),(y0+h/2+j(),w*rng.uniform(.6,1)),(y0+h,w)):stroke(dr,(x0,yy),(x0+ww+j(),yy+j()),rng.uniform(-3,3),t)
    b=np.asarray(im)>0;X.append(norm(jit(rot(b,int(rng.integers(0,4))))).ravel());F.append(-1)
np.savez_compressed('/tmp/hw/other.npz',X=np.array(X,np.float32),F=np.array(F))
print(len(X))
