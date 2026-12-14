# Johnovy skutečné ručně psané číslice (z jeho fotky) s augmentací
import json,numpy as np
from scipy import ndimage as nd
rng=np.random.default_rng(31)
S=[]
for f,lab in (('/tmp/hw/vj1.json',['12','19','22','28','25','15']),('/tmp/hw/vz.json',['12','19','22','28','25','15'])):
    d=json.load(open(f))[:6]
    for x,t in zip(d,lab):
        if len(x['vecs'])!=len(t):continue
        for v,c in zip(x['vecs'],t):S.append((np.array(v).reshape(28,28),int(c)))
X=[];Y=[]
for im,c in S:
    for _ in range(400):
        a=np.radians(rng.uniform(-10,10));sc=rng.uniform(.85,1.1);sh=rng.uniform(-.15,.15);cc=np.array([14,14])
        M=np.array([[1,0],[sh,1]])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])/sc
        o=nd.affine_transform(im,M,offset=cc-M@cc+rng.uniform(-1,1,2),order=1)
        k=rng.integers(-1,2)
        if k>0:o=nd.grey_dilation(o,size=(2,2))
        elif k<0:o=nd.grey_erosion(o,size=(2,2)) if (nd.grey_erosion(o,size=(2,2))>.3).sum()>15 else o
        X.append(np.clip(o,0,1).ravel());Y.append(c)
np.savez_compressed('/tmp/hw/john.npz',X=np.array(X,np.float32),Y=np.array(Y))
print(len(S),'glyphs',len(X))
