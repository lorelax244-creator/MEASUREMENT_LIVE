# další Johnovy znaky z jeho screenshotů (verze 2.9): číslice i písmeno E (třída 12)
import json,numpy as np
from scipy import ndimage as nd
rng=np.random.default_rng(37)
spec=[('/tmp/hw/v_e1.json',{1:[9,1,9,5,2,8,6]}),('/tmp/hw/v_e1_big.json',{1:[9,1,9,5,2,8,6]}),
      ('/tmp/hw/v_e2.json',{0:[2,2,9],1:[12,2,6,8],2:[2,8],3:[12,2,5,1]}),('/tmp/hw/v_e2_big.json',{0:[2,2,9],1:[12,2,6,8],2:[2,8],3:[12,2,5,1]}),
      ('/tmp/hw/v_s3.json',{1:[2,4],2:[2,2,9],6:[6,9],7:[2,5,1],16:[6,6]})]
S=[]
for f,rows in spec:
    d=json.load(open(f))
    for i,lab in rows.items():
        v=d[i]['vecs']
        if len(v)!=len(lab):print('skip',f,i,len(v),lab);continue
        S+=[(np.array(a).reshape(28,28),c) for a,c in zip(v,lab)]
old=np.load('/tmp/hw/john.npz')
X=list(old['X']);Y=list(old['Y'])
for im,c in S:
    for _ in range(400):
        a=np.radians(rng.uniform(-10,10));sc=rng.uniform(.85,1.1);sh=rng.uniform(-.15,.15);cc=np.array([14,14])
        M=np.array([[1,0],[sh,1]])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])/sc
        o=nd.affine_transform(im,M,offset=cc-M@cc+rng.uniform(-1,1,2),order=1)
        k=rng.integers(-1,2)
        if k>0:o=nd.grey_dilation(o,size=(2,2))
        X.append(np.clip(o,0,1).ravel());Y.append(c)
np.savez_compressed('/tmp/hw/john.npz',X=np.array(X,np.float32),Y=np.array(Y))
print(len(S),'new glyphs',len(X))
# Johnovy znaky otočené (vzhůru nohama a o 90°) jako „jiný znak“ (12): pomáhá poznat natočení textu
X=list(np.load('/tmp/hw/john.npz')['X']);Y=list(np.load('/tmp/hw/john.npz')['Y'])
for im,c in S:
    ks=[]
    if c in (2,3,4,5,7,12):ks.append(2)
    if c not in (0,1,8):ks+= [1,3]
    for k in ks:
        r=np.rot90(im,k)
        for _ in range(150):
            a=np.radians(rng.uniform(-10,10));cc=np.array([14,14]);M=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            X.append(np.clip(nd.affine_transform(r,M,offset=cc-M@cc,order=1),0,1).ravel());Y.append(12)
np.savez_compressed('/tmp/hw/john.npz',X=np.array(X,np.float32),Y=np.array(Y))
print('with rotated',len(X))
