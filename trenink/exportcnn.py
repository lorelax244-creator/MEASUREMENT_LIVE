import numpy as np,pickle,json,sys
P=pickle.load(open('/tmp/hw/cnn.pkl','rb'))
order=[('c1','b1'),('c2','b2'),('f1','g1'),('f2','g2')]
Q={};buf=b'CIS1'
for w,b in order:
    W=P[w];s=np.abs(W.reshape(-1,W.shape[-1])).max(0)/127;q=np.round(W/s).astype(np.int8)
    Q[w]=q*s;Q[b]=P[b]
    buf+=s.astype(np.float32).tobytes()+P[b].astype(np.float32).tobytes()+q.tobytes()
open('/home/user/measurement_live/cislice.bin','wb').write(buf);print(len(buf))
pickle.dump(Q,open('/tmp/hw/cnnq.pkl','wb'))
