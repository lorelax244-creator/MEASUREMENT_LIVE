import numpy as np,jax,jax.numpy as jnp,pickle,time
d=np.load('/tmp/hw/aug.npz');o=np.load('/tmp/hw/ones.npy');xs=np.load('/tmp/hw/xs.npy')
X=np.concatenate([d['XA'],o,xs]).reshape(-1,28,28,1);Y=np.concatenate([d['YA'],np.ones(len(o),int),np.full(len(xs),10)])
pr=np.load('/tmp/hw/printed.npz');tr=(pr['F']%7!=0)
X=np.concatenate([X,pr['X'][tr].reshape(-1,28,28,1),pr['X'][tr].reshape(-1,28,28,1)]);Y=np.concatenate([Y,pr['Y'][tr],pr['Y'][tr]])
ot=np.load('/tmp/hw/other.npz')['X'];X=np.concatenate([X,ot.reshape(-1,28,28,1)]);Y=np.concatenate([Y,np.full(len(ot),12)])
jn=np.load('/tmp/hw/john.npz');X=np.concatenate([X,jn['X'].reshape(-1,28,28,1)]);Y=np.concatenate([Y,jn['Y']])
XP=pr['X'][~tr].reshape(-1,28,28,1);YP=pr['Y'][~tr]
XT=d['XT'].reshape(-1,28,28,1);YT=d['YT']
k=jax.random.split(jax.random.PRNGKey(0),4)
he=lambda k,s,fan:jax.random.normal(k,s)*np.sqrt(2/fan)
P={'c1':he(k[0],(3,3,1,16),9),'b1':jnp.zeros(16),'c2':he(k[1],(3,3,16,32),144),'b2':jnp.zeros(32),
   'f1':he(k[2],(7*7*32,64),1568),'g1':jnp.zeros(64),'f2':he(k[3],(64,13),64),'g2':jnp.zeros(13)}
def conv(x,w,b):return jax.lax.conv_general_dilated(x,w,(1,1),'SAME',dimension_numbers=('NHWC','HWIO','NHWC'))+b
def pool(x):return jax.lax.reduce_window(x,-jnp.inf,jax.lax.max,(1,2,2,1),(1,2,2,1),'VALID')
def fwd(P,x):
    x=pool(jax.nn.relu(conv(x,P['c1'],P['b1'])));x=pool(jax.nn.relu(conv(x,P['c2'],P['b2'])))
    x=x.reshape(x.shape[0],-1);x=jax.nn.relu(x@P['f1']+P['g1']);return x@P['f2']+P['g2']
def loss(P,x,y):return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(fwd(P,x)),y[:,None],1))
M={k:jnp.zeros_like(v) for k,v in P.items()};V={k:jnp.zeros_like(v) for k,v in P.items()}
@jax.jit
def step(P,M,V,t,x,y,lr):
    g=jax.grad(loss)(P,x,y)
    M={k:.9*M[k]+.1*g[k] for k in P};V={k:.999*V[k]+.001*g[k]**2 for k in P}
    P={k:P[k]-lr*(M[k]/(1-.9**t))/(jnp.sqrt(V[k]/(1-.999**t))+1e-8) for k in P};return P,M,V
pred=jax.jit(lambda P,x:fwd(P,x).argmax(1))
rng=np.random.default_rng(0);t=0;B=128
for ep in range(7):
    t0=time.time();idx=rng.permutation(len(X));lr=1e-3*(0.6**ep)
    for i in range(0,len(X)-B+1,B):
        t+=1;j=idx[i:i+B];P,M,V=step(P,M,V,t,X[j],Y[j],lr)
    acc=np.mean(np.concatenate([np.asarray(pred(P,XT[i:i+2000])) for i in range(0,10000,2000)])==YT)
    accp=np.mean(np.asarray(pred(P,XP))==YP)
    print(ep,round(time.time()-t0),'s acc',acc,'printed',accp,flush=True)
pickle.dump({k:np.asarray(v) for k,v in P.items()},open('/tmp/hw/cnn.pkl','wb'))
