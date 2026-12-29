import sys,os,glob;sys.path.insert(0,os.path.dirname(__file__));import exr,numpy as np,cv2
o=[]
for f in sys.argv[2:]:
    d=exr.read(f);p=[q for q in d if q.endswith('Combined.R')][0][:-1];a=np.stack([d[p+c] for c in 'BGR'],-1).astype(np.float32);o.append(np.clip(1-np.exp(-a*1.25),0,1)**(1/2.2)*255)
cv2.imwrite(sys.argv[1],np.hstack(o))
