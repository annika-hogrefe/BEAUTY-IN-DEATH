import sys,os;sys.path.insert(0,os.path.dirname(__file__));import exr,numpy as np,cv2
d=exr.read(sys.argv[1]);print({k:(v.shape,float(v.min()),float(v.max())) for k,v in d.items()})
p=[q for q in d if q.endswith('.R') or q=='R'][0][:-1]
a=np.stack([d[p+c] for c in 'BGR'],-1);cv2.imwrite(sys.argv[2],(np.clip(1-np.exp(-a*1.25),0,1)**(1/2.2)*255).astype('uint8'))
