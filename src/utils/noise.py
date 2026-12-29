"""Fast numba gradient noise shared by geometry, sky and atmosphere."""
import numpy as np
from numba import njit, prange

@njit(fastmath=True, inline='always')
def _h(x, y, z):
    n = (x*374761393 + y*668265263 + z*1440662683) & 0xffffffff
    n = ((n ^ (n >> 13))*1274126177) & 0xffffffff
    return n ^ (n >> 16)

@njit(fastmath=True, inline='always')
def _g(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h in (12, 14) else z)
    return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)

@njit(fastmath=True)
def pn(x, y, z):
    X = int(np.floor(x)); Y = int(np.floor(y)); Z = int(np.floor(z))
    x -= X; y -= Y; z -= Z
    u = x*x*x*(x*(x*6-15)+10); v = y*y*y*(y*(y*6-15)+10); w = z*z*z*(z*(z*6-15)+10)
    a = _g(_h(X,Y,Z),x,y,z); b = _g(_h(X+1,Y,Z),x-1,y,z)
    c = _g(_h(X,Y+1,Z),x,y-1,z); d = _g(_h(X+1,Y+1,Z),x-1,y-1,z)
    e = _g(_h(X,Y,Z+1),x,y,z-1); f = _g(_h(X+1,Y,Z+1),x-1,y,z-1)
    g = _g(_h(X,Y+1,Z+1),x,y-1,z-1); i = _g(_h(X+1,Y+1,Z+1),x-1,y-1,z-1)
    p = a+u*(b-a); q = c+u*(d-c); r = e+u*(f-e); s = g+u*(i-g)
    p += v*(q-p); r += v*(s-r)
    return p+w*(r-p)

@njit(fastmath=True)
def fbm(x, y, z, o):
    s = 0.0; a = 0.5
    for _ in range(o):
        s += a*pn(x, y, z); a *= 0.5
        x = x*2.03+17.1; y = y*2.03+3.7; z = z*2.03+9.2
    return s

@njit(fastmath=True)
def ridged(x, y, z, o):
    s = 0.0; a = 0.5; w = 1.0
    for _ in range(o):
        n = 1-abs(pn(x, y, z)); n = n*n*w; w = min(1.0, max(0.0, n*1.6))
        s += a*n; a *= 0.5
        x = x*2.05+7.3; y = y*2.05+1.9; z = z*2.05+5.5
    return s

@njit(parallel=True, fastmath=True)
def grid(X, Y, z, o, kind):
    out = np.empty(X.shape, np.float32)
    for i in prange(X.shape[0]):
        for j in range(X.shape[1]):
            out[i, j] = fbm(X[i,j],Y[i,j],z,o) if kind == 0 else ridged(X[i,j],Y[i,j],z,o)
    return out
