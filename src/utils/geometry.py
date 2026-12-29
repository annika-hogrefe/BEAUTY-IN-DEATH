"""Parametric mesh primitives. Everything returns (vertices, quads)."""
import numpy as np

def gridmesh(P, close=False):
    """(m,n,3) -> verts, quads"""
    m, n = P.shape[:2]; i = np.arange(m*n).reshape(m, n)
    if close: i = np.concatenate([i, i[:, :1]], 1)
    return P.reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
def frames(C):
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u = np.cross(T[0], [.3, .2, .93]); u /= np.linalg.norm(u); U = []
    for t in T: u = u-t*(u@t); u /= np.linalg.norm(u); U.append(u)
    U = np.array(U); return T, U, np.cross(T, U)
def tube(C, r, k=12, caps=True):
    C = np.asarray(C, float); r = np.broadcast_to(r, len(C)).astype(float)
    if caps: C = np.concatenate([C[:1], C, C[-1:]]); r = np.r_[1e-5, r, 1e-5]
    D = C.copy(); D[0] = C[0]+(C[1]-C[2])*1e-3 if caps else C[0]; D[-1] = C[-1]+(C[-2]-C[-3])*1e-3 if caps else C[-1]
    T, U, V = frames(D); a = np.arange(k)*2*np.pi/k
    return gridmesh(C[:, None]+r[:, None, None]*(np.cos(a)[None, :, None]*U[:, None]+np.sin(a)[None, :, None]*V[:, None]), True)
def join(parts):
    """Merge meshes. A part may carry a third array of decoration (see character/ornament.py); parts without it count as plain."""
    V, F, A, n, any_ = [], [], [], 0, any(len(p) > 2 for p in parts)
    for p in parts: V.append(p[0]); F.append(p[1]+n); n += len(p[0]); A.append(p[2] if len(p) > 2 else np.zeros((len(p[0]), 4)))
    out = np.concatenate(V), np.concatenate(F); return out+(np.concatenate(A),) if any_ else out
