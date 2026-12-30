"""Decoration of the armour: an original scrollwork relief, and helpers that tell the steel shader where brass and engraving go.

Each decorated vertex carries four numbers in metres: distance inside a brass edge, distance inside an engraved panel (0 or less means
outside), and its position on the plate. The shader turns them into crisp borders at any resolution."""
import os
import cv2
import numpy as np

from utils.helpers import UV_METRES as TILE          # one repeat of the scrollwork, metres


def scrollwork(path, n=1536):
    """Seamless relief: pairs of spiralling vines with leaves, over a stippled ground. White is raised steel."""
    if os.path.exists(path): return path
    S = 4*n//3; im = np.zeros((S, S), np.uint8); rng = np.random.default_rng(8)

    def stroke(P, w0, w1):
        for i in range(len(P)-1):
            w = max(1, int(round((w0+(w1-w0)*i/len(P))*S)))
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1): cv2.line(im, tuple(np.int32(np.round((P[i]+[ox, oy])*S*16))), tuple(np.int32(np.round((P[i+1]+[ox, oy])*S*16))), 255, w, cv2.LINE_AA, 4)

    def leaf(p, a, L, bend):
        t = np.linspace(0, 1, 14); ang = a+bend*t; d = np.stack([np.cos(ang), np.sin(ang)], 1); c = p+np.cumsum(d, 0)*L/14; nrm = np.stack([-d[:, 1], d[:, 0]], 1); w = L*.24*np.sin(np.pi*t**.75)[:, None]
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                o = np.array([ox, oy]); cv2.fillPoly(im, [np.int32(np.round((np.concatenate([c+nrm*w, (c-nrm*w)[::-1]])+o)*S*16))], 255, cv2.LINE_AA, 4); cv2.polylines(im, [np.int32(np.round((c[2:-2]+o)*S*16))], False, 60, max(1, S//420), cv2.LINE_AA, 4)

    def spiral(c, r, a0, hand):
        t = np.linspace(0, 1, 110); a = a0+hand*2*np.pi*1.75*t; rr = r*(1-t)**.80+.10*r; P = c+np.stack([np.cos(a), np.sin(a)], 1)*rr[:, None]; w = .034*r**.5; stroke(P, w, w*.62)
        for o in np.ndindex(3, 3): cv2.circle(im, tuple(np.int32((P[-1]+np.array(o)-1)*S)), int(.125*r*S), 255, -1, cv2.LINE_AA)
        for k in range(3, 78, 8):          # leaves unfurl along the vine, larger outside
            g = a[k]+hand*np.pi/2; q = 1-.0085*k; leaf(P[k], g-hand*.85, r*.62*q, hand*1.7); leaf(P[k+3], g+hand*.7, r*.34*q, -hand*.8)
    # spirals of every size packed on the repeating tile
    circles = []
    for r0 in (.150, .128, .100, .076, .055, .040):
        for _ in range(1500):
            c = rng.random(2)
            if all(np.linalg.norm((c-d+.5) % 1-.5) > (r0+q)*1.03 for d, q in circles): circles.append((c, r0))
    for k, (c, r) in enumerate(circles): spiral(c, r*.93, rng.uniform(0, 6.28), 1 if k % 2 else -1)
    # leaves grow from the nearest vine into whatever space is left
    for _ in range(420):
        solid = np.tile(im > 100, (2, 2)); d, lab = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); q = d[S//4:S//4+S, S//4:S//4+S]
        if _ % 14 == 0:
            ys, xs = np.nonzero(solid); order = np.zeros(lab.max()+1, int); order[lab[ys, xs]] = np.arange(len(ys)); far = np.argwhere((q > .016*S) & (q >= cv2.dilate(q, np.ones((31, 31))) - 1e-3))
            if len(far) == 0: break
            for y, x in far[rng.permutation(len(far))[:60]]:
                n0 = order[lab[y+S//4, x+S//4]]; b = np.array([xs[n0], ys[n0]], float); e = np.array([x, y], float)+S//4; v = (e-b)/S; leaf(b/S, np.arctan2(v[1], v[0])-.35, np.linalg.norm(v)*1.75, .7)
    solid = im > 100; free = cv2.distanceTransform((~np.tile(solid, (2, 2))).astype(np.uint8), cv2.DIST_L2, 5)[:S, :S]
    for _ in range(5200):                                    # punched dots in the ground
        x, y = rng.integers(0, S, 2)
        if free[y, x] > .0075*S: cv2.circle(im, (int(x), int(y)), int(.0042*S), 150, -1, cv2.LINE_AA); free[max(0, y-int(.013*S)):y+int(.013*S), max(0, x-int(.013*S)):x+int(.013*S)] = 0
    f = np.pad(im.astype(np.float32)/255, 40, mode='wrap'); r = cv2.GaussianBlur(f, (0, 0), S/420); r = .55*r+.45*cv2.GaussianBlur(f, (0, 0), S/150)*np.minimum(1, f+.25); r = r[40:-40, 40:-40]; cv2.imwrite(path, np.clip(cv2.resize(r, (n, n), interpolation=cv2.INTER_AREA)*255, 0, 255).astype(np.uint8)); return path


def coords(P):
    """Position of every grid point on its plate, in metres along (columns, rows), centred on the columns."""
    P = np.asarray(P, float); du = np.linalg.norm(np.diff(P, axis=1), axis=2); dv = np.linalg.norm(np.diff(P, axis=0), axis=2); z = np.zeros
    U = np.concatenate([z((len(P), 1)), np.cumsum(du, 1)], 1); V = np.concatenate([z((1, P.shape[1])), np.cumsum(dv, 0)], 0); return U-U[:, -1:]/2, V


def deco(mesh, U, V, trim=None, orn=None):
    """Attach decoration to a grid mesh."""
    n = len(mesh[0]); get = lambda a: np.zeros(n) if a is None else np.broadcast_to(a, U.shape).ravel(); return mesh[0], mesh[1], np.stack([get(trim), get(orn), U.ravel(), V.ravel()], 1)


def gild(mesh):
    """All brass: rivets, rolled edges, buckles."""
    a = np.zeros((len(mesh[0]), 4)); a[:, 0] = 1; return mesh[0], mesh[1], a
