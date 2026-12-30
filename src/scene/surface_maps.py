"""Texture maps computed once and stored in the cache: tangent-space normal maps and a roughness map.

A normal map holds the direction of the surface in every pixel (red: right, green: up, blue: outwards), so light catches detail far finer
than the mesh. The snow gets wind crust and ripples, the armour the relief of its engraving."""
import os
import cv2
import numpy as np
from character.ornament import TILE, scrollwork
from utils.helpers import project_path

SNOW_TILE = 1.7          # metres covered by one repeat of the snow maps


def normals(height, metres):
    """Tangent-space normal map (0..1 RGB) of a seamless height field in metres; `metres` is the width of one repeat."""
    step = metres/height.shape[1]; dx = (np.roll(height, -1, 1)-np.roll(height, 1, 1))/(2*step); dy = (np.roll(height, 1, 0)-np.roll(height, -1, 0))/(2*step)          # image rows run downwards
    n = np.stack([-dx, -dy, np.ones_like(dx)], -1); return n/np.linalg.norm(n, axis=-1, keepdims=True)*.5+.5


def _seamless(n, seed, wave, stretch=1., slope=1.6):
    """Repeating noise whose largest features are `wave` of the tile; `stretch` draws them out sideways, as wind does."""
    f = np.fft.fftfreq(n)*n; fx, fy = np.meshgrid(f, f*stretch); r = np.hypot(fx, fy); k = 1/wave
    w = np.where(r > 0, 1/(1+(r/k)**2)**(slope/2+.25), 0)*np.clip(r/k*1.2, 0, 1); a = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).normal(size=(n, n)))*w).real; return a/a.std()


def _save(path, a): cv2.imwrite(path, (np.clip(a, 0, 1)*65535).astype(np.uint16)[..., ::-1] if a.ndim == 3 else (np.clip(a, 0, 1)*65535).astype(np.uint16))


def snow_maps(n=2048):
    """(normal map, roughness map) of wind-packed snow: ripples across the wind, a broken crust, loose grains in the hollows."""
    nor, rou = project_path('cache', 'snow_normal.png'), project_path('cache', 'snow_roughness.png')
    if not (os.path.exists(nor) and os.path.exists(rou)):
        ripple = _seamless(n, 1, .085, .55, 4.2); crust = _seamless(n, 2, .040, .8, 3.0); grain = _seamless(n, 3, .0035, 1., 1.8); plate = 1/(1+np.exp(-3.*_seamless(n, 4, .16, .7, 3.4)))
        h = .0024*ripple+.0016*np.maximum(crust, -.3)*(.4+.6*plate)+.00016*grain*(1.3-plate); _save(nor, normals(h, SNOW_TILE))
        _save(rou, .60-.20*plate+.05*grain+.05*crust)          # crust shines a little, loose snow does not
    return nor, rou


def engraving_normal(depth=.00085):
    """Normal map of the scrollwork on the armour, from its relief."""
    path = project_path('cache', 'engraving_normal.png')
    if not os.path.exists(path):
        rel = cv2.imread(scrollwork(project_path('cache', 'ornament.png')), cv2.IMREAD_GRAYSCALE).astype(np.float32)/255; _save(path, normals(rel*depth, TILE))
    return path
