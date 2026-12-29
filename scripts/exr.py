import numpy as np, OpenEXR
def write(p, a, half=True):
    a = np.ascontiguousarray(a.astype(np.float16 if half else np.float32))
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB' if a.shape[2] == 3 else 'RGBA': a}).write(p)
def read(p):
    """dict of channel name -> array (channels kept separate)"""
    out = {}
    with OpenEXR.File(p, separate_channels=True) as f:
        for q in f.parts:
            if 'Noisy' in (q.name() or ''): continue
            for k, c in q.channels.items(): out[k] = c.pixels.copy()
    return out
