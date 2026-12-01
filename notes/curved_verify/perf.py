"""Hat-transform build time (the part the branch changed) on large curved meshes: main vs branch frames.
Usage: PYTHONPATH=<code> conda run -n bemcs python perf.py <tag>"""
import inspect
import sys
import time

import numpy as np

import bemcs

tag = sys.argv[1]
kw = {} if tag == "main" else {"slip_gradient_frame": tag}
for N in [int(a) for a in sys.argv[2:]] or (256, 1024, 2048):
    th = np.pi / 2 - 2 * np.pi * np.arange(N + 1) / N
    p = np.c_[np.cos(th), np.sin(th)]
    p[-1] = p[0]
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
    bemcs.standardize_els_geometry(els, reorder=False)
    for bc in ("s", "t"):
        m = bemcs.Mesh(els, bc_type=np.full((N, 2), bc), bc_value=np.zeros((N, 2)), mu_minus=1.0, mu_plus=1.0,
                       basis={"slip": "hat"}, **kw)
        t0 = time.perf_counter()
        m.transform("slip", geometry="planestrain")
        print(tag, N, bc, f"{time.perf_counter() - t0:.2f}s", flush=True)
