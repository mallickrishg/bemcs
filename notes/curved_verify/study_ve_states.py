"""VE fault-face traction states (fault_states = point / mean) on a uniformly opening circle in a Maxwell full space:
the elastic state G v against Lame (sigma_n = -4/3 for bc value (0, 1) (the bemcs normal), nu = 1/4) and the state at t against the exact
relaxation sigma_n(t) = 4/3 exp(-t / tau'), tau' = 1.8. Also a varying-slip circle (cos 2 theta + 0.5 tangential)
against the dislocation-integral traction (elastic state). Eigenvalue check per option.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_ve_states.py
"""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import circle, els_from_points, mid_params, node_params, plain_values, polygon  # noqa: E402
import bemcs  # noqa: E402


def states(ve, mesh, Y):
    f = ve.fault
    el = ve.state_info["element"][f[::2] // 2]
    e = mesh.els
    tx, ty = Y[f[::2]], Y[f[1::2]]
    return el, tx * e.x_shears[el] + ty * e.y_shears[el], tx * e.x_normals[el] + ty * e.y_normals[el]


C.calibrate()
c = circle()
out = {}
slip_var = lambda t: (np.cos(2 * t) + 0.5, 0 * t)  # noqa: E731
ref = C.Reference(c, slip_var)
for fs in ("point", "mean"):
    for frame in ("global", "auto"):
        rows = []
        for N in (16, 32, 64, 128):
            th = node_params(c, N)
            els = els_from_points(polygon(c, th))
            res = {}
            for name, vals in (("open", np.c_[np.zeros(N), np.ones(N)]), ("var", plain_values(c, slip_var, els, th))):
                mesh = C.fault_mesh(els, vals, frame, rheology={"eta_minus": np.ones(N), "eta_plus": np.ones(N)})
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=C.NU, fault_states=fs)
                v = ve.input_vector(mesh.bc_value)
                el, tau, sig = states(ve, mesh, ve.G @ v)
                if name == "open":
                    res["open_elastic"] = float(np.abs(sig + 4 / 3).max() / (4 / 3))
                    y = ve.relax(ve.initial_state(), np.array([1.0]))
                    y = np.asarray(y).reshape(-1, ve.n_y)[-1]
                    _, _, s1 = states(ve, mesh, y)
                    res["open_t1"] = float(np.abs(s1 + 4 / 3 * np.exp(-1 / 1.8)).max() / (4 / 3))
                else:
                    rt, rn = ref.traction_on(mid_params(c, th)[el])
                    sc = max(np.abs(rt).max(), np.abs(rn).max())
                    res["var_shear"] = float(np.abs(tau - rt).max() / sc)
                    res["var_normal"] = float(np.abs(sig - rn).max() / sc)
                res[f"{name}_maxre"] = float(np.linalg.eigvals(ve.A).real.max())
                res[f"{name}_warn"] = sorted({w.category.__name__ for w in wl})
            rows.append(res)
            print(fs, frame, N, {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        out[f"{fs}|{frame}"] = rows
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ve_states.json"), "w"), indent=1)
