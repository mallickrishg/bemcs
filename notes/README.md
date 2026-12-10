# Development notes

Derivations, decisions and progress behind bemcs. The user-facing documentation is in `docs/` (published at
https://mallickrishg.github.io/bemcs/); these notes keep the full history the docs summarise.

| File | What it holds |
|---|---|
| `tasks.md` | Status and open problems (section 0, read first), and the history of every task; completed work is struck through. |
| `viscoelastic_theory.md` | Viscoelasticity (Maxwell, Burgers) and gravity as a boundary-only problem: derivations, the pressure layer, faults in viscous material, density jumps, tests and open questions. Code comments cite it as "note 3.5a" and so on. |
| `quadratic_forces_theory.md` | The quadratic force hats: kernels, the hat basis and free ends, element-mean rows and why they are needed. |
| `curved_faults_theory.md` | Curved faults: why the global-frame slip-gradient rows made shear first order, the local-frame rows, the kink-log analysis, where each frame applies, and the mean fault states. |
| `fault_channel_experiments.md` | Steady creep on a non-planar fault in a Maxwell channel (experiments behind a fault-in-channel example, since removed): loading checks, material-constant scaling, channel confinement, the Gabor sweep scaling, dimensionless groups, the example's resolution with old and new rows. |
| `curved_faults_verification.md` | Independent verification of the curved-fault rows (run against 73efc5e to caeb79f, before the later junction, corner and `fault_states` changes): exact tests, convergence, meshing rules (kink angle, neighbour length ratio), trade-offs. Scripts, results and figures in `curved_verify/`. |

When a feature lands, record it in `tasks.md` (and the theory note it belongs to), then in `docs/` for users.
