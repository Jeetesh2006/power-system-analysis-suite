# Power System Analysis Suite

A desktop application, written in Python, for studying a power network in one place: describe the
network once, then run load flow, fault, transient stability and radial distribution analysis on the
same model. Results can be saved to a local database and compared later.

It started as a course project in computer-aided power system analysis, and the aim is teaching and
small-scale study rather than replacing industrial software.

## What it does

| Area | Implementation |
|---|---|
| Modeling | Buses (slack / PV / PQ), generators, loads, lines (nominal-pi), transformers (off-nominal tap), bus shunts; per-unit conversion; JSON case files |
| Network matrices | Y-Bus assembly, Z-Bus by inversion with singularity detection |
| Load flow | Newton-Raphson and Fast Decoupled (XB), reactive-limit (PV to PQ) switching, per-iteration mismatch history, iteration count and run time shown for each method |
| Faults | Three-phase, single line-to-ground, line-to-line, double line-to-ground (Z-Bus + symmetrical components) |
| Stability | Swing equation integrated with SciPy RK45, critical clearing time, equal-area criterion |
| Distribution | Backward-forward sweep for balanced radial feeders |
| Storage | SQLite: save / load / duplicate / delete cases, analysis history |
| Interface | PyQt6 with eight screens and embedded Matplotlib plots |

<!-- Add screenshots to docs/screenshots/ and uncomment:
![Dashboard](docs/screenshots/dashboard.png)
![Load flow](docs/screenshots/load_flow.png)
-->

## Quick start

```bash
git clone https://github.com/Jeetesh2006/power-system-analysis-suite.git
cd power-system-analysis-suite
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python run_gui.py              # graphical interface
python main.py ieee_14_bus     # command-line demonstration
python -m pytest               # tests
```

In the GUI: Network Editor, Load Sample IEEE Case, pick a file from `test_cases/`, then use the
analysis screens. On the Load Flow screen, **Run Both & Compare** shows the iteration count of
Newton-Raphson and Fast Decoupled side by side, with a per-iteration mismatch table and an
overlaid convergence plot.

## Use it as a library

```python
from app.models.network import PowerSystemNetwork
from app.analysis.load_flow_compare import compare_methods

net = PowerSystemNetwork.load_json("test_cases/ieee_14_bus.json")
for method, (result, ms) in compare_methods(net).items():
    print(method.value, result.iterations, "iterations", f"{ms:.1f} ms")
```

## Test cases

| File | Description |
|---|---|
| `ieee_14_bus.json`, `ieee_30_bus.json` | IEEE test systems in MATPOWER-style data |
| `ieee_6_bus.json` | Six-bus textbook-style system assembled by the authors |
| `sample_3_bus.json` | Three-bus Newton-Raphson example (slack + two load buses) |
| `sample_radial_feeder_12_bus.json` | Illustrative 12-bus radial feeder, not a published benchmark |

## Validation

- **IEEE 14-bus load flow vs published reference:** max voltage error 0.0013 pu, max angle error
  0.017 degrees, total loss 13.39 MW (published 13.39 MW), 29 of 29 checks pass for both solvers.
- **Two independent solvers agree** to about 1e-11 pu on the 6, 14 and 30-bus systems
  (reactive limits off, tolerance 1e-8).
- **Faults** are checked against the boundary conditions that define each fault type; **stability**
  by comparing time-domain integration with the equal-area criterion; **distribution** against an
  independent re-computation and Kirchhoff's current law.
- 294 automated tests (`python -m pytest`); GUI smoke tests need PyQt6 and skip themselves without it.

Only the 14-bus load flow is compared with published numbers.

## Known limitations

- **Fault currents are not protection-grade.** The fault Z-Bus is built from the passive network
  only and omits generator reactances, so absolute magnitudes are far too low. The sequence-network
  algebra is verified; the magnitudes are demonstrations. Adding generator reactances is the first
  planned fix.
- Single and double line-to-ground faults need a user-supplied zero-sequence impedance; Z1 = Z2 is assumed.
- Stability uses the classical model for one machine against an infinite bus.
- Distribution analysis is balanced, single-phase equivalent, constant-power loads.
- Y-Bus is a dense array; phase-shifting transformers are not modeled.
- Table-based network editor (no diagram); PDF/HTML report export is not implemented yet.

## Project layout

```
app/models/      Bus, Generator, Load, TransmissionLine, Transformer, PowerSystemNetwork
app/core/        per-unit, Y-Bus, Z-Bus, line parameters
app/analysis/    load flow (NR, FDLF, comparison), faults, stability, distribution, validation
app/database/    SQLite schema and repositories
app/gui/         main window, shared state, eight pages, plot widget
test_cases/      JSON networks        tests/   pytest suite
```

## References

Tinney & Hart (1967), Newton's method for power flow; Stott & Alsac (1974), fast decoupled load flow;
Saadat, *Power System Analysis*; Kersting, *Distribution System Modeling and Analysis*;
Fortescue (1918), symmetrical components.

## Authors

Baibhav B. Uzir, Sarthak S. Joshi, Jeetesh Auddy. Licensed under the MIT License (see `LICENSE`).
