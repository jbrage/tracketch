[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://jbrage.github.io/tracketch/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/1228571338.svg)](https://doi.org/10.5281/zenodo.20024480)

# tracketch

Predicts the etched ion track in CR-39 (PADC) plastic nuclear track detectors. Given an ion, its
energy, its angle of incidence and the etch (bulk etch rate and etching time), `tracketch` gives
the etched pit: its depth, the axes and outline of its opening on the etched surface, and its
cross-section in the plane of incidence.

<p align="center">
  <img src="docs/_static/readme_oblique.png" alt="The pit of a 5.90 MeV alpha particle at 40 degrees after 6.5 and 9.5 h of etching, measured and predicted by the bond-scission model" width="620">
</p>

<p align="center"><sub>The pit of a 5.90 MeV alpha particle entering TASTRAK at 40°, in the plane of incidence
after 6.5 and 9.5 h in 7.25 N NaOH at 70 °C: measured by Dörschel et al., <a
href="https://doi.org/10.1016/S1350-4487(03)00243-9">Radiat. Meas. 37 (2003) 563</a>, and predicted
by the bond-scission model, with its uncertainty band, fitted to none of these tracks. The arrow is
the ion's range.</sub></p>

## Install

In a virtual environment:

```bash
pip install "tracketch[examples] @ git+https://github.com/jbrage/tracketch"
```

or, to work on the code:

```bash
git clone https://github.com/jbrage/tracketch
cd tracketch
pip install -e ".[examples]"
```

The `examples` extra adds matplotlib, which the example scripts draw with. `tracketch` runs on
Linux (x86_64) and Windows (x64), with Python 3.10 to 3.13; macOS on Apple silicon should work but
is untested. [The installation page](https://jbrage.github.io/tracketch/installation.html) has the
details.

## Quick start

```python
from tracketch import EtchedTrack

# a 4 MeV alpha particle entering TASTRAK at 40 degrees to the normal, etched for 2 h in
# 7.25 N NaOH at 70 C (bulk etch rate 1.73 um/h)
tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0)
print(tr)
# EtchedTrack(4He 4 MeV at 40 deg, V_b 1.73 um/h, 2.00 h, scission): pit 2.80 um deep, opening 3.26 x 4.88 um
```

After construction the track holds:

| attribute | what |
|---|---|
| `depth_um` | the deepest point of the pit below the etched surface |
| `mouth_minor_um`, `mouth_major_um` | the axes of the opening on the etched surface |
| `outline` | `(y, z)` of the opening, `y` along the surface in the plane of incidence, from the entry point |
| `section` | the pit in the plane of incidence: `y_um`, and its `top_um` and `bottom_um` below the etched surface |
| `removed_um` | the bulk layer etched away, `V_b * t_h` |

The energy is the ion's whole kinetic energy at the surface, in MeV. The bulk etch rate has no
default, because it depends on the etch.

## The two models

- **`"scission"`** (the default), the bond-scission model: dose → broken bonds → hydroxyl groups
  → etch rate. The bond yields come from infrared measurements on irradiated CR-39 and the etch
  rate from the measured relation between hydroxyl density and bulk etch rate; nothing in this
  chain is fitted to tracks. By default the model adds a smooth ceiling on the etch rate and a
  surface slowdown, slower etching in the first few micrometres below the original surface,
  whose three numbers are fitted to Dörschel's 2002 tracks; `surface_slowdown=False` gives the
  chain alone.
- **`"dose"`**, the dose model: the local dose maps straight onto the local etch rate through a
  curve calibrated on Dörschel's tracks at normal incidence, as published (see Citing).

```python
EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, model="dose")
EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, surface_slowdown=False)

# with the uncertainty band of the pit, in tr.lower and tr.upper
tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0,
                 uncertainty=True, V_b_err_um_h=0.05)
print(tr.lower["depth_um"], tr.depth_um, tr.upper["depth_um"])   # 2.31 2.80 3.36, rounded
```

Both models are set up for TASTRAK CR-39 and give the etch rate as a multiple of the bulk etch
rate, which is taken to hold in any etch. The dose model's curve is calibrated on TASTRAK etched
in 7.25 N NaOH at 70 °C, bulk etch rate 1.73 µm/h.

## Examples

Scripts in [`examples/`](examples/), with their figures in the documentation:

| script | what it shows |
|---|---|
| [`MWE.py`](examples/MWE.py) | the minimal working example above, with both models and the uncertainty band |
| [`plot_etched_track.py`](examples/plot_etched_track.py) | the opening and the pit of a 4 MeV alpha particle at 40 degrees under each model, with the band |
| [`plot_surface_slowdown.py`](examples/plot_surface_slowdown.py) | the two surface slowdowns and their effect on the etch rate and pit length of 7Li and 12C |
| [`plot_dose_model_curve.py`](examples/plot_dose_model_curve.py) | the dose model's etch-rate curve V(D) with its band |
| [`plot_hydrogen_isotopes.py`](examples/plot_hydrogen_isotopes.py) | the pits of proton, deuteron and triton under both models |
| [`plot_RDD.py`](examples/plot_RDD.py) | radial dose distributions of protons, helium and carbon |
| [`plot_LET_CSDA.py`](examples/plot_LET_CSDA.py) | stopping power and CSDA range of hydrogen isotopes, helium and carbon |

## Documentation

[jbrage.github.io/tracketch](https://jbrage.github.io/tracketch/)

## Citing

The dose model is published as
```bibtex
@article{christensen2026unified,
    title = {A unified model for etched-track formation in CR-39 detectors using amorphous track structure theory},
    journal = {Radiation Measurements},
    author = {Jeppe Brage Christensen},
    volume = {196},
    pages = {107726},
    year = {2026},
    issn = {1350-4487},
    doi = {10.1016/j.radmeas.2026.107726},
}
```
The bond-scission model is described in a manuscript submitted to Radiation Measurements
(Christensen et al., 2026).

## License

MIT, see [`LICENSE`](LICENSE).
