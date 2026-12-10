# Examples

Scripts that run on the package alone. The plotting scripts need matplotlib:

```bash
pip install -e ".[examples]"
```

| script | what it shows |
|---|---|
| [`MWE.py`](MWE.py) | the minimal working example: one track under both models and the uncertainty band of its depth |
| [`plot_etched_track.py`](plot_etched_track.py) | the opening and the pit of a 4 MeV alpha particle at 40 degrees under each model, with the band |
| [`plot_surface_slowdown.py`](plot_surface_slowdown.py) | the two surface slowdowns and their effect on the etch rate and pit length of 7Li and 12C |
| [`plot_dose_model_curve.py`](plot_dose_model_curve.py) | the dose model's etch-rate curve V(D) with its band |
| [`plot_hydrogen_isotopes.py`](plot_hydrogen_isotopes.py) | the pits of proton, deuteron and triton under both models |
| [`plot_RDD.py`](plot_RDD.py) | radial dose distributions of protons, helium and carbon |
| [`plot_LET_CSDA.py`](plot_LET_CSDA.py) | stopping power and CSDA range of hydrogen isotopes, helium and carbon |
