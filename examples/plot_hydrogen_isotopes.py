# %%
"""
The pits of the hydrogen isotopes (1H, 2H, 3H) against energy per nucleon, in Dörschel's etch
(TASTRAK in 7.25 N NaOH at 70 C, V_b = 1.73 um/h) after 5 and 10 h, under both models: the
diameter of the opening and the depth of the pit below the etched surface.  At the same energy
per nucleon the three move equally fast and lose energy at the same rate, so they differ in
their ranges, longer by the mass number.
"""

import matplotlib.pyplot as plt
import numpy as np

from tracketch import ETCHES, EtchedTrack

V_B = ETCHES["Doerschel"]["V_b_um_h"]
E_MeV_u = np.logspace(-1, 1, 25)
IONS = {"1H": 1, "2H": 2, "3H": 3}

fig, axes = plt.subplots(2, 2, sharex=True, figsize=(9, 7))
for col, (model, name) in enumerate((("dose", "dose model"), ("scission", "bond-scission model"))):
    for i, (ion, A) in enumerate(IONS.items()):
        for t_h, ls in ((5.0, "-"), (10.0, "--")):
            tracks = [EtchedTrack(ion, A * E, V_b_um_h=V_B, t_h=t_h, model=model) for E in E_MeV_u]
            label = f"{ion}, {t_h:g} h"
            axes[0, col].plot(E_MeV_u, [tr.mouth_minor_um for tr in tracks], ls, color=f"C{i}", label=label)
            axes[1, col].plot(E_MeV_u, [tr.depth_um for tr in tracks], ls, color=f"C{i}", label=label)
    axes[0, col].set_title(name)
for ax in axes.flat:
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
axes[0, 0].set_ylabel("diameter of the opening / um")
axes[1, 0].set_ylabel("depth below the etched surface / um")
for ax in axes[1]:
    ax.set_xlabel("energy / (MeV/u)")
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
plt.show()
