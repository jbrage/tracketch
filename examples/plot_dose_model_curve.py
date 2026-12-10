# %%
"""
The dose model's calibrated etch rate V / v_b of the dose averaged over 5 nm, with its band, deep in
the detector and at the original surface (the surface slowdown: there the dose acts k times
smaller), and the mean doses that the calibration tracks reach on the axis (tracketch.models.dose),
from each beam's entrance to its Bragg peak.

The band: the seven calibrated numbers one sigma along each principal direction of their
covariance, the moves added in quadrature.  Below the first knot V = v_b, above the last V is held;
between them it is calibrated on Dörschel's tracks at normal incidence.
"""

import matplotlib.pyplot as plt
import numpy as np

from tracketch.models import dose, scission
from tracketch.track import quadrature

D = np.logspace(2.5, 7.0, 400)
k = dose.SURFACE["dose_factor"]

fig, ax = plt.subplots(figsize=(6, 4))
for factor, ls, name in ((1.0, "-", "deep"), (k, "--", f"at the original surface (dose x {k:.2f})")):
    V = dose.ratio(factor * D)
    lower, upper = quadrature(V, *[(dose.ratio(factor * D, dose.PARAMS - m), dose.ratio(factor * D, dose.PARAMS + m))
                                   for m in dose.BAND])
    ax.fill_between(D, lower, upper, color="C0", alpha=0.15, lw=0)
    ax.plot(D, V, ls, color="C0", label=f"V(D), {name}")
ax.plot(dose.KNOTS_GY, 10 ** np.concatenate([[0.0], dose.PARAMS[:len(dose.KNOTS_GY) - 1]]), "o", color="C0", ms=4,
        label="knots")
for i, (ion, E_MeV) in enumerate([("1H", 1.27), ("4He", 4.0), ("7Li", 11.99), ("11B", 21.5), ("12C", 22.5)]):
    E_MeV_u = E_MeV / int("".join(ch for ch in ion if ch.isdigit()))
    u = np.arange(0.0, scission.range_um(ion, E_MeV_u), 0.05)
    axis = dose.mean_dose(scission.R_WIDE_UM, u, ion, E_MeV_u)[:, 0]
    ax.plot([axis[0], axis.max()], [1.15 ** -(i + 1)] * 2, lw=3, color=f"C{i + 1}", solid_capstyle="butt",
            label=f"{ion} {E_MeV:g} MeV, entrance to Bragg peak")
ax.set(xscale="log", yscale="log", xlabel="dose over 5 nm about the path / Gy", ylabel="V / v_b", ylim=(0.4, 120))
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()
