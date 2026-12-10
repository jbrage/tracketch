# %%
"""
Radial dose distributions (RDDs) for different ions.

Plots the Cucinotta RDD for protons, helium, and carbon ions at selected
energies. The RDD describes how dose falls off radially from the ion track.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from tracketch import get_RDD_Gy, get_LET_keV_um

r_m = np.logspace(-8.5, -3, 200)

ions = [
    ("1H", 3.0, "$^1$H"),
]

fig, ax = plt.subplots(dpi=300, figsize=(4, 3))
for particle, E_MeV_u, label in ions:
    dose = get_RDD_Gy(r_m, E_MeV_u, particle, RDD_name="CucinottaExtTarget")
    ax.loglog(r_m * 1e6, dose, label=f"{label} @ {E_MeV_u:.0f} MeV/u")

    LET_keV_um = get_LET_keV_um(E_MeV_u, particle, material_name="water")
    print(f"{particle} @ {E_MeV_u} MeV/u: LET = {LET_keV_um:.2f} keV/µm")

ax.grid(alpha=0.5, which="both", linestyle="--")
ax.set_xlabel("Radius $r$ / µm")
ax.set_ylabel("Dose $D(r)$ / Gy")
ax.legend()
# ax.set_title("Radial dose distribution (Geiss)")
plt.tight_layout()
plt.show()


ions = [
    ("1H", 10.0, "$^1$H"),
    ("1H", 5.0, "$^1$H"),
    ("1H", 2.0, "$^1$H"),
    ("1H", 1.0, "$^1$H"),
    ("1H", 0.5, "$^1$H"),
    ("1H", 0.1, "$^1$H"),
]

fig, ax = plt.subplots(dpi=300, figsize=(4, 3))
energies_MeV_u = [E_MeV_u for _, E_MeV_u, _ in ions]
norm = Normalize(vmin=min(energies_MeV_u), vmax=max(energies_MeV_u))
cmap = plt.get_cmap("viridis")

for particle, E_MeV_u, label in ions:
    dose = get_RDD_Gy(r_m, E_MeV_u, particle, RDD_name="CucinottaExtTarget")
    ax.loglog(r_m * 1e6, dose, color=cmap(norm(E_MeV_u)), label=f"{E_MeV_u:.1f}")

    LET_keV_um = get_LET_keV_um(E_MeV_u, particle, material_name="water")
    print(f"{particle} @ {E_MeV_u} MeV/u: LET = {LET_keV_um:.2f} keV/µm")

ax.grid(alpha=0.5, which="both", linestyle="--")
ax.set_xlabel("Radius $r$ / µm")
ax.set_ylabel("Dose $D(r)$ / Gy")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
colorbar = fig.colorbar(sm, ax=ax, pad=0.02)
colorbar.set_label("Proton energy / MeV/u")
ax.set_title("Proton radial dose distribution in CR-39")
plt.tight_layout()
plt.show()


ions = [
    ("1H", 3.0, "$^1$H"),
    ("12C", 430.0, "$^{12}$C"),
    # ("16O", 400.0, "$^{16}$O"),
]

fig, ax = plt.subplots(dpi=300, figsize=(4, 3))
for particle, E_MeV_u, label in ions:
    dose = get_RDD_Gy(r_m, E_MeV_u, particle, RDD_name="CucinottaExtTarget")
    ax.loglog(r_m * 1e6, dose, label=f"{label} @ {E_MeV_u:.0f} MeV/u")

    LET_keV_um = get_LET_keV_um(E_MeV_u, particle, material_name="water")
    print(f"{particle} @ {E_MeV_u} MeV/u: LET = {LET_keV_um:.2f} keV/µm")

ax.grid(alpha=0.5, which="both", linestyle="--")
ax.set_xlabel("Radius $r$ / µm")
ax.set_ylabel("Dose $D(r)$ / Gy")
ax.legend()
# ax.set_title("Radial dose distribution (Geiss)")
plt.tight_layout()
plt.show()
