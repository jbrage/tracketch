# %%
"""
The surface slowdown: in the first micrometres below the original surface a track etches more slowly
than deeper down, as Dörschel measured for Li, B and C (TASTRAK in 7.25 N NaOH at 70 C).  Both models
have one.

- The bond-scission model's is on by default (EtchedTrack's surface_slowdown=True).  Near the surface
  it averages the cut bridges over a larger disc, R_s, than deeper down, R, mixed with the weight
  w = exp(-s / lambda), s the depth below the original surface; R_s, R and lambda are fitted to her
  2002 tracks (tracketch.models.scission.SURFACE).  surface_slowdown=False is the chain alone: no
  slowdown and no ceiling, nothing taken from tracks but the ranges of Li, B and C.
- The dose model's is always on: the dose acts as D (1 - (1 - k) exp(-s / d)), k and d calibrated
  with its curve (tracketch.models.dose.SURFACE).  surface_slowdown does not apply to it.

(a) how each slowdown fades with depth: the bond-scission model's weight on R_s, the dose model's
    factor on the dose
(b) the bond-scission model's etch rate on the axis of 7Li 7.99 MeV and 12C 19.2 MeV, with and
    without the slowdown
(c) their pit lengths against etch time, with and without
"""

import matplotlib.pyplot as plt
import numpy as np

from tracketch import ETCHES, EtchedTrack, convert_MeV_to_MeV_u
from tracketch.models import dose, scission

V_B_UM_H = ETCHES["Doerschel"]["V_b_um_h"]
BEAMS = {("7Li", 7.99): ("C0", 3.7), ("12C", 19.2): ("C3", 1.4)}   # colour, etch time up to / h
SLOWDOWN = {True: "-", False: "--"}                            # surface_slowdown: line style
R_UM = np.logspace(np.log10(scission.RDD_CUT_UM), -1, 120)    # the radial grid starts at the radial dose's inner cut-off

fig, (ax_w, ax_v, ax_l) = plt.subplots(1, 3, figsize=(14, 4.4))

# (a) the two slowdowns against the depth below the original surface
s_um = np.linspace(0.0, 20.0, 200)
R_nm, R_s_nm, lambda_um = scission.SURFACE["R_nm"], scission.SURFACE["R_surface_nm"], scission.SURFACE["depth_um"]
k, d_um = dose.SURFACE["dose_factor"], dose.SURFACE["depth_um"]
ax_w.plot(s_um, np.exp(-s_um / lambda_um), "k-",
          label=f"bond-scission model: weight on R_s = {R_s_nm} nm\n(R = {R_nm} nm deeper, lambda = {lambda_um} um)")
ax_w.plot(s_um, 1.0 - (1.0 - k) * np.exp(-s_um / d_um), "k:",
          label=f"dose model: factor on the dose\n(k = {k:.2f}, d = {d_um:.1f} um)")
ax_w.set(xlabel="depth below the original surface / um", ylim=(0, 1.05), title="(a) the two slowdowns")
ax_w.legend(fontsize=7, loc="center right")

for (ion, E_MeV), (color, t_max_h) in BEAMS.items():
    E_MeV_u = convert_MeV_to_MeV_u(E_MeV, ion)
    u_um = np.arange(0.0, scission.range_um(ion, E_MeV_u), 0.05)
    times_h = np.linspace(0.05, t_max_h, 15)
    for slowdown, ls in SLOWDOWN.items():
        # (b) the etch rate on the axis: the speed map at the first radial distance, the axis
        v = scission.speed(ion, E_MeV_u, V_B_UM_H, surface_slowdown=slowdown)(R_UM, u_um, 0.0)[:, 0]
        ax_v.plot(u_um, v / V_B_UM_H, ls, color=color, label=f"{ion} {E_MeV:g} MeV" if slowdown else None)
        # (c) the pit length, the depth of the pit below the etched surface at normal incidence
        depth_um = [EtchedTrack(ion, E_MeV, V_b_um_h=V_B_UM_H, t_h=t, surface_slowdown=slowdown).depth_um
                    for t in times_h]
        ax_l.plot(times_h, depth_um, ls, color=color)
        print(f"{ion} {E_MeV:g} MeV, surface_slowdown={slowdown}: v/v_b {v[0] / V_B_UM_H:.1f} at the surface, "
              f"pit {depth_um[-1]:.1f} um after {times_h[-1]:.2f} h")

ax_v.set(xlabel="depth below the original surface / um", ylabel="v / v_b", title="(b) etch rate on the axis")
ax_l.set(xlabel="etch time / h", ylabel="pit length / um", title="(c) pit length")
handles = [plt.Line2D([], [], color="grey", ls="-", label="surface_slowdown=True (default)"),
           plt.Line2D([], [], color="grey", ls="--", label="surface_slowdown=False (no ceiling either)")]
ax_v.legend(fontsize=7, loc="upper left")
ax_l.legend(handles=handles, fontsize=7, loc="lower right")
fig.suptitle("The surface slowdown of the bond-scission model, and the dose model's")
fig.tight_layout()
plt.show()
