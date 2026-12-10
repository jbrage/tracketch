# %%
"""
The etched track of a 4 MeV alpha particle entering TASTRAK at 40 degrees to the normal, after 2 h
in 7.25 N NaOH at 70 C (bulk etch rate 1.73 ± 0.05 um/h), under each etch-rate model: the
bond-scission model with its surface slowdown (the default) and without it, and the dose model as
published.  The shading is the bond-scission model's uncertainty, from Yamada's constant y and the
bulk etch rate, each one sigma off, added in quadrature (EtchedTrack's uncertainty=True).

Left: the opening on the etched surface, y along the plane of incidence from the entry point.
Right: the pit in the plane of incidence, depth below the etched surface.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from tracketch import ETCHES, EtchedTrack

MODELS = {
    "bond-scission model": dict(uncertainty=True),
    "bond-scission model, no surface slowdown": dict(surface_slowdown=False, uncertainty=True),
    "dose model": dict(model="dose"),
}
V_B_ERR = ETCHES["Doerschel"]["V_b_err_um_h"]


def section_outline(s):
    """The pit in the plane of incidence as one closed curve: the bottom, then the top back."""
    pit = np.isfinite(s["bottom_um"])
    return np.concatenate([s["y_um"][pit], s["y_um"][pit][::-1]]), np.concatenate([s["bottom_um"][pit], s["top_um"][pit][::-1]])


def band(ax, outer, inner, color):
    """Shade between two closed curves (x, y), the band's upper and lower edge."""
    verts = np.concatenate([np.column_stack(outer), np.column_stack(inner)[::-1]])
    codes = np.full(len(verts), Path.LINETO)
    codes[[0, len(outer[0])]] = Path.MOVETO
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, alpha=0.25, lw=0))


fig, (ax_mouth, ax_pit) = plt.subplots(1, 2, figsize=(10, 4.2))
for label, kw in MODELS.items():
    tr = EtchedTrack("4He", 4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, V_b_err_um_h=V_B_ERR, **kw)
    print(tr)
    (line,) = ax_mouth.plot(*tr.outline, label=label)
    ax_pit.plot(*section_outline(tr.section), color=line.get_color())
    if tr.lower is not None:
        band(ax_mouth, tr.upper["outline"], tr.lower["outline"], line.get_color())
        band(ax_pit, tr.upper["section"], tr.lower["section"], line.get_color())

ax_mouth.set(xlabel="y / um", ylabel="z / um", title="opening on the etched surface", aspect="equal")
ax_mouth.legend(fontsize=8)
ax_pit.set(xlabel="y / um", ylabel="depth below the etched surface / um", title="pit in the plane of incidence",
           aspect="equal")
ax_pit.invert_yaxis()
fig.tight_layout()
plt.show()
