"""
The dose model, published as Christensen, Radiat. Meas. 196 (2026) 107726: the local dose maps
straight onto the local etch rate.

    dose D(r, z)  ->  its mean over a disc, <D>  ->  v / v_b = V(<D>), monotonic

- Dose.  The bond-scission model's (`tracketch.models.scission.dose_map`): libamtrack's Cucinotta
  radial dose, normalised at every depth to SRIM's stopping power in CR-39, with the low-energy
  range correction of Li, B and C (`scission.LOW_ENERGY`), averaged over a disc of radius
  R_DISC_NM = 5 nm, one polyallyl chain (the bond-scission model's R_NM): the etchant removes the
  network chain by chain.  The mean is the energy the ion leaves within the disc over the disc's
  mass, nothing inside the radial dose's inner cut-off, where it has none.  Where the delta rays
  reach beyond the disc, it is the dose at any one radial distance in it times a constant; near
  the end of range, where they do not, it is the stopping power over the disc's mass per unit
  length, and falls with it to nil as the ion stops, while the dose at a point near the path
  rises again.
- Etch rate.  V leaves v_b only within a few nanometres of the path, so the pit follows from the
  rate on the axis alone (`tracketch.track.Track`).
- V is a monotone curve in log <D>: 1 at the first knot and below, log10 V rising from knot to
  knot (PCHIP), constant above the last.  The knots run from the smallest to the largest mean
  dose that the calibration tracks reach on the axis; above the largest the curve is not
  constrained by data.
- The surface slowdown.  In the first micrometres below the original surface every track etches
  more slowly than deeper down at the same dose; deeper than about 4 um Dörschel's track etch
  rates at one dose agree across Li, B and C.  The dose acts as D (1 - (1 - k) exp(-s / d)), s the
  depth below the original surface: k at the surface (SURFACE["dose_factor"]), relaxing to 1
  over d (SURFACE["depth_um"]).
- The ratio V/v_b is taken to hold in any etch, so the model runs at any bulk etch rate, the
  assumption the bond-scission model makes with Yamada's law.

V(D) and the slowdown are calibrated together on Dörschel's tracks at normal incidence (TASTRAK
in 7.25 N NaOH at 70 C, v_b = 1.73 um/h: the 2003 walls and the 2002 lengths and track etch
rates), and stored in calibrated/Doerschel_etching.json with the covariance of the seven numbers
from a jackknife.
"""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from tracketch.models import scission

CALIBRATED = Path(__file__).resolve().parent / "calibrated" / "Doerschel_etching.json"
R_DISC_NM = scission.R_NM               # nm: the dose is averaged over a disc of this radius, one polyallyl chain

with open(CALIBRATED) as f:
    CURVE = json.load(f)
if CURVE["R_disc_nm"] != R_DISC_NM:
    raise ValueError(f"{CALIBRATED.name} was calibrated on the dose over {CURVE['R_disc_nm']} nm, not {R_DISC_NM} nm")
V_B_UM_H = CURVE["V_b_um_h"]            # the bulk etch rate of the calibration's etch
KNOTS_GY = np.array(CURVE["knots_Gy"])
SURFACE = CURVE["surface"]              # the slowdown: dose_factor at the surface, relaxing over depth_um
PARAMS = np.array([*CURVE["log10_V_over_v_b"], SURFACE["dose_factor"], SURFACE["depth_um"]])
"""The seven calibrated numbers: log10(V/v_b) at the knots after the first, the dose factor, the depth."""
COV = np.array(CURVE["covariance"])     # of PARAMS
_lam, _vec = np.linalg.eigh(COV)
BAND = [np.sqrt(max(l, 0.0)) * e for l, e in zip(_lam, _vec.T)]
"""One sigma along each principal direction of COV: the band's moves of PARAMS, one at a time."""

range_um = scission.range_um            # the same ion, the same range


def mean_dose(r_um, z_um, ion, E_MeV_u):
    """The dose averaged over the disc of radius R_DISC_NM about each point, <D>(z, r) in Gy; the
    radial grid r_um must start at the radial dose's inner cut-off (scission.RDD_CUT_UM), inside
    which the radial dose deposits nothing."""
    r_um = np.asarray(r_um, dtype=float)
    if not np.isclose(r_um[0], scission.RDD_CUT_UM, rtol=1e-6):
        raise ValueError(f"the radial grid starts at {r_um[0]:.3g} um, not at the radial dose's inner cut-off, "
                         f"scission.RDD_CUT_UM = {scission.RDD_CUT_UM:.4g} um")
    return scission.disc_average(scission.dose_map(r_um, z_um, ion, E_MeV_u)[0], r_um, R_DISC_NM, core=False)


def ratio(D_Gy, params=PARAMS):
    """V/v_b for the mean dose <D>, elementwise, with log10(V/v_b) at the knots from params, held
    flat where it would fall: 1 at the first knot and below (and for no dose), constant above the
    last knot.  A flat knot a decade below the first starts the curve with zero slope."""
    x = np.log10(KNOTS_GY)
    y = np.maximum.accumulate(np.concatenate([[0.0, 0.0], params[:len(KNOTS_GY) - 1]]))
    curve = PchipInterpolator(np.concatenate([[x[0] - 1.0], x]), y)
    D_Gy = np.clip(np.nan_to_num(np.asarray(D_Gy, dtype=float), nan=0.0), 10.0 ** (x[0] - 1.0), KNOTS_GY[-1])
    return 10.0 ** curve(np.log10(D_Gy))


def speed(ion, E_MeV_u, V_b_um_h, params=PARAMS):
    """The etch rate around the track of one ion, as a function speed(r_um, u_um, theta_rad) -> v(u, r)
    in um/h with r_um the radial distance from the path and u_um the distance along it, theta_rad
    the angle of the track to the surface normal (rad), which puts a point at depth u cos(theta) below the
    original surface.  It carries V_b_um_h, and `moved(params)`, the same ion with other numbers
    (the band), which shares its dose map.  The mean dose is computed on the first call and kept
    for calls on that grid, whose radial distances must start at scission.RDD_CUT_UM."""
    cache = {}

    def make(params):
        k, depth_um = params[-2], params[-1]

        def v(r_um, u_um, theta_rad):
            grid = (np.asarray(r_um, dtype=float), np.asarray(u_um, dtype=float))
            if "grid" not in cache or not all(np.array_equal(a, b) for a, b in zip(grid, cache["grid"])):
                cache["dose_Gy"] = mean_dose(grid[0], grid[1], ion, E_MeV_u)
                cache["grid"] = grid
            slow = 1.0 - (1.0 - k) * np.exp(-grid[1] * np.cos(theta_rad) / depth_um)
            return V_b_um_h * ratio(cache["dose_Gy"] * slow[:, None], params)
        v.V_b_um_h = V_b_um_h
        v.moved = make
        return v
    return make(np.asarray(params, dtype=float))
