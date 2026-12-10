"""
The bond-scission model: how fast the etchant moves along and around an ion's track.

    dose D(r, z)  ->  bridges cut, f  ->  <f> over one polyallyl chain  ->  dC_OH = C_ether <f>
                  ->  v = V_b exp(y dC_OH)

- Bridges.  A bridge between two polyallyl chains is carbonate-CH2CH2-ether-CH2CH2-carbonate,
  five bonds in series, so breaking any one cuts it: f = 1 - exp(-D / D_bridge(L)).  The
  characteristic doses of the three bonds come from the infrared cross sections and all rise
  with the local stopping power L as L^0.28 (the bonds a gray breaks fall as L^-0.28).
- Chains.  A polyallyl chain leaves the network only as a whole, so f is averaged over a disc
  of radius R, the size of one chain: R_NM = 5 nm.
- Hydroxyl.  Each cut bridge adds one hydroxyl group, whichever of its five bonds broke, against
  C_ether = 3.65 mol/kg of bridges (one ether each, one per monomer).
- Etch rate.  Yamada's law, ln(v / V_b) = y dC_OH.  Undamaged material etches at V_b.

This chain, with nothing taken from track data but the ranges of Li, B and C (LOW_ENERGY), is
speed(..., surface_slowdown=False).  The model, the default, adds two things to it:

- The ceiling.  The etch rate follows Yamada's law up to about V_MAX / 2 and bends smoothly over
  into V_MAX: v / V_b = 1 + (V_MAX - 1) tanh((chem - 1) / (V_MAX - 1)), chem = exp(y dC_OH).  The
  largest track etch rate Dörschel measured is 55.8 V_b (12C 22.5 MeV); a smooth ceiling reaches
  that with its asymptote above it.  Her 2002 data hardly fix the asymptote: the fit is as good
  from 56 to 75 and slowly worse above; V_MAX = 75 V_b is chosen in that range (check 21).
- The surface slowdown.  In the first micrometres below the original surface the track etches
  more slowly than deeper down.  The model reads this as longer polyallyl chains near the surface:
  the hydroxyl is mixed as w dC_OH(R_surface) + (1 - w) dC_OH(R) with w = exp(-s / depth), s the
  depth below the original surface.  Its cause is open; oxygen lost during irradiation in vacuum
  is one candidate.

R and the slowdown's two numbers (SURFACE) are fitted together to Dörschel's 2002 track lengths,
track etch rates and peaks, with the ceiling held (check 21).
Her peaks are derived from smoothed length curves; fitted without them, the model predicts her 2003
track shapes worse (check 22).

The dose is libamtrack's Cucinotta radial dose distribution, normalised at every depth to
SRIM's stopping power in CR-39.  For Li, B and C the stopping power is lowered at low energy,
where the ion slows below its Bragg peak, so that its ranges are the ones Dörschel measured
(LOW_ENERGY).
"""

from functools import lru_cache

import numpy as np

from tracketch.physics import (
    get_CSDA_um,
    get_dose_map_Gy,
    get_LET_energy_profile,
    get_LET_keV_um,
    get_RDD_Gy,
)
from tracketch.utils import load_config

# CR-39's radiation chemistry, with its sources: tracketch/config/cfg_material_data.yaml
_CR39 = load_config("cfg_material_data.yaml")["materials"]["CR39"]
NA_PER_MOL = 6.02214076e23
C_ETHER_MOL_KG = _CR39["ethers_per_kg"] / NA_PER_MOL  # mol/kg
D_ETHER_GY = _CR39["D_ether_Gy"]
D_CARBONATE_GY = _CR39["D_carbonate_Gy"]
D_ETHYLENE_GY = _CR39["D_ethylene_Gy"]
DETH_A_GY, DETH_P = _CR39["D_ether_law"]["A_Gy"], _CR39["D_ether_law"]["p"]  # D_ether(L) = A (L / keV um^-1)^p
Y_ETCH_KG_MOL = _CR39["y_kg_mol"]                # kg/mol
Y_ERR_KG_MOL = _CR39["y_err_kg_mol"]             # kg/mol, the sigma of EtchedTrack's uncertainty band

R_NM = 5.0                        # nm, one polyallyl chain (Stejny): the chain without the model's additions
V_MAX = 75.0                      # units of V_b: the asymptote of the model's ceiling (above; check 21)
SURFACE = dict(R_nm=5.68, R_surface_nm=7.35, depth_um=3.76)   # the model's R and slowdown, fitted (check 21)
# the uncertainty band's third input: all three bond doses, and so D_bridge, scaled by the factor that
# takes D_ether half-way to each end of the range its beams allow (the drift between beams comes from the
# radial dose and the single hit, which the three bonds share), with R and the slowdown refitted for it
# (check 21 E); R takes up most of D_bridge
D_BRIDGE_SCALE = tuple(0.5 * (1.0 + d / D_ETHER_GY) for d in _CR39["D_ether_range_Gy"])
D_BRIDGE_BAND = {-1: (D_BRIDGE_SCALE[0], dict(R_nm=6.48, R_surface_nm=8.44, depth_um=4.16)),
                 +1: (D_BRIDGE_SCALE[1], dict(R_nm=5.27, R_surface_nm=6.75, depth_um=3.75))}

RDD_NAME = "Cucinotta"            # the radial dose model
RDD_CORE_NM = None                # its core radius, None for the configured one
RHO_KG_M3 = 1e3 * _CR39["density_g_cm3"]
RDD_CUT_UM = 5e-5 / _CR39["density_g_cm3"] * (1 + 1e-9)   # um: the RDD's inner cut-off, libamtrack's 0.05 nm at
                                                             # unit density; a hair above, so a grid made through
                                                             # log10 keeps its first node inside
R_WIDE_UM = np.logspace(np.log10(RDD_CUT_UM), 4.0, 600)   # the RDD's inner cut-off to 1 cm
RDD_E_MIN_MEV_U = 1e-3       # MeV/u: below it, the last tenth of a micrometre of a track, where the delta rays carry a
                             # few eV, the radial dose keeps its shape here, scaled to the falling stopping power

# The stopping power of Li, B and C at low energy, where the ion slows below its Bragg peak, its
# charge falls and the tables are least certain: SRIM's times s(E) = 1 - (1 - s0) exp(-E / E_c), E the
# local energy per nucleon and E_c the ion's Bragg-peak energy in CR-39.  s0 makes the weighted mean
# residual of the ion's ranges against Dörschel's measured ones nil (Dörschel et al., Radiat. Meas. 35
# (2002) 177, Fig. 3; check 21).
# Above about 1 MeV/u the tables stand, so every track of an ion is lengthened by about the same
# length, as her ranges are: carbon's by 1.1 to 1.3 um at 14.8 to 22.5 MeV.
LOW_ENERGY = {"7Li": (0.9363, 0.2281), "11B": (0.7599, 0.3190), "12C": (0.8057, 0.3738)}   # s0, E_c / (MeV/u)
_E_TABLE_MEV_U = np.logspace(-3.0, np.log10(20.0), 2000)  # MeV/u, where the correction's range is tabulated


def stopping_scale(ion, E_MeV_u):
    """The factor on SRIM's stopping power at the local energy E_MeV_u (scalar or array)."""
    E_MeV_u = np.asarray(E_MeV_u, dtype=float)
    if ion not in LOW_ENERGY:
        return np.ones_like(E_MeV_u)
    s0, E_c_MeV_u = LOW_ENERGY[ion]
    return 1.0 - (1.0 - s0) * np.exp(-E_MeV_u / E_c_MeV_u)


@lru_cache(maxsize=32)
def _range_tables(ion, source):
    """The source's range at each energy of _E_TABLE_MEV_U, and the range the correction adds below it,
    int_0^E (1/s - 1) dR."""
    R_um = np.array([float(get_CSDA_um(e, ion, "CR39", source=source)) for e in _E_TABLE_MEV_U])
    return R_um, np.cumsum(np.diff(R_um, prepend=0.0) * (1.0 / stopping_scale(ion, _E_TABLE_MEV_U) - 1.0))


def range_um(ion, E_MeV_u, source="SRIM"):
    """The ion's range in CR-39: the source's, lengthened by the low-energy correction."""
    R_um = float(get_CSDA_um(E_MeV_u, ion, "CR39", source=source))
    return R_um + float(np.interp(E_MeV_u, _E_TABLE_MEV_U, _range_tables(ion, source)[1])) if ion in LOW_ENERGY else R_um


def cut_rate_per_Gy(LET_keV_um, D_bridge_scale=1.0):
    """1 / D_bridge(L): the rate at which a gray cuts a bridge, every bond dose times D_bridge_scale."""
    L_keV_um = np.maximum(np.asarray(LET_keV_um, dtype=float), 1e-3)
    inv_e_per_Gy = 1.0 / (DETH_A_GY * L_keV_um ** DETH_P)
    return inv_e_per_Gy * (1.0 + 2.0 * D_ETHER_GY / D_CARBONATE_GY + 2.0 * D_ETHER_GY / D_ETHYLENE_GY) / D_bridge_scale


def disc_average_operator(r_um, R_um, sub=32, core=True):
    """Matrix W with <f>(r_i) = sum_j W[i,j] f(r_j): the mean of an axisymmetric f over a disc
    of radius R centred at radius r_i, with f linear in r between the nodes and, inside the first,
    flat (core=True) or nil (core=False: a dose on a grid from the RDD's cut-off, inside which the
    RDD deposits nothing).  The arc of each circle r inside the disc is exact and the integral
    over r is the midpoint rule on at least `sub` points per interval and 8 across the disc."""
    r_um = np.asarray(r_um, dtype=float)
    n = r_um.size
    dr_um = np.diff(r_um)
    cnt = np.maximum(sub, np.ceil(dr_um / (0.25 * R_um)).astype(int))  # at least 8 points across the disc
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    j = np.repeat(np.arange(n - 1), cnt)
    frac = (np.arange(cnt.sum()) - start[j] + 0.5) / cnt[j]          # position within the interval
    s_um = r_um[j] + frac * dr_um[j]
    r0_um = r_um[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = (s_um ** 2 + r0_um ** 2 - R_um ** 2) / (2.0 * s_um * r0_um)
    ang = 2.0 * np.arccos(np.clip(cosang, -1.0, 1.0))
    ang = np.where(s_um + r0_um <= R_um, 2.0 * np.pi, ang)
    ang = np.where(np.abs(s_um - r0_um) >= R_um, 0.0, ang)
    arc = ang * s_um * dr_um[j] / cnt[j]
    W = np.zeros((n, n))
    W[:, :-1] += np.add.reduceat(arc * (1.0 - frac), start, axis=1)
    W[:, 1:] += np.add.reduceat(arc * frac, start, axis=1)
    if core:
        # the disc inside the first node, r < r_0, at the value of f there: the exact overlap of the
        # circle r_0 with the averaging disc, so a grid starting outside the RDD's cut-off keeps the core
        a_um, d_um = r_um[0], r_um
        with np.errstate(invalid="ignore"):
            lens = (a_um ** 2 * np.arccos(np.clip((d_um ** 2 + a_um ** 2 - R_um ** 2) / (2 * d_um * a_um), -1, 1))
                    + R_um ** 2 * np.arccos(np.clip((d_um ** 2 + R_um ** 2 - a_um ** 2) / (2 * d_um * R_um), -1, 1))
                    - 0.5 * np.sqrt(np.maximum((-d_um + a_um + R_um) * (d_um + a_um - R_um) * (d_um - a_um + R_um) * (d_um + a_um + R_um), 0.0)))
        W[:, 0] += np.where(d_um + a_um <= R_um, np.pi * a_um ** 2, np.where(d_um >= a_um + R_um, 0.0, lens))
    W /= np.pi * R_um ** 2
    # rows whose disc reaches past the last node are renormalised over what is inside
    return W / W.sum(axis=1, keepdims=True)


@lru_cache(maxsize=32)
def _operator(r_bytes, R_um, core):
    """disc_average_operator for a grid given as bytes, built once per grid, radius and core."""
    return disc_average_operator(np.frombuffer(r_bytes), R_um, core=core)


def disc_average(f, r_um, R_nm, core=True):
    """<f>_R row by row, with f inside the first node as disc_average_operator's `core`.  A disc a
    few nanometres across is the identity beyond a few tens of nanometres, so the operator is only
    built for the inner columns."""
    R_um = R_nm * 1e-3
    n = int(np.searchsorted(r_um, 20.0 * R_um)) + 1
    out = np.array(f, dtype=float, copy=True)
    out[:, :n] = f[:, :n] @ _operator(np.ascontiguousarray(r_um[:n], dtype=float).tobytes(), R_um, core).T
    return out


def energy_and_stopping(z_um, ion, E_MeV_u, source="SRIM"):
    """Energy and stopping power along the track, from the stopping-power `source` (to the end of
    range, where it falls with the velocity, and nil past it), and the factor s on it at each
    depth.  With the low-energy correction the ion has the energy E at the depth z
    where its corrected residual range is its range less z: the source's depth z' = z - X(E0) + X(E),
    X the range the correction adds below an energy."""
    z_um = np.asarray(z_um, dtype=float)
    if ion in LOW_ENERGY:
        R_um, X_um = _range_tables(ion, source)
        below = _E_TABLE_MEV_U < E_MeV_u
        X0_um = float(np.interp(E_MeV_u, _E_TABLE_MEV_U, X_um))
        zs_um = np.concatenate([[0.0], float(get_CSDA_um(E_MeV_u, ion, "CR39", source=source)) - R_um[below][::-1]])
        zt_um = zs_um + X0_um - np.concatenate([[X0_um], X_um[below][::-1]])  # the same energies' corrected depths
        z_um = np.where(z_um <= zt_um[-1], np.interp(z_um, zt_um, zs_um), zs_um[-1] + (z_um - zt_um[-1]))
    E_prof_MeV_u, _ = get_LET_energy_profile(z_um, E_MeV_u, ion, "CR39", range_straggling=False, source=source)
    s = stopping_scale(ion, E_prof_MeV_u)
    LET_keV_um = s * np.array([get_LET_keV_um(e_MeV_u, ion, "CR39", source=source) if e_MeV_u > 0.0 else 0.0 for e_MeV_u in E_prof_MeV_u])
    return E_prof_MeV_u, LET_keV_um, s


def rdd_norm(E_prof_MeV_u, ion, s=1.0, source="SRIM"):
    """s L / int 2 pi r D rho dr at each energy, the RDD integrated on its own wide grid, so the
    dose integrates to the source's stopping power times s (a number or one per energy;
    libamtrack's own is lower for slow heavy ions).  Below RDD_E_MIN_MEV_U the RDD keeps its shape
    there (dose_map), and with it its integral.  The factor without s varies slowly with energy, so
    it is computed on 40 energies per decade and interpolated in log E."""
    E_MeV_u = np.asarray(E_prof_MeV_u, dtype=float)
    out = np.ones_like(E_MeV_u)
    live = E_MeV_u > 0.0
    if live.any():
        Eh_MeV_u = np.maximum(E_MeV_u[live], RDD_E_MIN_MEV_U)              # the energy of the RDD's shape
        lo, hi = np.log10(Eh_MeV_u.min()), np.log10(Eh_MeV_u.max())
        grid_MeV_u = np.logspace(lo, hi, max(2, int(40 * (hi - lo)) + 2))
        r_m = R_WIDE_UM * 1e-6
        factor = np.empty_like(grid_MeV_u)
        for i, Eg_MeV_u in enumerate(grid_MeV_u):
            D_Gy = np.nan_to_num(get_RDD_Gy(r_m, float(Eg_MeV_u), ion, RDD_NAME, "CR39", core_nm=RDD_CORE_NM,
                                            normalise_to_LET=False, LET_source=source), nan=0.0)
            integral_keV_um = np.sum(np.pi * (r_m[1:] + r_m[:-1]) * 0.5 * (D_Gy[1:] + D_Gy[:-1]) * np.diff(r_m)) \
                * RHO_KG_M3 * 1e-6 / 1.602176634e-16                      # keV/um
            factor[i] = get_LET_keV_um(float(Eg_MeV_u), ion, "CR39", source=source) / integral_keV_um
        out[live] = np.interp(np.log10(Eh_MeV_u), np.log10(grid_MeV_u), factor)
        low = live & (E_MeV_u < RDD_E_MIN_MEV_U)                           # the shape held, the stopping power falling
        out[low] *= np.array([get_LET_keV_um(float(e_MeV_u), ion, "CR39", source=source) for e_MeV_u in E_MeV_u[low]]) \
            / get_LET_keV_um(RDD_E_MIN_MEV_U, ion, "CR39", source=source)
    return out * s


def dose_map(r_um, z_um, ion, E_MeV_u, source="SRIM"):
    """Radial dose D(z, r) in Gy along the track, integrating to the stopping power at each z,
    and that stopping power.  The radial dose changes with depth only through the energy, so it
    is computed on 40 energies per decade and interpolated in log D and log E: one libamtrack
    call per tabulated energy instead of one per depth, and no pit moves by 0.001 um.  Below
    RDD_E_MIN_MEV_U it keeps its shape there."""
    E_prof_MeV_u, LET_keV_um, s = energy_and_stopping(z_um, ion, E_MeV_u, source)
    E_arr_MeV_u = np.asarray(E_prof_MeV_u, dtype=float)
    dose_Gy = np.zeros((E_arr_MeV_u.size, np.size(r_um)))
    live = E_arr_MeV_u > 0.0
    if live.any():
        Eh_MeV_u = np.maximum(E_arr_MeV_u[live], RDD_E_MIN_MEV_U)             # the energy of the RDD's shape
        lo, hi = np.log10(Eh_MeV_u.min()), np.log10(Eh_MeV_u.max())
        grid_MeV_u = np.logspace(lo, hi, max(2, int(40 * (hi - lo)) + 2))
        table_Gy = np.nan_to_num(np.asarray(get_dose_map_Gy(
            z_um=np.zeros(grid_MeV_u.size), r_um=r_um, energy_MeV_u_array=grid_MeV_u, particle_name=ion,
            material_name="CR39", RDD_name=RDD_NAME, LET_source=source, core_radius_nm=RDD_CORE_NM,
            normalise_to_LET=False), dtype=float), nan=0.0)
        x = np.interp(np.log10(Eh_MeV_u), np.log10(grid_MeV_u), np.arange(grid_MeV_u.size))  # fractional row of the table
        j = np.minimum(x.astype(int), grid_MeV_u.size - 2)
        w = (x - j)[:, None]
        log_table = np.log(np.maximum(table_Gy, 1e-300))
        dose_Gy[live] = np.exp((1.0 - w) * log_table[j] + w * log_table[j + 1])
        dose_Gy[dose_Gy < 1e-290] = 0.0                                           # beyond the delta rays' reach
    dose_Gy *= rdd_norm(E_prof_MeV_u, ion, s, source)[:, None]
    return dose_Gy, LET_keV_um


def ceiling(chem):
    """The model's etch rate in units of V_b from Yamada's law's, chem = exp(y dC_OH): Yamada's law up
    to about V_MAX / 2, bending smoothly over into V_MAX."""
    return 1.0 + (V_MAX - 1.0) * np.tanh((chem - 1.0) / (V_MAX - 1.0))


def speed(ion, E_MeV_u, V_b_um_h, surface_slowdown=True, y_kg_mol=None, D_bridge_edge=0):
    """The etch rate around the track of one ion, as a function speed(r_um, u_um, theta_rad) -> v(u, r)
    in um/h: r_um the radial distance from the track and u_um the distance along it from the entry
    point (u_um >= 0), theta_rad the angle of the track to the surface normal, which puts a point
    at depth u cos(theta) below the original surface.  The function carries V_b_um_h.  y_kg_mol is
    Yamada's constant, Y_ETCH_KG_MOL unless given.  With surface_slowdown (the default) the
    model: R and the slowdown from SURFACE and the smooth ceiling (ceiling, V_MAX); without it
    Yamada's law alone on the chain average over R_NM, nothing taken from track data but the ranges.
    D_bridge_edge -1 or +1 puts D_bridge at the low or high edge of its band, with the model's R and
    slowdown refitted for it (D_BRIDGE_BAND); the chain alone keeps R_NM."""
    y_kg_mol = Y_ETCH_KG_MOL if y_kg_mol is None else y_kg_mol
    scale, surface = (1.0, SURFACE) if D_bridge_edge == 0 else D_BRIDGE_BAND[D_bridge_edge]

    def v(r_um, u_um, theta_rad):
        dose_Gy, LET_keV_um = dose_map(r_um, u_um, ion, E_MeV_u)
        f = 1.0 - np.exp(-dose_Gy * cut_rate_per_Gy(LET_keV_um, scale)[:, None])
        if not surface_slowdown:
            return V_b_um_h * np.exp(y_kg_mol * C_ETHER_MOL_KG * disc_average(f, r_um, R_NM))
        w = np.exp(-np.asarray(u_um, dtype=float) * np.cos(theta_rad) / surface["depth_um"])[:, None]
        fbar = w * disc_average(f, r_um, surface["R_surface_nm"]) + (1.0 - w) * disc_average(f, r_um, surface["R_nm"])
        return V_b_um_h * ceiling(np.exp(y_kg_mol * C_ETHER_MOL_KG * fbar))
    v.V_b_um_h = V_b_um_h
    return v
