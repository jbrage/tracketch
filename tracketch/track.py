"""
The etched track of one ion, at any angle of incidence.

    from tracketch import EtchedTrack
    tr = EtchedTrack("4He", 4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=1.0)
    tr.depth_um, tr.mouth_minor_um, tr.mouth_major_um            # the pit
    tr.outline, tr.section                                       # its shape, for plotting

The model gives the etch rate v as a function of the distance u along the track and the radial
distance ρ from it.  The angle only changes the boundary: the etchant starts on a plane tilted by
θ to the track.  With x the depth below the original surface, y along the surface in the plane of
incidence (from the entry point, positive in the direction of travel) and z across it,

    u = x cos θ + y sin θ,     w = y cos θ − x sin θ,     ρ = √(w² + z²)

The pit follows from Fromm's revelation spheres with the model's rate on the axis:

- The rate is largest on the axis, so the fastest way along the track is the axis itself, and the
  arrival time there is a running minimum, F(u) = min(T_0(u), F(u − du) + du / v(u)), with
  T_0(u) = max(u, 0) cos θ / V_b the plane wave's arrival at the axis.
- Outside a halo of some tens of nanometres the rate is V_b, so the pit is the envelope of the
  spheres of radius V_b (t − F(u')) about the axis, cut by the etched surface x = V_b t.  At fixed
  u it is a circle of radius ρ_c(u) about the axis, and every observable is geometry on it.
- What it leaves out is the halo, where v exceeds V_b and the etchant spreads a little faster than
  through bulk; Track computes the most that can move a wall (halo_um) and refuses a model where
  it exceeds HALO_TOL_UM.  A 2D wavefront solve that resolves the halo agrees to 0.02 um.
"""

import numpy as np
from numba import njit

from tracketch.models import MODELS, dose, scission

RHO_HALO_UM = 0.1                   # um: the halo is inside it
HALO_TOL_UM = 0.05                  # um: the most the halo may move a wall
MOUTH_MIN_UM = 0.01                 # um: a narrower mouth is the surface touching the pit, no mouth
DU_UM = 0.05                        # um, the step along the track: 0.02 and 0.1 give the same pits to 0.002 um
U_MIN_UM = -1.0                     # um: behind the entry, all of it above the etched surface
R_MIN_UM, N_LOG = scission.RDD_CUT_UM, 210  # um: the radial grid starts at the RDD's inner cut-off, log-spaced
                                           # to RHO_HALO_UM (the disc average needs it), then coarse to 30 um


@njit(cache=True)
def _envelope(u_um, R_um):
    """max over j of R_j² − (u_i − u_j)², the sphere of radius R_j about u_j at u_i; −1 where no
    sphere reaches.  A loop over each sphere's own window, so memory stays O(len(u))."""
    out = np.full(u_um.size, -1.0)
    for j in range(u_um.size):
        if R_um[j] <= 0.0:
            continue
        lo = np.searchsorted(u_um, u_um[j] - R_um[j])
        hi = np.searchsorted(u_um, u_um[j] + R_um[j], side="right")
        for i in range(lo, hi):
            d2_um2 = R_um[j] * R_um[j] - (u_um[i] - u_um[j]) ** 2
            if d2_um2 > out[i]:
                out[i] = d2_um2
    return out


class Track:
    """The arrival time F(u) on the axis of one track, and its readouts at any etch time.

    Parameters
    ----------
    speed : callable
        A speed map ``speed(r_um, u_um, theta_rad) -> v(u, r)`` for ``u_um >= 0``, carrying its bulk etch
        rate as ``speed.V_b_um_h`` (``tracketch.models.scission.speed``).
    theta_deg : float
        The angle to the surface normal.
    u_max_um : float
        The grid along the track (um): past the range by the bulk etch of the longest time.
    delay_h : float
        The core starts this late (h).
    du_um : float
        The step along the track (um).
    """

    def __init__(self, speed, theta_deg, u_max_um, delay_h=0.0, du_um=DU_UM):
        if not 0.0 <= theta_deg < 90.0:
            raise ValueError(f"the angle to the surface normal must be from 0 to below 90 degrees, not {theta_deg:g}")
        self.theta_rad, self.V_b_um_h = np.radians(theta_deg), speed.V_b_um_h
        self.c, self.s = np.cos(self.theta_rad), np.sin(self.theta_rad)
        self.du_um = du_um
        self.u_um = np.concatenate([np.arange(round(U_MIN_UM / du_um), 0) * du_um, np.arange(0.0, u_max_um + du_um, du_um)])
        inside = self.u_um >= 0.0
        r_um = np.concatenate([np.logspace(np.log10(R_MIN_UM), np.log10(RHO_HALO_UM), N_LOG, endpoint=False),
                               np.logspace(np.log10(RHO_HALO_UM), np.log10(30.0), 25)])
        v_um_h = speed(r_um, self.u_um[inside], self.theta_rad)
        self.halo_um = self.V_b_um_h * float(np.trapezoid(1.0 / self.V_b_um_h - 1.0 / v_um_h, r_um, axis=1).max())
        if self.halo_um > HALO_TOL_UM:
            raise ValueError(f"the halo moves a wall by up to {self.halo_um:.3f} um, more than {HALO_TOL_UM} um")
        self.v_um_h = np.full(self.u_um.size, self.V_b_um_h)
        self.v_um_h[inside] = v_um_h[:, 0]
        T0_h = np.maximum(delay_h, np.maximum(self.u_um, 0.0) * self.c / self.V_b_um_h)
        cum_h = np.concatenate([[0.0], np.cumsum(du_um * 0.5 * (1.0 / self.v_um_h[:-1] + 1.0 / self.v_um_h[1:]))])
        lead_h = np.minimum.accumulate(T0_h - cum_h)
        self.F_h = cum_h + lead_h
        # where the plane, not the axis, brings the etchant (F = T0): the sphere about such a point
        # never reaches below the etched surface, which it touches from above at most
        self.plane = T0_h - cum_h <= lead_h

    def radius(self, t_h):
        """ρ_c(u), the pit's radius about the axis at time t, on the u grid; NaN where the etchant
        has not arrived: the envelope of the spheres of radius V_b (t − F(u')) about the axis,
        those about the points the plane reaches first left out."""
        d2_um2 = _envelope(self.u_um, np.where(self.plane, -1.0, self.V_b_um_h * (t_h - self.F_h)))
        rc_um = np.full(self.u_um.size, np.nan)
        rc_um[d2_um2 >= 0.0] = np.sqrt(d2_um2[d2_um2 >= 0.0])
        return rc_um

    def profile(self, t_h):
        """(u, ρ_c) along the pit, closed at the front: the axial point where F = t is added, so
        the tip of an unfinished track is not cut at the last grid row.  Refuses a time at which
        the etchant has come along the axis to the end of the grid, where the pit would be cut;
        the plane may run past it."""
        if self.F_h[-1] <= t_h and not self.plane[-1]:
            raise ValueError(f"the etchant reaches the end of the grid, u = {self.u_um[-1]:.1f} um, before "
                             f"{t_h:g} h; make u_max_um longer")
        rc_um = self.radius(t_h)
        ok = np.flatnonzero(np.isfinite(rc_um))
        if ok.size == 0:                             # the etchant has not reached the track yet
            return np.array([]), np.array([])
        u_um, rc_um = self.u_um[ok], rc_um[ok]
        last = ok[-1]
        if last + 1 < self.u_um.size and self.F_h[last + 1] > t_h:
            F0_h, F1_h = self.F_h[last], self.F_h[last + 1]
            u_um = np.append(u_um, self.u_um[last] + self.du_um * (t_h - F0_h) / (F1_h - F0_h))
            rc_um = np.append(rc_um, 0.0)
        return u_um, rc_um

    def section(self, t_h, dy_um=0.05, dx_um=0.01):
        """The pit in the plane of incidence below the etched surface, on vertical lines every dy_um:
        y_um, and the top_um and the bottom_um of the pit on each line as depths below the etched
        surface (top_um 0 where the pit is open, NaN outside the pit)."""
        u_um, rc_um = self.profile(t_h)
        h_um = self.V_b_um_h * t_h
        xw_um = np.concatenate([u_um * self.c - rc_um * self.s, u_um * self.c + rc_um * self.s])  # the two walls
        yw_um = np.concatenate([u_um * self.s + rc_um * self.c, u_um * self.s - rc_um * self.c])
        below = xw_um > h_um
        if not below.any():
            return dict(y_um=np.array([]), top_um=np.array([]), bottom_um=np.array([]))
        y_um = np.arange(yw_um[below].min(), yw_um[below].max() + dy_um, dy_um)
        x_um = np.arange(h_um, xw_um[below].max() + 2 * dx_um, dx_um)
        top_um, bottom_um = np.full(y_um.size, np.nan), np.full(y_um.size, np.nan)
        for i, yy_um in enumerate(y_um):
            R_um = np.interp(x_um * self.c + yy_um * self.s, u_um, rc_um, left=-1.0, right=-1.0)
            inside = np.flatnonzero(((yy_um * self.c - x_um * self.s) ** 2 < R_um ** 2) & (R_um >= 0.0))
            if inside.size:
                top_um[i], bottom_um[i] = x_um[inside[0]] - h_um, x_um[inside[-1]] - h_um
        return dict(y_um=y_um, top_um=top_um, bottom_um=bottom_um)

    def mouth(self, t_h, n=4001):
        """The outline of the mouth on the etched surface x = V_b t, z >= 0: (y_um, z_um), its ends y_L_um and y_R_um,
        and the axes d_min_um and d_max_um."""
        u_um, rc_um = self.profile(t_h)
        h_um = self.V_b_um_h * t_h
        none = dict(y_um=np.array([]), z_um=np.array([]), y_L_um=np.nan, y_R_um=np.nan, d_min_um=0.0, d_max_um=0.0)
        if u_um.size == 0:
            return none
        if self.s < 1e-9:                             # normal incidence: a circle of radius ρ_c(h)
            R_um = float(np.interp(h_um, u_um, rc_um))
            y_um = np.linspace(-R_um, R_um, n)
            return dict(y_um=y_um, z_um=np.sqrt(np.maximum(R_um ** 2 - y_um ** 2, 0.0)), y_L_um=-R_um, y_R_um=R_um, d_min_um=2 * R_um, d_max_um=2 * R_um)
        # the pit's u range, and where the surface can cut the pit at all, |y cos θ − h sin θ| ≤ max ρ_c:
        # sampled there only, so that the resolution does not depend on θ
        rho_um = float(np.max(rc_um))
        y_um = np.linspace(max((u_um[0] - h_um * self.c) / self.s, (h_um * self.s - rho_um) / self.c),
                           min((u_um[-1] - h_um * self.c) / self.s, (h_um * self.s + rho_um) / self.c), n)
        uu_um = h_um * self.c + y_um * self.s
        ww_um = y_um * self.c - h_um * self.s
        R_um = np.interp(uu_um, u_um, rc_um, left=np.nan, right=np.nan)
        z2_um2 = R_um ** 2 - ww_um ** 2
        ok = np.flatnonzero(np.nan_to_num(z2_um2, nan=-1.0) >= 0.0)
        if ok.size == 0:
            return none
        i0, i1 = ok[0], ok[-1]
        # the ends, where z^2 crosses zero between grid points
        end = lambda a, b: y_um[a] + (y_um[b] - y_um[a]) * (0.0 - z2_um2[a]) / (z2_um2[b] - z2_um2[a])
        y_L_um = end(i0 - 1, i0) if i0 > 0 and np.isfinite(z2_um2[i0 - 1]) else y_um[i0]
        y_R_um = end(i1, i1 + 1) if i1 + 1 < n and np.isfinite(z2_um2[i1 + 1]) else y_um[i1]
        yy_um = np.concatenate([[y_L_um], y_um[i0:i1 + 1], [y_R_um]])
        zz_um = np.concatenate([[0.0], np.sqrt(np.maximum(z2_um2[i0:i1 + 1], 0.0)), [0.0]])
        if 2 * zz_um.max() < MOUTH_MIN_UM:           # the surface only touches the pit
            return none
        return dict(y_um=yy_um, z_um=zz_um, y_L_um=y_L_um, y_R_um=y_R_um, d_min_um=2 * zz_um.max(), d_max_um=y_R_um - y_L_um)

    def tip_depth(self, t_h):
        """The deepest point of the pit below the etched surface, along the normal: the lower
        wall of the circle about the axis, u cos θ + ρ_c sin θ, at its deepest."""
        u_um, rc_um = self.profile(t_h)
        return max(float(np.max(u_um * self.c + rc_um * self.s)) - self.V_b_um_h * t_h, 0.0) if u_um.size else 0.0


def quadrature(value, *pairs):
    """The band of a value from uncertain inputs taken one at a time: for each input, the pair of
    values with it one sigma lower and one sigma higher.  Over the inputs, the deviations above the
    value are added in quadrature, and those below; (lower, upper), elementwise on arrays."""
    value = np.asarray(value, dtype=float)
    up = sum(np.maximum(np.maximum(a, b) - value, 0.0) ** 2 for a, b in pairs)
    down = sum(np.maximum(value - np.minimum(a, b), 0.0) ** 2 for a, b in pairs)
    return (value - np.sqrt(down))[()], (value + np.sqrt(up))[()]


def quadrature_curve(curve, *pairs):
    """The band of a closed curve (x, y), as quadrature does for a value: each point moved towards
    the points of the smaller (lower) or the larger (upper) curve of each pair, those with one
    input one sigma off, that lie at the same fraction of their length, by the quadrature sum of
    those moves over the inputs.  (lower, upper), each (x, y)."""
    P = np.column_stack(curve)
    s = _arc(P)
    pairs = [sorted(pair, key=_area) for pair in pairs]
    band = []
    for side in (0, 1):
        moves = [_at(np.column_stack(pair[side]), s) - P for pair in pairs if len(pair[side][0]) > 1]
        if len(P) < 2 or not moves:
            band.append(curve)
            continue
        total = sum(moves)
        size = np.sqrt(sum((m ** 2).sum(axis=1) for m in moves))
        norm = np.hypot(total[:, 0], total[:, 1])
        Q = P + total * np.divide(size, norm, out=np.zeros_like(norm), where=norm > 0)[:, None]
        band.append((Q[:, 0], Q[:, 1]))
    return tuple(band)


def _area(curve):
    """The area enclosed by the closed polyline (x, y)."""
    x, y = (np.asarray(c, dtype=float) for c in curve)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _arc(P):
    """The fraction of the length of the polyline P at each of its points."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    return d / d[-1] if d[-1] > 0 else d


def _at(Q, s):
    """The points of the polyline Q at the fractions s of its length."""
    d = _arc(Q)
    return np.column_stack([np.interp(s, d, Q[:, 0]), np.interp(s, d, Q[:, 1])])


def _pit(track, t_h):
    """What EtchedTrack reports of the pit of a Track at time t, and its section as a closed curve."""
    mouth = track.mouth(t_h)
    section = track.section(t_h)
    pit = np.isfinite(section["bottom_um"])
    y_um = section["y_um"][pit]
    return dict(depth_um=track.tip_depth(t_h), mouth_minor_um=mouth["d_min_um"], mouth_major_um=mouth["d_max_um"],
                outline=(np.concatenate([mouth["y_um"], mouth["y_um"][::-1]]), np.concatenate([mouth["z_um"], -mouth["z_um"][::-1]])),
                section=section,
                section_curve=(np.concatenate([y_um, y_um[::-1]]), np.concatenate([section["bottom_um"][pit], section["top_um"][pit][::-1]])))


class EtchedTrack:
    """The etched track of one ion.

    Parameters
    ----------
    ion : str
        ``"<A><symbol>"``, one of ``tracketch.SRIM_PARTICLES``.
    E_MeV : float
        Kinetic energy at the surface, MeV for the whole ion.
    V_b_um_h : float
        Bulk etch rate of the etch, um/h (Dörschel's 7.25 N NaOH at 70 C: 1.73).
    angle_deg : float
        Angle of incidence to the surface normal.
    t_h : float
        Etch time, h.
    model : str
        The etch-rate model, one of ``tracketch.models.MODELS``: ``"scission"`` (the default),
        the bond-scission model (``tracketch.models.scission``), or ``"dose"``, the dose model as
        published (``tracketch.models.dose``), recalibrated with a surface slowdown of its own.
    surface_slowdown : bool
        For the bond-scission model: the model as adopted (``tracketch.models.scission``), the
        ceiling and the slower etching of the first micrometres below the original surface, fitted
        to Dörschel's 2002 tracks; False gives the chain alone, nothing taken from tracks but the
        ranges.  The dose model always etches with its slowdown.
    uncertainty : bool
        Also work out the band of the pit, ``lower`` and ``upper``: the pit with each uncertain
        input one sigma lower and higher, one at a time, the deviations added in quadrature
        (``quadrature``, ``quadrature_curve``).  The inputs: ``V_b_um_h`` (± ``V_b_err_um_h``),
        which only rescales the time; for the bond-scission model Yamada's constant y
        (± ``scission.Y_ERR_KG_MOL``), its fitted numbers held, and D_bridge at the edges of its band, every bond
        dose scaled by ``scission.D_BRIDGE_SCALE``, R and the surface slowdown refitted for each
        (``scission.D_BRIDGE_BAND``), four more Tracks; for the dose model its seven calibrated
        numbers one sigma along each principal direction of their covariance (``dose.BAND``),
        fourteen more Tracks on the same dose map.
    V_b_err_um_h : float
        The uncertainty of ``V_b_um_h``, um/h, for ``uncertainty`` (Dörschel's:
        ``tracketch.ETCHES["Doerschel"]["V_b_err_um_h"]``).

    Attributes
    ----------
    removed_um : float
        The bulk layer etched away, ``V_b_um_h t_h``.
    depth_um : float
        The deepest point of the pit below the etched surface.
    mouth_minor_um, mouth_major_um : float
        The axes of the opening on the etched surface.
    outline : tuple of ndarray
        ``(y, z)`` of the opening, y along the surface in the plane of incidence, positive in
        the direction of travel, from the entry point.
    section : dict
        The pit in the plane of incidence: ``y_um``, and its ``top_um`` and ``bottom_um`` below
        the etched surface along each vertical line (top_um 0 where it is open).
    lower, upper : dict
        With ``uncertainty``: the edges of the band, each with ``depth_um``, ``mouth_minor_um``,
        ``mouth_major_um`` and ``outline`` as above, and ``section`` as a closed curve
        ``(y, depth below the etched surface)``.  None otherwise.
    track : Track
        The Track behind it all.
    """

    def __init__(self, ion, E_MeV, V_b_um_h, angle_deg=0.0, t_h=1.0, model="scission",
                 surface_slowdown=True, uncertainty=False, V_b_err_um_h=0.0):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; one of {MODELS}")
        self.ion, self.E_MeV, self.V_b_um_h, self.angle_deg, self.t_h = ion, E_MeV, V_b_um_h, angle_deg, t_h
        self.model, self.surface_slowdown = model, surface_slowdown
        E_MeV_u = E_MeV / int("".join(ch for ch in ion if ch.isdigit()))
        if model == "scission":
            speed, range_um = scission.speed(ion, E_MeV_u, V_b_um_h, surface_slowdown), scission.range_um(ion, E_MeV_u)
        else:
            speed, range_um = dose.speed(ion, E_MeV_u, V_b_um_h), dose.range_um(ion, E_MeV_u)
        t_end_h = t_h * (V_b_um_h + V_b_err_um_h) / V_b_um_h          # the band's longest time
        full_um = range_um + (V_b_um_h + V_b_err_um_h) * t_h + 2.0     # beyond it the front never reaches

        def track(speed):
            """A Track long enough that the etchant stays on it until t_end: up to 100 um of the
            range first, longer only for a track that needs it."""
            u_max_um = min(range_um, 100.0) + (V_b_um_h + V_b_err_um_h) * t_h + 2.0
            while True:
                tr = Track(speed, angle_deg, u_max_um)
                if tr.F_h[-1] > t_end_h or u_max_um >= full_um:
                    return tr
                u_max_um = min(2.0 * u_max_um, full_um)

        self.track = track(speed)
        self.removed_um = V_b_um_h * t_h
        pit = _pit(self.track, t_h)
        self.depth_um, self.mouth_minor_um, self.mouth_major_um = pit["depth_um"], pit["mouth_minor_um"], pit["mouth_major_um"]
        self.outline, self.section = pit["outline"], pit["section"]
        self.lower = self.upper = None
        if uncertainty:
            if model == "scission":
                pairs = [[_pit(track(scission.speed(ion, E_MeV_u, V_b_um_h, surface_slowdown, y_kg_mol=scission.Y_ETCH_KG_MOL + k * scission.Y_ERR_KG_MOL)),
                               t_h) for k in (-1, 1)],
                         [_pit(track(scission.speed(ion, E_MeV_u, V_b_um_h, surface_slowdown, D_bridge_edge=k)), t_h)
                          for k in (-1, 1)]]
            else:                                    # one sigma along each principal direction of the covariance
                pairs = [[_pit(track(speed.moved(dose.PARAMS + k * move)), t_h) for k in (-1, 1)] for move in dose.BAND]
            pairs.append([_pit(self.track, t_h * (V_b_um_h + k * V_b_err_um_h) / V_b_um_h) for k in (-1, 1)])   # V_b rescales the time
            self.lower, self.upper = {}, {}
            for name in ("depth_um", "mouth_minor_um", "mouth_major_um"):
                self.lower[name], self.upper[name] = quadrature(pit[name], *[(a[name], b[name]) for a, b in pairs])
            for name, key in (("outline", "outline"), ("section", "section_curve")):
                self.lower[name], self.upper[name] = quadrature_curve(pit[key], *[(a[key], b[key]) for a, b in pairs])

    def __repr__(self):
        def value(name):
            v = getattr(self, name)
            return f"{v:.2f}" if self.lower is None else f"{v:.2f} ({self.lower[name]:.2f} to {self.upper[name]:.2f})"

        return (f"EtchedTrack({self.ion} {self.E_MeV:g} MeV at {self.angle_deg:g} deg, V_b {self.V_b_um_h:g} um/h, "
                f"{self.t_h:.2f} h, {self.model}"
                f"{' without surface slowdown' if self.model == 'scission' and not self.surface_slowdown else ''}): "
                f"pit {value('depth_um')} um deep, opening {value('mouth_minor_um')} x {value('mouth_major_um')} um")
