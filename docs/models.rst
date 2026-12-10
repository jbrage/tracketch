The models
==========

``model`` chooses how the dose around the ion's path becomes an etch rate: the
bond-scission model (``"scission"``, the default) or the dose model
(``"dose"``).  Both take the same dose, Cucinotta's radial dose normalised at
every depth to SRIM's stopping power in CR-39, and both give the etch rate as a
multiple of the bulk rate *V_b*, taken to hold in any etch.


The bond-scission model
-----------------------

:mod:`tracketch.models.scission` turns the dose into an etch rate through the
radiation chemistry: dose, broken bonds, hydroxyl groups, etch rate.

1. **Bridges.**  A bridge between two polyallyl chains is
   carbonate-CH2CH2-ether-CH2CH2-carbonate, five bonds in series, so breaking
   any one cuts it: *f = 1 - exp(-D / D_bridge(L))*.  The characteristic doses
   of the three bonds come from infrared cross sections and rise with the
   local stopping power *L* as *L^0.28*.
2. **Chains.**  A polyallyl chain leaves the network only as a whole, so *f*
   is averaged over a disc of radius *R* = 5 nm, the size of one chain.
3. **Hydroxyl.**  Each cut bridge adds one hydroxyl group.
4. **Etch rate.**  Yamada's measured law, *ln(v / V_b) = y dC_OH*, between
   hydroxyl density and bulk etch rate.

The bond yields come from infrared measurements on irradiated CR-39 and the
etch rate from the measured relation between hydroxyl density and bulk etch
rate; nothing in this chain is fitted to tracks.

The model (``surface_slowdown=True``, the default) adds two things.  A smooth
ceiling: the rate follows Yamada's law up to about half of 75 *V_b* and bends
over into it, above the largest track etch rate Dörschel measured, 55.8 *V_b*
(12C 22.5 MeV).  And the surface slowdown: a longer chain mixed in near the
original surface (7.35 nm, its weight falling with depth over 3.76 um), with *R*
refitted to 5.68 nm; these three numbers are fitted to Dörschel's 2002 tracks
with the ceiling.  ``surface_slowdown=False`` is the chain alone, nothing taken
from tracks but the ranges of Li, B and C.  :ref:`surface-slowdown` shows how to
use it and what is known of its cause.


The dose model
--------------

:mod:`tracketch.models.dose`, as published (Radiat. Meas. 196 (2026) 107726),
maps the local dose straight onto the local etch rate, *v = V_b V(<D>)*, with
*<D>* the dose averaged over a disc of 5 nm, one polyallyl chain, the
bond-scission model's chain size.  The dose is the bond-scission model's,
with the same low-energy range correction of Li, B and C.

- **The curve.**  *log10(V / V_b)* is a monotonic PCHIP in *log10 <D>*
  through knots: zero at a quarter of the first knot and below (with zero slope
  there; protons above about 6 MeV etch at the bulk rate), then five knots
  evenly in *log <D>* from the smallest to the largest mean dose on the axis
  that the calibration tracks reach, the entrance of a 1.27 MeV proton and the
  Bragg peak of a 14.8 MeV carbon ion; above the last knot *V* is held.
- **Where it acts.**  *V* leaves *V_b* only within a few nanometres of the
  path, so the pit follows from the rate on the axis alone.  Where the delta
  rays reach beyond the disc, the mean is the dose at any one radial distance
  in it times a constant.  Near the end of range, where they do not, it falls
  with the stopping power, while the dose at a point near the path would rise
  again as the energy piles up there.
- **The surface slowdown.**  Deeper than about 4 um, Dörschel's track etch
  rates at one mean dose agree across Li, B and C; in the first micrometres all
  are slower.  The dose acts as
  *D (1 - (1 - k) exp(-s / d))*, *s* the depth below the original surface:
  *k* at the surface, relaxing to 1 over *d* (:ref:`surface-slowdown`).
- **The calibration.**  The knot
  values, *k* and *d* are fitted together to Dörschel's tracks at normal
  incidence (TASTRAK in 7.25 N NaOH at 70 °C), with
  :class:`~tracketch.track.Track` as the forward model for every observable.
  The score adds the mean squares of four parts: the 2003 walls (each point's
  distance from the model's wall in units of its errors, 0.3 um in *r* and
  0.6 um in *z*, and each profile's tip depth); the 2002 pit lengths before the
  end of range, in her errors; her 2002 track etch rates on the rising branch,
  *ln((V - 1) / (v_t / v_b - 1))* at an assumed 15 %; and the 14 peaks.  The
  fit varies the logarithms of the rises from knot to knot, so that *V(D)* is
  monotonic for any parameters.  Her tracks at 40 degrees are left for the
  test.
- **The band.**  The covariance of the seven numbers is a jackknife over the
  22 calibration groups (eight wall profiles, 14 beams of 2002).  The band
  moves them one sigma along each principal direction of the covariance, one
  at a time, the deviations of the pit added in quadrature.

``examples/plot_dose_model_curve.py`` draws V(D) with its band, and
``examples/plot_hydrogen_isotopes.py`` the pits of the hydrogen isotopes under
both models.


From etch rate to pit
---------------------

:class:`~tracketch.track.EtchedTrack` takes the model's etch rate *v* as a
function of the distance *u* along the ion's path and the radial distance
*rho* from it.  The angle of incidence *theta* only changes the boundary: the
etchant starts on a plane tilted by *theta* to the path.  The pit follows from
Fromm's revelation spheres:

- The etch rate is largest on the path, so the etchant runs fastest along it,
  and the arrival time there is a running minimum,
  *F(u) = min(T_0(u), F(u - du) + du / v(u))*, with *T_0(u)* the arrival of
  the plane wave, *u cos(theta) / V_b*.
- Outside a halo of some tens of nanometres the rate is the bulk rate *V_b*,
  so the pit is the envelope of the spheres of radius *V_b (t - F(u'))* about
  the path, cut by the etched surface.  At fixed *u* it is a circle about the
  path, and the depth, the opening and the cross-section are geometry on it.
- The halo, where the etchant spreads a little faster than through bulk, is
  left out; :class:`~tracketch.track.Track` computes the most it can move a
  wall and refuses a model where that exceeds 0.05 um.  A 2-D solve that
  resolves the halo agrees to 0.02 um.


.. _low-energy-stopping:

The stopping power at low energy
--------------------------------

Both models take the stopping power of CR-39 from SRIM's tables, the reference
set without a compound correction, with one change: for Li, B and C they lower
it at low energy, where the ion slows below about its Bragg peak.

The stopping power of CR-39 is not well mapped.  It has been measured for few
ions and energies (Räisänen et al., Radiat. Meas. 23 (1994) 749), and the
compound (Bragg) correction SRIM would need for it is not known.  SRIM's ranges
of Li, B and C fall short of those Dörschel et al. measured (Radiat. Meas. 35
(2002) 177) by about one length per ion, whatever the energy: on average 0.3 µm
for Li (1.4 %), 1.5 µm for B and 1.2 µm for C (5.6 % each).  No single compound
correction brings all three onto their ranges: B and C would want about −6 %,
Li −2 %, H and He none.

This project investigates the model of track formation, not the stopping power.
So the models make the smallest change that puts the ranges on Dörschel's:
below about the Bragg peak, SRIM's stopping power is multiplied by

.. math::

   s(E) = 1 - (1 - s_0)\, e^{-E/E_c}

with *E* the local energy per nucleon, *E_c* the ion's Bragg-peak energy in
CR-39 (0.228, 0.319 and 0.374 MeV/u for Li, B and C, not fitted) and *s_0*
0.936, 0.760 and 0.806, set so that the mean residual of each ion's ranges is
nil (``tracketch.models.scission.LOW_ENERGY``).  Above about
1 MeV/u the tables stand, so the entrance of a track is SRIM's and every track
of an ion is lengthened by about the same length, as her ranges are: carbon's
by 1.1 to 1.3 µm at 14.8 to 22.5 MeV.  H and He are on the tables to about 4 %
and are not changed.

Every Li, B and C result of the models rests on this correction.  The functions
of :mod:`tracketch.physics` return SRIM's values unchanged;
``tracketch.models.scission.energy_and_stopping`` and ``range_um`` apply it.
