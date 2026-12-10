Usage
=====

The etched track
----------------

.. code-block:: python

   from tracketch import EtchedTrack

   # a 4 MeV alpha particle entering TASTRAK at 40 degrees to the normal, etched
   # for 2 h in 7.25 N NaOH at 70 C (bulk etch rate 1.73 um/h)
   tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0)
   print(tr)
   # EtchedTrack(4He 4 MeV at 40 deg, V_b 1.73 um/h, 2.00 h, scission): pit 2.80 um deep, opening 3.26 x 4.88 um

The energy is the ion's whole kinetic energy at the surface, in MeV.  The bulk
etch rate ``V_b`` has no default, because it depends on the etch.
``tracketch.ETCHES`` holds the two etches of the measured data: Dörschel's in
Dresden (``V_b_um_h`` 1.73) and the PSI protocol (4.59 for ``t_min`` 170).  The
track holds the depth of the pit below the etched surface (``depth_um``), the axes
of its opening (``mouth_minor_um``, ``mouth_major_um``), the outline of the
opening (``outline``) and the pit in the plane of incidence (``section``); see
:class:`~tracketch.track.EtchedTrack`.  See :doc:`examples` for more.


Choosing the model
------------------

``model`` chooses how the dose around the ion's path becomes an etch rate:
``"scission"``, the bond-scission model (the default), or ``"dose"``, the dose
model as published; :doc:`models` describes both.  ``surface_slowdown=False``
runs the bond-scission model without its ceiling and surface slowdown, nothing
taken from tracks but the ranges of Li, B and C.

.. code-block:: python

   from tracketch import EtchedTrack

   EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, surface_slowdown=False)
   EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0, model="dose")


.. _surface-slowdown:

The surface slowdown
--------------------

In the first micrometres below the original surface a track etches more slowly
than deeper down.  Dörschel et al. measured it for Li, B and C (Radiat. Meas. 35
(2002) 177 and 183), more strongly for B and C, and both models carry it:

- **The bond-scission model**, on by default (``surface_slowdown=True``).  Near
  the surface it averages the cut bridges over a larger disc, *R_s* = 7.35 nm,
  than deeper down, *R* = 5.68 nm, mixing the two with the weight
  *w = exp(-s / lambda)* on the larger disc, where *s* is the depth below the
  original surface (*u cos(theta)* along a track at the angle *theta*) and
  *lambda* = 3.76 um.  The three numbers are fitted to Dörschel's 2002 track
  lengths, track etch rates and peaks, and are kept in
  ``tracketch.models.scission.SURFACE``.  ``surface_slowdown=False`` turns it
  off, and the ceiling with it: the chain alone on *R* = 5 nm, nothing taken
  from tracks but the ranges of Li, B and C.
- **The dose model**, always on; ``surface_slowdown`` does not apply to it.
  The dose acts as *D (1 - (1 - k) exp(-s / d))*, with *k* = 0.44 and
  *d* = 8.1 um calibrated together with its curve
  (``tracketch.models.dose.SURFACE``).

.. code-block:: python

   from tracketch import EtchedTrack
   from tracketch.models import scission

   scission.SURFACE
   # {'R_nm': 5.68, 'R_surface_nm': 7.35, 'depth_um': 3.76}
   EtchedTrack("12C", E_MeV=19.2, V_b_um_h=1.73, t_h=0.5).depth_um                          # 6.09
   EtchedTrack("12C", E_MeV=19.2, V_b_um_h=1.73, t_h=0.5, surface_slowdown=False).depth_um  # 21.31

With the slowdown the 19.2 MeV carbon pit is 6.1 um deep after half an hour,
as Dörschel measured; without it the tip has nearly reached the end of the
range.  The uncertainty band holds the three numbers for *y* and *V_b* and
refits them at each edge of *D_bridge* (``scission.D_BRIDGE_BAND``).
``examples/plot_surface_slowdown.py`` draws both slowdowns against depth, and
the etch rate on the axis and the pit lengths of two of her beams with and
without it.

Its cause is open, and the model's form for it is empirical.  Candidates are a
surface layer that cured differently, the oxygen in the detector during an
irradiation in vacuum, and a delayed start of the track etching, the etch
induction time: Rana (Nucl. Instrum. Meth. B 266 (2008) 271) measured 6 min
for fission fragments, 46 min for 5.2 MeV alpha particles and 96 min for
5.9 MeV antiprotons in CR-39 (6 N NaOH, 70 °C) and explains them by a cap of
chemically modified material at the top of each latent track, which etches no
faster than the bulk.  A delay acts on the time, the slowdown on the depth.
Dörschel's lengths exclude a delay longer than about 0.3 h for Li, B and C, and
a delay alone misses her track etch rates near the surface, which the slowdown
follows; :class:`~tracketch.track.Track` takes a delay (``delay_h``) to try
one.  Nor does the slowdown fit every series: with it, both models make the
openings of her 2003 series of 7Li at 9.90 MeV 10 to 20 % small, which the
dose model without one did not.


The uncertainty band
--------------------

``uncertainty=True`` also works out the band of the pit, ``lower`` and
``upper``: the pit with each uncertain input one sigma lower and higher, one
at a time, the deviations added in quadrature.  The inputs are ``V_b``
(± ``V_b_err``), and for the bond-scission model Yamada's constant ``y``
(5.98 ± 0.45 kg/mol) and the bridge's characteristic dose ``D_bridge``, every
bond's dose scaled by the factor that takes ``D_ether`` half-way to each end of
its range (× 0.78 and 1.14); for the dose model its seven calibrated numbers,
one sigma along each principal direction of their covariance.  Each edge is a
dict with the depth, the mouth axes, the outline and the section as a closed
curve.  For the bond-scission model it takes about five times as long; with
the surface slowdown its three fitted numbers are held for ``y`` and ``V_b`` and
refitted at each edge of ``D_bridge``.

.. code-block:: python

   from tracketch import ETCHES, EtchedTrack

   tr = EtchedTrack("4He", E_MeV=4.0, V_b_um_h=1.73, angle_deg=40.0, t_h=2.0,
                    uncertainty=True, V_b_err_um_h=ETCHES["Doerschel"]["V_b_err_um_h"])
   print(tr)
   # EtchedTrack(4He 4 MeV at 40 deg, V_b 1.73 um/h, 2.00 h, scission): pit 2.80 (2.31 to 3.36) um deep, opening 3.26 (3.03 to 3.48) x 4.88 (4.63 to 5.12) um


Particles
---------

Particle names follow the ``"<A><symbol>"`` convention, where *A* is the mass
number and *symbol* is the element symbol -- for example ``"12C"``, ``"1H"``,
``"4He"``.

:class:`~tracketch.track.EtchedTrack` takes the ten particles with SRIM
stopping-power tables:

.. code-block:: python

   import tracketch
   print(tracketch.SRIM_PARTICLES)
   # ('1H', '2H', '3H', '4He', '7Li', '9Be', '11B', '12C', '14N', '16O')

For Li, B and C both models lower SRIM's stopping power at low energy
(:ref:`low-energy-stopping`).

.. note::

   All three hydrogen isotopes are supported: ``"1H"`` (proton), ``"2H"``
   (deuteron), ``"3H"`` (triton).  The CSDA range scales linearly with mass
   number *A*; LET at the same MeV/u is identical across isotopes.

:class:`~tracketch.track.EtchedTrack` is for CR-39.
