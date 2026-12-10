Examples
========

The ``examples/`` directory contains runnable scripts that demonstrate the main
features of tracketch.  The plotting scripts draw with matplotlib, which the
``examples`` extra installs (``pip install -e ".[examples]"``).  Each section
below shows what the script does, its figure and its code.


Minimal working example
-----------------------

One ion, energy, angle and etch: the pit under the bond-scission model, the dose
model and the bond-scission model without its surface slowdown, and the
uncertainty band of its depth.

.. literalinclude:: ../examples/MWE.py
   :language: python
   :start-after: # %%


The etched track at any angle
-----------------------------

The opening and the pit of a 4 MeV alpha particle at 40 degrees under each
model, with the bond-scission model's uncertainty band.

.. image:: _static/examples/plot_etched_track.png
   :width: 100%

.. literalinclude:: ../examples/plot_etched_track.py
   :language: python
   :start-after: # %%


The surface slowdown
--------------------

How the two models' surface slowdowns fade with depth, and what the
bond-scission model's does to the etch rate on the axis and to the pit length
of 7Li 7.99 MeV and 12C 19.2 MeV, with ``surface_slowdown`` on and off
(:ref:`surface-slowdown`):

.. image:: _static/examples/plot_surface_slowdown.png
   :width: 100%

.. literalinclude:: ../examples/plot_surface_slowdown.py
   :language: python
   :start-after: # %%


The dose model's etch-rate curve
--------------------------------

The dose model's calibrated *V* with its band, deep and at the surface, and the
mean doses on the axis at which the pits of five of its calibration beams are
set:

.. image:: _static/examples/plot_dose_model_curve.png
   :width: 70%

.. literalinclude:: ../examples/plot_dose_model_curve.py
   :language: python
   :start-after: # %%


Hydrogen isotopes -- proton, deuteron, triton
----------------------------------------------

tracketch fully supports all three hydrogen isotopes (``"1H"``, ``"2H"``,
``"3H"``) as particle names.  The physics is correct for each isotope:

* **LET** is identical at the same kinetic energy per nucleon (MeV/u) -- it
  depends only on charge and velocity, not on mass number.
* **CSDA range** scales linearly with mass number *A*, because a heavier
  isotope carries more momentum at the same MeV/u.
* **Total kinetic energy** (MeV) = energy per nucleon x *A*.

The example below computes the opening and the depth of the pits of proton,
deuteron and triton across a range of energies, under both models,
illustrating the range difference at the same MeV/u:

.. image:: _static/examples/plot_hydrogen_isotopes.png
   :width: 80%

.. literalinclude:: ../examples/plot_hydrogen_isotopes.py
   :language: python
   :start-after: # %%


Radial dose distributions
-------------------------

The radial dose distribution (RDD) describes how dose falls off with distance
from the ion path.  tracketch wraps the Cucinotta model from libamtrack and
scales it to the target material.

.. image:: _static/examples/plot_RDD.png
   :width: 70%

.. literalinclude:: ../examples/plot_RDD.py
   :language: python
   :start-after: # %%


LET and CSDA range
------------------

Linear energy transfer (LET) and CSDA range can be queried from SRIM tables
or from libamtrack.  The plot includes hydrogen isotopes to illustrate that
LET curves for ``1H``, ``2H``, and ``3H`` coincide while CSDA ranges differ
by a factor of *A*.

.. image:: _static/examples/plot_LET_CSDA.png
   :width: 80%

.. literalinclude:: ../examples/plot_LET_CSDA.py
   :language: python
   :start-after: # %%
