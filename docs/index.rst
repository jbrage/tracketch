tracketch
=========

A Python toolkit for predicting etched ion tracks in CR-39 nuclear track
detectors: the pit an ion leaves after etching, at any angle of incidence, with
one of two models for the etch rate around its path.  The default, the bond-scission
model, goes from dose through broken bonds and hydroxyl groups to the etch
rate; the dose model maps the dose straight onto the etch rate, as published in
the article
`A unified model for etched-track formation in CR-39 detectors using amorphous
track structure theory
<https://www.sciencedirect.com/science/article/pii/S135044872600123X>`_
by Jeppe Brage Christensen.

.. note::

   **tracketch** runs on Linux (x86_64) and Windows (x64), with Python 3.10 to
   3.13, and should run on macOS on Apple silicon as well (not yet tested); see
   :doc:`installation`.


.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   usage
   models
   examples

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
