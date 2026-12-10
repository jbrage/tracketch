"""
The etch-rate models: what makes the etchant move faster along an ion's track than through
undamaged material.

``"scission"`` (the default)
    the bond-scission model: dose -> broken bonds -> hydroxyl groups -> etch rate; see
    `tracketch.models.scission`.
``"dose"``
    the dose model: the local dose maps straight onto the etch rate through a calibrated curve,
    as published in Radiat. Meas. 196 (2026) 107726; see `tracketch.models.dose`.
"""

MODELS = ("scission", "dose")
