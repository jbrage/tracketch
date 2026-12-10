"""tracketch -- simulation of ion tracks in CR-39 nuclear track detectors."""

__version__ = "2.0.0"

from tracketch.physics import (
    convert_MeV_to_MeV_u,
    convert_MeV_u_to_MeV,
    get_CSDA_um,
    get_LET_keV_um,
    get_RDD_Gy,
)
from tracketch.track import EtchedTrack
from tracketch.utils import load_config

#: The ions with SRIM stopping-power data files, the ones EtchedTrack takes.
SRIM_PARTICLES: tuple[str, ...] = (
    "1H",
    "2H",
    "3H",
    "4He",
    "7Li",
    "9Be",
    "11B",
    "12C",
    "14N",
    "16O",
)

#: Two etches by name ("Doerschel", "PSI"): detector, etchant, bulk etch rate ``V_b_um_h`` and,
#: for a fixed protocol, its time ``t_min`` (tracketch/config/cfg_material_data.yaml).
ETCHES: dict = load_config("cfg_material_data.yaml")["etches"]

__all__ = [
    "ETCHES",
    "EtchedTrack",
    "SRIM_PARTICLES",
    "__version__",
    "convert_MeV_to_MeV_u",
    "convert_MeV_u_to_MeV",
    "get_CSDA_um",
    "get_LET_keV_um",
    "get_RDD_Gy",
]
