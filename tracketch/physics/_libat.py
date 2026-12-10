"""libamtrack through ctypes: the ten functions and two enums tracketch calls.

The ``pyamtrack`` wheels carry libamtrack itself as a shared library inside the
package: ``amtrack.dll`` on Windows, with ``gsl.dll`` and ``gslcblas.dll`` beside it,
``libamtrack.so`` on Linux, which finds GSL in ``pyamtrack.libs`` through its RPATH,
and ``libamtrack.dylib`` on macOS, which finds it in ``.dylibs`` through
``@loader_path``.  This module loads that library by its full path.  It does not
import ``pyamtrack``, whose ``__init__`` prepends to ``PATH`` and loads compiled
modules that need ``MSVCP140.dll`` on Windows.

The functions keep the keywords and conventions of ``pyamtrack.libAT``, the CFFI
wrapper of pyamtrack <= 0.14.0 (Linux only) that tracketch used before: names are
``str``, arrays are lists or numpy arrays, and results are written in place into the
output list the caller passes.  C ``long`` is 32 bits on Windows and 64 on Linux and
macOS, and the arrays of particle numbers follow it.

ctypes cannot check the prototypes below against the library, so the module accepts
only the pyamtrack release they were checked against, ``PYAMTRACK_VERSION``.  Before
moving the pin, compare them with that release's libamtrack headers and run
``tests/libamtrack/test_libat.py``, which checks every function against values from
the original wrapper.
"""

import ctypes
import importlib.metadata
import importlib.util
import os
import sys
from ctypes import POINTER, c_char_p, c_double, c_int, c_long
from enum import Enum

import numpy as np

PYAMTRACK_VERSION = "0.14.1a11"

try:
    _found = importlib.metadata.version("pyamtrack")
except importlib.metadata.PackageNotFoundError:
    _found = "none"
if _found != PYAMTRACK_VERSION:
    raise ImportError(
        f"tracketch needs pyamtrack=={PYAMTRACK_VERSION}, found {_found}. "
        f"Install it with: pip install pyamtrack=={PYAMTRACK_VERSION}"
    )

# find_spec locates the package without running its __init__.  On macOS libgsl looks up
# its CBLAS symbols in the flat namespace, which RTLD_LOCAL would hide; Python loads
# pyamtrack's own modules there RTLD_GLOBAL as well.
_dir = os.path.dirname(importlib.util.find_spec("pyamtrack").origin)
_file = {"win32": "amtrack.dll", "darwin": "libamtrack.dylib"}.get(
    sys.platform, "libamtrack.so"
)
_mode = ctypes.RTLD_GLOBAL if sys.platform == "darwin" else ctypes.DEFAULT_MODE
_lib = ctypes.CDLL(os.path.join(_dir, _file), mode=_mode)

_D, _L = POINTER(c_double), POINTER(c_long)
_LONG = np.dtype(f"i{ctypes.sizeof(c_long)}")

for _f, _restype, _argtypes in [
    ("AT_particle_no_from_particle_name_single", c_long, [c_char_p]),
    ("AT_material_number_from_name", c_long, [c_char_p]),
    ("AT_density_g_cm3_from_material_no", c_double, [c_long]),
    ("AT_E_MeV_from_E_MeV_u", c_double, [c_double, c_long]),
    ("AT_E_MeV_u_from_E_MeV", c_double, [c_double, c_long]),
    ("AT_Stopping_Power", c_int, [c_char_p, c_long, _D, _L, c_long, _D]),
    ("AT_RDD_number_of_parameters", c_int, [c_long]),
    (
        "AT_D_RDD_Gy",
        c_int,
        [c_long, _D, c_double, c_long, c_long, c_long, _D, c_long, c_long, _D],
    ),
    ("AT_CSDA_range_g_cm2_single", c_double, [c_double, c_double, c_long, c_long]),
    (
        "AT_CSDA_energy_after_slab_E_MeV_u_multi",
        None,
        [c_long, _D, _L, c_long, c_double, _D],
    ),
]:
    getattr(_lib, _f).restype = _restype
    getattr(_lib, _f).argtypes = _argtypes

# numbered from 1, as in libamtrack's AT_RDD.h and AT_ElectronRange.h
RDDModels = Enum(
    "RDDModels",
    "RDD_Test RDD_KatzPoint RDD_Geiss RDD_KatzSite RDD_CucinottaPoint "
    "RDD_KatzExtTarget RDD_CucinottaExtTarget RDD_RadicalDiffusion",
)
AT_ERModels = Enum(
    "AT_ERModels",
    "ER_Test ER_ButtsKatz ER_Waligorski ER_Geiss ER_Scholz ER_Edmund ER_Tabata "
    "ER_Scholz_new ER_AM_RadDiff ER_Kiefer",
)


def _name(s):
    # ctypes would pass None as a NULL pointer, which libamtrack dereferences
    if isinstance(s, str):
        return s.encode()
    if isinstance(s, bytes):
        return s
    raise TypeError(f"a name must be str or bytes, not {type(s).__name__}")


def _array(values, dtype, pointer):
    # the pointer holds a reference to the array, which lives as long as the call
    return np.ascontiguousarray(values, dtype=dtype).ctypes.data_as(pointer)


def _same_length(a, b):
    # libamtrack reads n elements from both, past the end of the shorter one
    if len(a) != len(b):
        raise ValueError(f"arrays of different lengths, {len(a)} and {len(b)}")
    return len(a)


def AT_particle_no_from_particle_name_single(p_particle_name):
    """Particle number of a name such as ``"12C"`` (6012), or -1 if unknown."""
    return _lib.AT_particle_no_from_particle_name_single(_name(p_particle_name))


def AT_material_number_from_name(p_material_name):
    """Material number of a name such as ``"Water, Liquid"`` (1), or -1 if unknown."""
    return _lib.AT_material_number_from_name(_name(p_material_name))


def AT_density_g_cm3_from_material_no(p_material_no):
    """Density of a material in g/cm^3."""
    return _lib.AT_density_g_cm3_from_material_no(p_material_no)


def AT_E_MeV_from_E_MeV_u(p_E_MeV_u, p_particle_no):
    """Kinetic energy in MeV from MeV/u."""
    return _lib.AT_E_MeV_from_E_MeV_u(p_E_MeV_u, p_particle_no)


def AT_E_MeV_u_from_E_MeV(p_E_MeV, p_particle_no):
    """Kinetic energy in MeV/u from MeV."""
    return _lib.AT_E_MeV_u_from_E_MeV(p_E_MeV, p_particle_no)


def AT_Stopping_Power(
    p_stopping_power_source,
    p_E_MeV_u,
    p_particle_no,
    p_material_no,
    p_stopping_power_keV_um,
):
    """Stopping power in keV/um, in *p_stopping_power_keV_um*; returns the status.

    *p_stopping_power_source* is a name such as ``"PSTAR"`` or ``"ICRU"``.
    """
    n = _same_length(p_E_MeV_u, p_particle_no)
    S_keV_um = np.zeros(n)
    status = _lib.AT_Stopping_Power(
        _name(p_stopping_power_source),
        n,
        _array(p_E_MeV_u, np.float64, _D),
        _array(p_particle_no, _LONG, _L),
        p_material_no,
        S_keV_um.ctypes.data_as(_D),
    )
    p_stopping_power_keV_um[:] = S_keV_um.tolist()
    return status


def AT_RDD_number_of_parameters(p_RDD_model):
    """Number of parameters the radial dose model takes (at most three)."""
    return _lib.AT_RDD_number_of_parameters(p_RDD_model)


def AT_D_RDD_Gy(
    p_r_m,
    p_E_MeV_u,
    p_particle_no,
    p_material_no,
    p_rdd_model,
    p_rdd_parameter,
    p_er_model,
    p_stopping_power_source_no,
    p_D_RDD_Gy,
):
    """Dose in Gy at the radial distances *p_r_m* (m), in *p_D_RDD_Gy*.

    *p_rdd_parameter* holds as many values as :func:`AT_RDD_number_of_parameters`
    gives.  Returns libamtrack's status.
    """
    D_Gy = np.zeros(len(p_r_m))
    status = _lib.AT_D_RDD_Gy(
        len(p_r_m),
        _array(p_r_m, np.float64, _D),
        p_E_MeV_u,
        p_particle_no,
        p_material_no,
        p_rdd_model,
        _array(p_rdd_parameter, np.float64, _D),
        p_er_model,
        p_stopping_power_source_no,
        D_Gy.ctypes.data_as(_D),
    )
    p_D_RDD_Gy[:] = D_Gy.tolist()
    return status


def AT_CSDA_range_g_cm2_single(
    p_E_initial_MeV_u, p_E_final_MeV_u, p_particle_no, p_material_no
):
    """CSDA range in g/cm^2 between two energies in MeV/u."""
    return _lib.AT_CSDA_range_g_cm2_single(
        p_E_initial_MeV_u, p_E_final_MeV_u, p_particle_no, p_material_no
    )


def AT_CSDA_energy_after_slab_E_MeV_u_multi(
    p_E_initial_MeV_u, p_particle_no, p_material_no, p_slab_thickness_m, p_E_final_MeV_u
):
    """Energy in MeV/u after a slab of *p_slab_thickness_m* m, in *p_E_final_MeV_u*."""
    n = _same_length(p_E_initial_MeV_u, p_particle_no)
    E_MeV_u = np.zeros(n)
    _lib.AT_CSDA_energy_after_slab_E_MeV_u_multi(
        n,
        _array(p_E_initial_MeV_u, np.float64, _D),
        _array(p_particle_no, _LONG, _L),
        p_material_no,
        p_slab_thickness_m,
        E_MeV_u.ctypes.data_as(_D),
    )
    p_E_final_MeV_u[:] = E_MeV_u.tolist()
