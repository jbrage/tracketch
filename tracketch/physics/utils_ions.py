"""High-level ion-physics utilities.

Wrappers around SRIM tables and libamtrack that provide:

* LET and CSDA range lookups (multi-source),
* radial dose distributions (RDD) scaled to arbitrary materials,
* dose-map construction,
* energy-loss stepping, and
* longitudinal range-straggling convolution.
"""

import numpy as np
from functools import lru_cache
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from tracketch.physics.libamtrack import RDD_libamtrack_Gy
from tracketch.utils import load_config, read_config
from tracketch.physics.SRIM.SRIM_lib import (
    SRIM_MeV_u_to_LET,
    get_SRIM_df,
)


# -- cached config ----------------------------------------------------


@lru_cache(maxsize=None)
def get_material_config():
    """Return the ``materials`` section of the material configuration (cached)."""
    return load_config("cfg_material_data.yaml")["materials"]


# -- LET --------------------------------------------------------------


def get_LET_keV_um(
    energy_MeV_u: float | np.ndarray,
    particle_name: str,
    material_name: str,
    source: str = "SRIM",
) -> float | np.ndarray:
    """Return LET in keV/um from the chosen stopping-power database.

    Parameters
    ----------
    energy_MeV_u : float or ndarray
        Kinetic energy in MeV per nucleon.
    particle_name : str
        Ion species, e.g. ``"12C"``.
    material_name : str
        Target material, e.g. ``"CR39"``.
    source : str
        ``"SRIM"`` (default) or ``"libamtrack"``.

    Returns
    -------
    float or ndarray
        LET in keV/um.

    Raises
    ------
    ValueError
        If *source* or *material_name* are not recognised.
    """
    if source == "SRIM":
        SRIM_obj = SRIM_MeV_u_to_LET(
            particle_name=particle_name, material_name=material_name
        )
        LET_keV_um = SRIM_obj(energy_MeV_u)
        return float(LET_keV_um) if np.ndim(LET_keV_um) == 0 else LET_keV_um

    elif source == "libamtrack":
        from tracketch.physics.libamtrack import get_LET_keV_um_libam

        materials = get_material_config()
        if material_name not in materials:
            raise ValueError(
                f"Material '{material_name}' not in config. "
                f"Available: {list(materials)}"
            )
        density_g_cm3 = materials[material_name]["density_g_cm3"]

        if isinstance(energy_MeV_u, (float, int)):
            return get_LET_keV_um_libam(
                particle_name=particle_name,
                E_MeV_u=energy_MeV_u,
                density_g_cm3=density_g_cm3,
            )
        return np.array(
            [
                get_LET_keV_um_libam(
                    particle_name=particle_name,
                    E_MeV_u=E_MeV_u,
                    density_g_cm3=density_g_cm3,
                )
                for E_MeV_u in energy_MeV_u
            ]
        )

    raise ValueError(f"Source '{source}' not recognised. Use 'SRIM' or 'libamtrack'.")


# -- RDD --------------------------------------------------------------


def get_RDD_Gy(
    r_m: np.ndarray,
    E_MeV_u: float,
    particle_name: str,
    RDD_name: str = "Cucinotta",
    material_name: str = "CR39",
    core_nm: float | None = None,
    normalise_to_LET: bool | None = None,
    LET_source: str = "SRIM",
    verbose: bool = False,
) -> np.ndarray:
    """Radial dose distribution scaled to *material_name*.

    The RDD is computed for water (via libamtrack) and then corrected:

    1. Radii are density-scaled to account for different electron ranges.
    2. A dose correction restores the radial integral after the range shift.
    3. A stopping-power ratio (SPR) converts dose-to-water into dose-to-
       target-material.
    4. Optionally, the profile is renormalised so that its radial integral
       equals the target-material LET.

    Parameters
    ----------
    r_m : ndarray
        Radial distances in metres.
    E_MeV_u : float
        Kinetic energy in MeV/u.
    particle_name : str
        Ion species.
    RDD_name : str
        RDD model name (default ``"Cucinotta"``).
    material_name : str
        Target material (default ``"CR39"``).
    core_nm : float or None
        Core radius override in nm.
    normalise_to_LET : bool or None
        Force LET normalisation.  ``None`` uses the model default.
    LET_source : str
        Stopping-power source for the SPR (default ``"SRIM"``).
    verbose : bool
        Print diagnostic information.

    Returns
    -------
    ndarray
        Dose in Gy at each radius.
    """
    cfg_RDD_model = read_config("cfg_libamtrack.yaml")[RDD_name]

    # 1: density-scale the radii
    density_target_g_cm3 = get_material_config()[material_name]["density_g_cm3"]
    density_water_g_cm3 = 1.0
    range_correction = density_target_g_cm3 / density_water_g_cm3
    density_adjusted_r_m = r_m.copy() * range_correction

    RDD_Gy = RDD_libamtrack_Gy(
        r_m=density_adjusted_r_m,
        E_MeV_u=E_MeV_u,
        particle_name=particle_name,
        RDD_name=RDD_name,
        core_nm=core_nm,
    )

    if normalise_to_LET is None:
        normalise_to_LET = cfg_RDD_model["LET_normalised"]

    # 2: dose correction for the compressed radial scale.
    #
    # The profile is D_target(r) = k * D_water(rho * r).  Requiring the radial
    # integral to carry the target LET,
    #
    #     int D_target(r) * rho_target * 2*pi*r dr = LET_target,
    #
    # and substituting u = rho * r gives k = rho * SPR.  Step 3 supplies the
    # SPR, so exactly one factor of rho belongs here.  (Taking the ratio of the
    # two radial integrals instead yields rho^2, since the integrand carries an
    # explicit r as well as dr -- that was the earlier form of this correction
    # and it over-scaled every non-LET-normalised profile by rho.)
    RDD_Gy *= range_correction

    # 3: stopping-power ratio
    LET_water_keV_um = get_LET_keV_um(
        energy_MeV_u=E_MeV_u,
        particle_name=particle_name,
        material_name="water",
        source=LET_source,
    )
    LET_target_keV_um = get_LET_keV_um(
        energy_MeV_u=E_MeV_u,
        particle_name=particle_name,
        material_name=material_name,
        source=LET_source,
    )
    spr = LET_target_keV_um / LET_water_keV_um
    RDD_Gy *= spr

    if verbose:
        print(
            f"\nTarget: {material_name} (density {density_target_g_cm3} g/cm^3)\n"
            f"  Range correction: {range_correction:.3f}\n"
            f"  SPR:              {spr:.3f}\n"
            f"  LET ({LET_source}):      {LET_target_keV_um:.2f} keV/um"
        )

    # 4: LET normalisation
    if normalise_to_LET:
        target_density_kg_m3 = density_target_g_cm3 * 1e3
        integral_keV_um = RDD_integral(r_m, RDD_Gy) * target_density_kg_m3
        norm = LET_target_keV_um / integral_keV_um if integral_keV_um > 0 else 1.0
        RDD_Gy *= norm
        if verbose:
            print(
                f"  LET (integral):   {integral_keV_um:.2f} keV/um\n"
                f"  Norm factor:      {norm:.3f}"
            )

    return RDD_Gy


def RDD_integral(
    r_m: np.ndarray, D_Gy: np.ndarray, density_g_cm3: float | None = None
) -> float:
    """Radial integral of the dose distribution.

    Computes

    .. math:: \\int 2\\pi\\, r\\, D(r)\\, \\mathrm{d}r

    and converts to keV/um (per unit density) via standard unit factors.

    Parameters
    ----------
    r_m : ndarray
        Radial positions in metres.
    D_Gy : ndarray
        Dose in Gy at each radius.
    density_g_cm3 : float or None
        If given, multiply by the density in kg/m^3.

    Returns
    -------
    float
        Integral value (keV/um if density is provided in kg/m^3 upstream).
    """
    valid = np.isfinite(D_Gy)
    integral = 2 * np.pi * np.trapezoid(D_Gy[valid] * r_m[valid], r_m[valid])

    # J/kg -> eV -> keV, m -> um
    joule_to_eV = 1 / 1.60217663e-19
    value = integral * joule_to_eV * 1e-6 / 1e3  # eV*m -> keV*um

    if density_g_cm3 is not None:
        value *= density_g_cm3 * 1e3  # g/cm^3 -> kg/m^3
    return value


# -- CSDA range -------------------------------------------------------


def get_CSDA_um(
    energy_MeV_u: float,
    particle_name: str,
    material_name: str,
    source: str = "SRIM",
) -> float:
    """Return the CSDA range in um from the chosen stopping-power database.

    Parameters
    ----------
    energy_MeV_u : float
        Kinetic energy in MeV/u.
    particle_name : str
        Ion species.
    material_name : str
        Target material.
    source : str
        ``"SRIM"`` (default) or ``"libamtrack"``.

    Returns
    -------
    float
        CSDA range in um.

    Raises
    ------
    ValueError
        If *source* or *material_name* are not recognised.
    """
    if source == "SRIM":
        from tracketch.physics.SRIM.SRIM_lib import SRIM_MeV_u_to_CSDA_um

        CSDA_um = SRIM_MeV_u_to_CSDA_um(
            particle_name=particle_name, material_name=material_name
        )(energy_MeV_u)
        return float(CSDA_um) if np.ndim(CSDA_um) == 0 else CSDA_um

    elif source == "libamtrack":
        from tracketch.physics.libamtrack import get_CSDA_range_um_libam

        materials = get_material_config()
        if material_name not in materials:
            raise ValueError(
                f"Material '{material_name}' not in config. "
                f"Available: {list(materials)}"
            )
        density_g_cm3 = materials[material_name]["density_g_cm3"]
        if isinstance(energy_MeV_u, (float, int)):
            return get_CSDA_range_um_libam(
                particle_name=particle_name,
                E_MeV_u=energy_MeV_u,
                density_g_cm3=density_g_cm3,
            )
        return np.array(
            [
                get_CSDA_range_um_libam(
                    particle_name=particle_name,
                    E_MeV_u=E_MeV_u,
                    density_g_cm3=density_g_cm3,
                )
                for E_MeV_u in energy_MeV_u
            ]
        )

    elif source == "calculation":
        raise NotImplementedError("Analytic CSDA calculation not yet implemented.")

    raise ValueError(f"Source '{source}' not recognised. Use 'SRIM' or 'libamtrack'.")


# -- energy conversions -----------------------------------------------


def mass_number(particle_name: str) -> int:
    """The mass number in an ion's name, e.g. 7 for ``"7Li"``."""
    return int("".join(ch for ch in particle_name if ch.isdigit()))


def convert_MeV_to_MeV_u(Energy_MeV: float, particle_name: str) -> float:
    """Convert total kinetic energy (MeV) to energy per nucleon (MeV/u): the total over the
    ion's mass number, the convention of the SRIM tables and of every model here.

    Parameters
    ----------
    Energy_MeV : float
        Total kinetic energy in MeV.
    particle_name : str
        Ion species identifier, its mass number first, e.g. ``"7Li"``.

    Returns
    -------
    float
        Energy in MeV/u.
    """
    return Energy_MeV / mass_number(particle_name)


def convert_MeV_u_to_MeV(Energy_MeV_u: float, particle_name: str) -> float:
    """Convert energy per nucleon (MeV/u) to total kinetic energy (MeV): times the ion's mass
    number.

    Parameters
    ----------
    Energy_MeV_u : float
        Energy in MeV per nucleon.
    particle_name : str
        Ion species identifier, its mass number first, e.g. ``"7Li"``.

    Returns
    -------
    float
        Total kinetic energy in MeV.
    """
    return Energy_MeV_u * mass_number(particle_name)


# -- energy loss through slabs ----------------------------------------


def get_energy_after_slab_MeV_u(
    E_initial_MeV_u: float,
    particle_name: str,
    slab_thickness_um: float,
    material_name: str = "CR39",
    source: str = "SRIM",
) -> float:
    """Residual energy after traversing a slab of given thickness.

    Steps through the slab in small increments, computing the LET at each
    step to update the energy.

    Parameters
    ----------
    E_initial_MeV_u : float
        Incident energy in MeV/u.
    particle_name : str
        Ion species.
    slab_thickness_um : float
        Slab thickness in um.
    material_name : str
        Target material (default ``"CR39"``).
    source : str
        Stopping-power source (default ``"SRIM"``).

    Returns
    -------
    float
        Residual energy in MeV/u (0 if the ion stops).
    """
    step_size_um = min(0.5, slab_thickness_um / 10)
    n_steps = max(1, int(slab_thickness_um / step_size_um))
    step_size_um = slab_thickness_um / n_steps

    for _ in range(n_steps):
        LET_keV_um = get_LET_keV_um(
            energy_MeV_u=E_initial_MeV_u,
            particle_name=particle_name,
            material_name=material_name,
            source=source,
        )
        E_MeV = convert_MeV_u_to_MeV(E_initial_MeV_u, particle_name)
        E_MeV -= LET_keV_um * step_size_um * 1e-3  # keV -> MeV

        if E_MeV <= 0:
            return 0.0

        E_initial_MeV_u = convert_MeV_to_MeV_u(E_MeV, particle_name)

    return max(E_initial_MeV_u, 0.0)


# -- dose map ---------------------------------------------------------


def get_dose_map_Gy(
    z_um: np.ndarray,
    r_um: np.ndarray,
    energy_MeV_u_array: np.ndarray,
    particle_name: str,
    material_name: str = "CR39",
    RDD_name: str = "Cucinotta",
    LET_source: str = "SRIM",
    core_radius_nm: float | None = None,
    normalise_to_LET: bool | None = None,
    verbose: bool = False,
    n_jobs: int = 1,
) -> np.ndarray:
    """Build a 2-D dose map by evaluating the RDD at each depth step.

    Parameters
    ----------
    z_um : ndarray, shape (n_z,)
        Depth coordinates in um.
    r_um : ndarray, shape (n_r,)
        Radial coordinates in um.
    energy_MeV_u_array : ndarray, shape (n_z,)
        Ion energy at each depth (from :func:`get_LET_energy_profile`).
    particle_name : str
        Ion species.
    material_name : str
        Target material.
    RDD_name : str
        RDD model name.
    LET_source : str
        Stopping-power source.
    core_radius_nm : float or None
        Core radius override.
    normalise_to_LET : bool or None
        Force LET normalisation.
    verbose : bool
        Print diagnostics.
    n_jobs : int
        Number of parallel workers for RDD evaluation.
        ``-1`` uses all available CPU cores (via :mod:`joblib`).
        Default ``1`` runs sequentially.

    Returns
    -------
    ndarray, shape (n_z, n_r)
        Local dose in Gy.
    """
    from joblib import Parallel, delayed

    r_m = r_um * 1e-6

    # B: deduplicate -- many z-slices can share the same energy (e.g. beyond
    # the Bragg peak where energy=0, or at the surface before significant loss)
    rounded_MeV_u = np.round(energy_MeV_u_array, decimals=4)
    unique_energies_MeV_u, inverse_idx = np.unique(rounded_MeV_u, return_inverse=True)
    active_mask = unique_energies_MeV_u > 0
    active_energies_MeV_u = unique_energies_MeV_u[active_mask]

    _kwargs = dict(
        particle_name=particle_name,
        RDD_name=RDD_name,
        material_name=material_name,
        core_nm=core_radius_nm,
        normalise_to_LET=normalise_to_LET,
        LET_source=LET_source,
        verbose=verbose,
    )

    rdd_lookup_Gy = np.zeros((len(unique_energies_MeV_u), len(r_m)))

    if active_mask.any():
        # C: evaluate RDD for each unique active energy in parallel
        rdds_Gy = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(get_RDD_Gy)(r_m, float(E_MeV_u), **_kwargs) for E_MeV_u in active_energies_MeV_u
        )
        rdd_lookup_Gy[active_mask] = np.array(rdds_Gy)

    return rdd_lookup_Gy[inverse_idx]


# -- range straggling -------------------------------------------------


def get_range_straggling_um(
    energy_MeV_u: float,
    particle_name: str,
    material_name: str,
) -> float:
    """Longitudinal range straggling from SRIM data.

    Parameters
    ----------
    energy_MeV_u : float
        Kinetic energy in MeV/u.
    particle_name : str
        Ion species.
    material_name : str
        Target material.

    Returns
    -------
    float
        Straggling in um.  Returns 0 if the particle is not available
        in SRIM (justified for heavy ions with negligible straggling).
    """
    try:
        SRIM_df = get_SRIM_df(particle_name, material_name)
    except (ValueError, FileNotFoundError):
        return 0.0

    interp_fn = interp1d(
        SRIM_df["Energy_MeV_u"],
        SRIM_df["longitudinal_straggling_um"],
        bounds_error=False,
        fill_value=(
            SRIM_df["longitudinal_straggling_um"].min(),
            SRIM_df["longitudinal_straggling_um"].max(),
        ),  # type: ignore
    )
    return float(interp_fn(energy_MeV_u))


def apply_range_straggling(
    dz_um_list: np.ndarray,
    metric: np.ndarray,
    longitudinal_straggling_um: float,
    n_sigma: float = 1,
) -> np.ndarray:
    """Broaden a depth profile by Gaussian range-straggling convolution.

    Parameters
    ----------
    dz_um_list : ndarray
        Depth grid in um (assumed uniform spacing).
    metric : ndarray
        Profile to broaden (same length as *dz_um_list*).
    longitudinal_straggling_um : float
        1-sigma straggling width in um.
    n_sigma : float
        Number of sigma to apply (0 = no straggling).

    Returns
    -------
    ndarray
        Broadened profile.
    """
    if n_sigma == 0:
        return metric

    step_size_um = dz_um_list[1] - dz_um_list[0]
    sigma_bins = longitudinal_straggling_um / step_size_um * n_sigma
    return gaussian_filter1d(metric, sigma=sigma_bins)


# -- LET / energy profiles -------------------------------------------


def get_LET_energy_profile(
    dz_um_list: np.ndarray,
    energy_MeV_u: float,
    particle_name: str,
    material_name: str,
    range_straggling: bool = True,
    n_straggling_sigma: float = 1,
    source: str = "SRIM",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute energy and LET profiles along depth.

    For ``source="SRIM"`` the profiles are computed analytically by
    inverting the CSDA-range table (vectorised, no stepping loop).
    For ``source="libamtrack"`` the original iterative stepping is used.

    Optionally applies longitudinal range straggling as a Gaussian
    convolution.

    Parameters
    ----------
    dz_um_list : ndarray
        Depth grid in um.
    energy_MeV_u : float
        Incident energy in MeV/u.
    particle_name : str
        Ion species.
    material_name : str
        Target material.
    range_straggling : bool
        Apply Gaussian straggling (default ``True``).
    n_straggling_sigma : float
        Number of straggling sigma (default 1).
    source : str
        Stopping-power database (default ``"SRIM"``).

    Returns
    -------
    energy_profile : ndarray
        Kinetic energy in MeV/u at each depth.
    LET_profile : ndarray
        LET in keV/um at each depth.
    """
    if source == "SRIM":
        from tracketch.physics.SRIM.SRIM_lib import (
            SRIM_CSDA_um_to_MeV_u,
            SRIM_MeV_u_to_CSDA_um,
            SRIM_MeV_u_to_LET,
        )

        _csda_fwd = SRIM_MeV_u_to_CSDA_um(particle_name, material_name)
        _csda_inv = SRIM_CSDA_um_to_MeV_u(particle_name, material_name)
        _let_interp = SRIM_MeV_u_to_LET(particle_name, material_name)

        R0_um = float(_csda_fwd(energy_MeV_u))
        remaining_um = np.maximum(R0_um - dz_um_list, 0.0)
        energy_arr_MeV_u = np.asarray(_csda_inv(remaining_um), dtype=float)
        LET_arr_keV_um = np.asarray(_let_interp(energy_arr_MeV_u), dtype=float)

        # zero out depths at or beyond the CSDA stopping point
        stopped = dz_um_list >= R0_um
        energy_arr_MeV_u[stopped] = 0.0
        LET_arr_keV_um[stopped] = 0.0

    else:
        # libamtrack: iterative stepping (source-agnostic fallback)
        dz_spacing_um = dz_um_list[1] - dz_um_list[0]

        energy_arr_MeV_u = np.zeros_like(dz_um_list)
        LET_arr_keV_um = np.zeros_like(dz_um_list)
        current_energy_MeV_u = energy_MeV_u

        for i in range(len(dz_um_list)):
            LET_keV_um = get_LET_keV_um(
                energy_MeV_u=current_energy_MeV_u,
                particle_name=particle_name,
                material_name=material_name,
                source=source,
            )
            LET_arr_keV_um[i] = LET_keV_um
            energy_arr_MeV_u[i] = current_energy_MeV_u

            current_energy_MeV_u = get_energy_after_slab_MeV_u(
                E_initial_MeV_u=current_energy_MeV_u,
                particle_name=particle_name,
                slab_thickness_um=dz_spacing_um,
                material_name=material_name,
                source=source,
            )
            if current_energy_MeV_u <= 0:
                break

    if range_straggling:
        straggling_um = get_range_straggling_um(
            energy_MeV_u,
            particle_name,
            material_name,
        )
        LET_arr_keV_um = apply_range_straggling(
            dz_um_list,
            LET_arr_keV_um,
            straggling_um,
            n_straggling_sigma,
        )
        energy_arr_MeV_u = apply_range_straggling(
            dz_um_list,
            energy_arr_MeV_u,
            straggling_um,
            n_straggling_sigma,
        )

    return energy_arr_MeV_u, LET_arr_keV_um
