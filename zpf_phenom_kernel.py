
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Unified phenomenological kernel for a ZPF-style / boundary-coupled spectral model.

From Douglas Miller’s (https://x.com/zpfTechnologies) testable vacuum framework → production-ready Python stack in one file.

Forward spectral model (g × P_occ × N_b)
Real geometry (box or trimesh STL) + φ_q packing
T-vs-φ phase diagrams, lossy force-gradient scans
Real CSV/JSON lab data loader + robust least-squares fitting
----------------
This module is intentionally phenomenological and instrumentation-first:
it unifies a forward spectral kernel, temperature-vs-packing scans,
mesh-derived boundary surrogates, least-squares fitting, and lossy force-gradient studies
without pretending to be a full FEM/BEM Maxwell solver.

Core idea
---------
spectrum(ω) = g(ω) * P_occ(ω; T) * N_b(ω; geometry, φ_q, loss, x)

where:
- g(ω): mode supply
- P_occ(ω; T): participation / occupancy
- N_b(ω): boundary coupling
- φ_q = (V_eff / V_conf)^(1/3): quantum packing fraction

Observables are then computed as phenomenological spectral heads.

Dependencies
------------
Required:
- numpy
- matplotlib

Optional:
- scipy   : for robust bounded least-squares fitting
- trimesh : for loading real meshes and extracting geometry descriptors
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any, Iterable
import argparse
import csv
import json
import math
import sys
import warnings

import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.optimize import least_squares
    SCIPY_AVAILABLE = True
except Exception:
    least_squares = None
    SCIPY_AVAILABLE = False

try:
    import trimesh  # type: ignore
    TRIMESH_AVAILABLE = True
except Exception:
    trimesh = None
    TRIMESH_AVAILABLE = False


HBAR = 1.054571817e-34
K_B = 1.380649e-23
C0 = 299_792_458.0
EPS = 1e-30


@dataclass(slots=True)
class ModeSupply:
    omega: np.ndarray
    g: np.ndarray  # g(ω)


@dataclass(slots=True)
class Participation:
    p_occ: np.ndarray  # P_occ(ω)


@dataclass(slots=True)
class BoundaryCoupling:
    n_b: np.ndarray  # N_b(ω)
    dnb_dx: np.ndarray | None = None


@dataclass(slots=True)
class ObservableSet:
    impedance_shift: float
    phase_sensitivity: float
    spectral_change: np.ndarray
    nonlinear_response: float
    force_gradient: float
    energy_proxy: float


@dataclass(slots=True)
class GeometryDescriptor:
    extents_m: np.ndarray
    surface_area_m2: float
    volume_m3: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class KernelParameters:
    amplitude_g: float = 1.0
    spectral_exponent: float = 2.0
    cutoff_omega: float = 3.0e15
    rolloff_power: float = 1.0
    thermal_weight: float = 1.0
    vacuum_floor: float = 0.0
    use_zpf_boost: bool = True
    normalize_mode_supply: bool = True
    normalize_participation: bool = True

    boundary_scale: float = 1.0
    boundary_baseline: float = 1.0e-6
    q_factor: float = 250.0
    loss_tangent: float = 1.0e-3
    loss_power: float = 1.0
    resonance_strength: float = 1.0
    n_mode_max: int = 3
    mode_soft_cap: int | None = 5
    allow_dense_mode_ladder: bool = False

    phi_amplitude_exponent: float = 1.0
    phi_resonance_exponent: float = 1.0 / 3.0

    geometry_axis: int = 0
    dx_fraction: float = 1.0e-3
    phase_scale: float | None = None


@dataclass(slots=True)
class RunResult:
    omega: np.ndarray
    params: KernelParameters
    mode: ModeSupply
    participation: Participation
    boundary: BoundaryCoupling
    spectrum: np.ndarray
    observables: ObservableSet
    geometry: GeometryDescriptor | None = None
    temp_K: float | None = None
    phi_q: float | None = None
    gap_x_m: float | None = None
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MeasurementDataset:
    temperature_K: np.ndarray
    phi_q: np.ndarray
    gap_x_m: np.ndarray
    targets: dict[str, np.ndarray]
    weights: dict[str, np.ndarray] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.temperature_K)
        if len(self.phi_q) != n or len(self.gap_x_m) != n:
            raise ValueError("temperature_K, phi_q, and gap_x_m must have the same length")
        for name, arr in self.targets.items():
            if len(arr) != n:
                raise ValueError(f"target '{name}' length mismatch: expected {n}, got {len(arr)}")
        if self.weights is not None:
            for name, arr in self.weights.items():
                if len(arr) != n:
                    raise ValueError(f"weight '{name}' length mismatch: expected {n}, got {len(arr)}")

    @property
    def n_samples(self) -> int:
        return len(self.temperature_K)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        target_columns: Iterable[str] | None = None,
        column_map: dict[str, str] | None = None,
        weight_prefix: str = "sigma_",
    ) -> "MeasurementDataset":
        """
        Load a measurement dataset from CSV using a phenomenology-friendly column contract.

        Recognized independent-variable aliases:
        - temperature_K, temp_K, temperature
        - phi_q, phi
        - gap_x_m, gap, displacement_m

        Target columns can be supplied explicitly, or auto-detected from any remaining
        non-weight columns.

        Weight / uncertainty columns are detected via a prefix, e.g.:
        - sigma_force_gradient
        - sigma_impedance_shift
        """
        path = Path(path)
        rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError("CSV file is missing a header row")
            for row in reader:
                rows.append({k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()})

        if not rows:
            raise ValueError("CSV file is empty")

        fields = set(rows[0].keys())
        aliases = {
            "temperature_K": ("temperature_K", "temp_K", "temperature"),
            "phi_q": ("phi_q", "phi"),
            "gap_x_m": ("gap_x_m", "gap", "displacement_m"),
        }
        if column_map is None:
            column_map = {}

        resolved: dict[str, str] = {}
        for canonical, choices in aliases.items():
            if canonical in column_map:
                resolved[canonical] = column_map[canonical]
                continue
            for choice in choices:
                if choice in fields:
                    resolved[canonical] = choice
                    break
            else:
                raise ValueError(f"Could not resolve required column '{canonical}' from CSV header")

        required_columns = set(resolved.values())
        weight_columns = {name for name in fields if name.startswith(weight_prefix)}

        if target_columns is None:
            inferred = sorted(fields - required_columns - weight_columns)
            if not inferred:
                raise ValueError("No target columns found in CSV")
            target_columns = inferred

        target_columns = tuple(target_columns)

        def _col_to_float(name: str) -> np.ndarray:
            try:
                return np.array([float(row[name]) for row in rows], dtype=float)
            except KeyError as exc:
                raise ValueError(f"Missing CSV column '{name}'") from exc

        targets = {name: _col_to_float(name) for name in target_columns}
        weights: dict[str, np.ndarray] = {}
        for name in target_columns:
            sigma_col = f"{weight_prefix}{name}"
            if sigma_col in fields:
                weights[name] = _col_to_float(sigma_col)

        return cls(
            temperature_K=_col_to_float(resolved["temperature_K"]),
            phi_q=_col_to_float(resolved["phi_q"]),
            gap_x_m=_col_to_float(resolved["gap_x_m"]),
            targets=targets,
            weights=weights or None,
            metadata={
                "source": str(path),
                "format": "csv",
                "column_map": resolved,
                "target_columns": list(target_columns),
            },
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        target_columns: Iterable[str] | None = None,
        weight_prefix: str = "sigma_",
    ) -> "MeasurementDataset":
        """
        Load a measurement dataset from JSON.

        Supported shapes:
        1. Dict-of-arrays with top-level keys temperature_K, phi_q, gap_x_m, targets[, weights]
        2. List of row dicts with scalar entries for temperature_K, phi_q, gap_x_m, targets, and optional sigma_* columns
        """
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(payload, dict):
            if {"temperature_K", "phi_q", "gap_x_m", "targets"}.issubset(payload.keys()):
                targets = {k: np.asarray(v, dtype=float) for k, v in payload["targets"].items()}
                weights_in = payload.get("weights")
                weights = None if weights_in is None else {k: np.asarray(v, dtype=float) for k, v in weights_in.items()}
                metadata = payload.get("metadata", {})
                metadata = {**metadata, "source": str(path), "format": "json_dict"}
                return cls(
                    temperature_K=np.asarray(payload["temperature_K"], dtype=float),
                    phi_q=np.asarray(payload["phi_q"], dtype=float),
                    gap_x_m=np.asarray(payload["gap_x_m"], dtype=float),
                    targets=targets,
                    weights=weights,
                    metadata=metadata,
                )
            raise ValueError("JSON dict format must include temperature_K, phi_q, gap_x_m, and targets")

        if isinstance(payload, list):
            if not payload:
                raise ValueError("JSON row list is empty")
            rows = payload
            fields = set(rows[0].keys())
            required = {"temperature_K", "phi_q", "gap_x_m"}
            if not required.issubset(fields):
                raise ValueError("JSON row format requires temperature_K, phi_q, and gap_x_m keys")

            if target_columns is None:
                target_columns = sorted(
                    fields
                    - required
                    - {name for name in fields if name.startswith(weight_prefix)}
                    - {"metadata"}
                )
            target_columns = tuple(target_columns)
            targets = {name: np.array([float(row[name]) for row in rows], dtype=float) for name in target_columns}
            weights: dict[str, np.ndarray] = {}
            for name in target_columns:
                sigma_col = f"{weight_prefix}{name}"
                if sigma_col in fields:
                    weights[name] = np.array([float(row[sigma_col]) for row in rows], dtype=float)

            return cls(
                temperature_K=np.array([float(row["temperature_K"]) for row in rows], dtype=float),
                phi_q=np.array([float(row["phi_q"]) for row in rows], dtype=float),
                gap_x_m=np.array([float(row["gap_x_m"]) for row in rows], dtype=float),
                targets=targets,
                weights=weights or None,
                metadata={"source": str(path), "format": "json_rows", "target_columns": list(target_columns)},
            )

        raise ValueError("Unsupported JSON dataset shape")


@dataclass(slots=True)
class FitOutput:
    success: bool
    message: str
    cost: float
    nfev: int
    optimized_params: KernelParameters
    parameter_vector: np.ndarray
    fitted_heads: dict[str, np.ndarray]
    residual_vector: np.ndarray


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def _as_float_array(x: Iterable[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Expected a 1D array")
    return arr


def ensure_monotonic_omega(omega: np.ndarray) -> np.ndarray:
    omega = _as_float_array(omega)
    if np.any(omega <= 0):
        raise ValueError("All omega values must be strictly positive")
    if not np.all(np.diff(omega) > 0):
        raise ValueError("omega must be strictly increasing")
    return omega


def quantum_packing_fraction(V_eff: float, V_conf: float) -> float:
    return float((V_eff / max(V_conf, EPS)) ** (1.0 / 3.0))


def packing_volume_from_phi(phi_q: float, V_conf: float) -> float:
    return float((max(phi_q, EPS) ** 3) * max(V_conf, EPS))


def integrate_spectral(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


def normalize_nonnegative(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    xmax = float(np.max(x))
    if xmax <= EPS:
        return np.zeros_like(x)
    return x / xmax


def safe_log10(x: np.ndarray | float, floor: float = 1e-300) -> np.ndarray | float:
    return np.log10(np.maximum(x, floor))


def omega_grid_logspace(omega_min: float = 1e9, omega_max: float = 1e16, n: int = 1024) -> np.ndarray:
    if omega_min <= 0 or omega_max <= omega_min:
        raise ValueError("Require 0 < omega_min < omega_max")
    return np.logspace(np.log10(omega_min), np.log10(omega_max), int(n), dtype=float)


def box_area_volume(extents_m: np.ndarray) -> tuple[float, float]:
    ext = np.asarray(extents_m, dtype=float)
    if ext.shape != (3,):
        raise ValueError("extents_m must have shape (3,)")
    lx, ly, lz = np.maximum(ext, EPS)
    area = 2.0 * (lx * ly + ly * lz + lx * lz)
    volume = lx * ly * lz
    return float(area), float(volume)


def dimensionless_surface_to_volume(area_m2: float, volume_m3: float) -> float:
    # area / volume^(2/3) -> dimensionless
    v = max(volume_m3, EPS)
    return float(area_m2 / (v ** (2.0 / 3.0)))


# -----------------------------------------------------------------------------
# Core phenomenological pieces
# -----------------------------------------------------------------------------

def build_mode_supply(omega: np.ndarray, params: KernelParameters) -> ModeSupply:
    omega = ensure_monotonic_omega(omega)
    raw = params.amplitude_g * np.power(omega, params.spectral_exponent)
    if params.cutoff_omega > 0:
        raw = raw * np.exp(-np.power(omega / params.cutoff_omega, params.rolloff_power))
    g = normalize_nonnegative(raw) if params.normalize_mode_supply else np.maximum(raw, 0.0)
    return ModeSupply(omega=omega, g=g)


def bose_occupation(omega: np.ndarray, temp_K: float) -> np.ndarray:
    temp = max(float(temp_K), 1e-12)
    x = HBAR * np.asarray(omega, dtype=float) / (K_B * temp)
    x = np.clip(x, 1e-12, 700.0)
    return 1.0 / np.expm1(x)


def build_participation(omega: np.ndarray, temp_K: float, params: KernelParameters) -> Participation:
    thermal = bose_occupation(omega, temp_K)
    if params.use_zpf_boost:
        p = params.vacuum_floor + params.thermal_weight * (1.0 + 2.0 * thermal)
    else:
        p = params.vacuum_floor + params.thermal_weight * thermal
    p = normalize_nonnegative(p) if params.normalize_participation else np.maximum(p, 0.0)
    return Participation(p_occ=p)


def cavity_mode_frequencies(
    extents_m: np.ndarray,
    nmax: int,
    *,
    soft_cap: int | None = None,
    allow_dense: bool = False,
) -> np.ndarray:
    """
    Phenomenological cavity surrogate:
    box-mode resonances with ω_n ~ π c sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2)
    """
    ext = np.maximum(np.asarray(extents_m, dtype=float), EPS)
    nmax = int(nmax)
    if nmax < 1:
        raise ValueError("nmax must be >= 1")
    if soft_cap is not None and soft_cap >= 1 and nmax > soft_cap and not allow_dense:
        warnings.warn(
            (
                f"n_mode_max={nmax} exceeds the phenomenological soft cap of {soft_cap}; "
                f"auto-capping to {soft_cap}. Set allow_dense_mode_ladder=True to disable the cap."
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        nmax = soft_cap

    modes: list[float] = []
    for nx in range(1, nmax + 1):
        for ny in range(1, nmax + 1):
            for nz in range(1, nmax + 1):
                k = math.pi * math.sqrt((nx / ext[0]) ** 2 + (ny / ext[1]) ** 2 + (nz / ext[2]) ** 2)
                modes.append(C0 * k)
    out = np.unique(np.array(modes, dtype=float))
    out.sort()
    return out


def lorentzian_profile(omega: np.ndarray, omega0: float, gamma: float) -> np.ndarray:
    g = max(float(gamma), EPS)
    return 1.0 / (1.0 + np.square((omega - omega0) / g))


def loss_attenuation(omega: np.ndarray, loss_tangent: float, loss_power: float) -> np.ndarray:
    omega = np.asarray(omega, dtype=float)
    scale = max(float(np.max(omega)), 1.0)
    return 1.0 / (1.0 + max(loss_tangent, 0.0) * np.power(omega / scale, max(loss_power, 0.0)))


def _phi_modified_extents(extents_m: np.ndarray, phi_q: float, params: KernelParameters) -> np.ndarray:
    ext = np.asarray(extents_m, dtype=float).copy()
    phi = max(phi_q, EPS)
    # Increasing packing fraction shrinks effective spectral length scale slightly,
    # shifting resonances upward in the surrogate cavity model.
    shrink = phi ** (-params.phi_resonance_exponent)
    return np.maximum(ext * shrink, EPS)


def _gap_modified_extents(extents_m: np.ndarray, gap_x_m: float, axis: int) -> np.ndarray:
    ext = np.asarray(extents_m, dtype=float).copy()
    axis = int(axis)
    ext[axis] = max(ext[axis] + float(gap_x_m), EPS)
    return ext


def boundary_profile_from_geometry(
    omega: np.ndarray,
    geometry: GeometryDescriptor,
    phi_q: float,
    params: KernelParameters,
    gap_x_m: float = 0.0,
) -> np.ndarray:
    base_extents = _gap_modified_extents(geometry.extents_m, gap_x_m, params.geometry_axis)
    extents = _phi_modified_extents(base_extents, phi_q, params)
    resonances = cavity_mode_frequencies(
        extents,
        params.n_mode_max,
        soft_cap=params.mode_soft_cap,
        allow_dense=params.allow_dense_mode_ladder,
    )

    if len(resonances) == 0:
        resonances = np.array([float(np.median(omega))], dtype=float)

    sv_factor = dimensionless_surface_to_volume(geometry.surface_area_m2, geometry.volume_m3)
    packing_gain = max(phi_q, EPS) ** params.phi_amplitude_exponent

    profile = np.zeros_like(omega, dtype=float)
    for w0 in resonances:
        gamma_q = w0 / max(2.0 * params.q_factor, 1.0)
        gamma_loss = params.loss_tangent * w0
        gamma = max(gamma_q + gamma_loss, EPS)
        profile += lorentzian_profile(omega, w0, gamma)

    profile /= max(len(resonances), 1)
    profile *= loss_attenuation(omega, params.loss_tangent, params.loss_power)

    n_b = params.boundary_baseline + params.boundary_scale * params.resonance_strength * packing_gain * sv_factor * profile
    return np.maximum(n_b, 0.0)


def build_boundary_coupling_from_geometry(
    omega: np.ndarray,
    geometry: GeometryDescriptor,
    phi_q: float,
    params: KernelParameters,
    gap_x_m: float = 0.0,
) -> BoundaryCoupling:
    n_b = boundary_profile_from_geometry(omega, geometry, phi_q, params, gap_x_m=gap_x_m)

    ref_length = max(abs(geometry.extents_m[params.geometry_axis]), EPS)
    dx = max(params.dx_fraction * ref_length, 1e-12)
    n_plus = boundary_profile_from_geometry(omega, geometry, phi_q, params, gap_x_m=gap_x_m + dx)
    n_minus = boundary_profile_from_geometry(omega, geometry, phi_q, params, gap_x_m=gap_x_m - dx)
    dnb_dx = (n_plus - n_minus) / (2.0 * dx)

    return BoundaryCoupling(n_b=n_b, dnb_dx=dnb_dx)


def geometry_from_box(extents_m: Iterable[float]) -> GeometryDescriptor:
    ext = np.asarray(list(extents_m), dtype=float)
    if ext.shape != (3,):
        raise ValueError("Box extents must contain exactly 3 values")
    area, volume = box_area_volume(ext)
    return GeometryDescriptor(
        extents_m=ext,
        surface_area_m2=area,
        volume_m3=volume,
        source="analytic_box",
        metadata={},
    )


def geometry_from_mesh(mesh_path: str | Path, oriented: bool = True, process: bool = False) -> GeometryDescriptor:
    if not TRIMESH_AVAILABLE:
        raise RuntimeError("trimesh is not available. Install trimesh to enable real-mesh boundary ingestion.")
    mesh = trimesh.load_mesh(str(mesh_path), process=process)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    if oriented:
        # Based on trimesh documentation: oriented bounding box extents are available via
        # mesh.bounding_box_oriented.primitive.extents
        extents = np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=float)
        source = "mesh_oriented_bbox"
    else:
        # Based on trimesh documentation: axis-aligned extents are available via mesh.bounding_box.extents
        extents = np.asarray(mesh.bounding_box.extents, dtype=float)
        source = "mesh_axis_aligned_bbox"

    watertight = bool(getattr(mesh, "is_watertight", False))
    area = float(mesh.area) if np.isfinite(mesh.area) and mesh.area > EPS else float(np.prod(extents) ** (2.0 / 3.0))
    metadata: dict[str, Any] = {
        "path": str(mesh_path),
        "watertight": watertight,
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
    }

    raw_volume = getattr(mesh, "volume", np.nan)
    if watertight and np.isfinite(raw_volume) and abs(raw_volume) > EPS:
        volume = float(abs(raw_volume))
        metadata["solid_fallback"] = "native_mesh_volume"
    else:
        volume = float(np.prod(extents))
        hull = None
        try:
            hull = mesh.convex_hull
        except Exception:
            hull = None
        if hull is not None:
            hull_volume = getattr(hull, "volume", np.nan)
            hull_area = getattr(hull, "area", np.nan)
            if np.isfinite(hull_volume) and abs(hull_volume) > EPS:
                volume = float(abs(hull_volume))
                metadata["solid_fallback"] = "convex_hull"
                if np.isfinite(hull_area) and hull_area > EPS:
                    area = float(hull_area)
            else:
                metadata["solid_fallback"] = "bounding_box"
        else:
            metadata["solid_fallback"] = "bounding_box"

    return GeometryDescriptor(
        extents_m=extents,
        surface_area_m2=area,
        volume_m3=volume,
        source=source,
        metadata=metadata,
    )


def interaction_spectrum(mode: ModeSupply, part: Participation, bc: BoundaryCoupling) -> np.ndarray:
    return np.asarray(mode.g) * np.asarray(part.p_occ) * np.asarray(bc.n_b)


def observable_heads(
    mode: ModeSupply,
    spectrum: np.ndarray,
    bc: BoundaryCoupling,
    *,
    phase_scale: float | None = None,
) -> ObservableSet:
    omega = np.asarray(mode.omega, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)

    impedance_shift = integrate_spectral(spectrum, omega)

    resolved_phase_scale = max(float(phase_scale) if phase_scale is not None else float(np.max(omega)), 1.0)
    phase_kernel = np.exp(1j * omega / resolved_phase_scale)
    phase_complex = np.trapezoid(spectrum * phase_kernel, omega) if hasattr(np, "trapezoid") else np.trapz(spectrum * phase_kernel, omega)
    phase_sensitivity = float(np.angle(phase_complex))

    spectral_change = spectrum.copy()

    nonlinear_response = integrate_spectral(np.square(spectrum), omega)

    energy_proxy = integrate_spectral(HBAR * omega * spectrum, omega)

    if bc.dnb_dx is None:
        force_gradient = 0.0
    else:
        force_gradient = -integrate_spectral(HBAR * omega * spectrum * bc.dnb_dx, omega)

    return ObservableSet(
        impedance_shift=float(impedance_shift),
        phase_sensitivity=float(phase_sensitivity),
        spectral_change=spectral_change,
        nonlinear_response=float(nonlinear_response),
        force_gradient=float(force_gradient),
        energy_proxy=float(energy_proxy),
    )


def run_forward_model(
    omega: np.ndarray,
    temp_K: float,
    phi_q: float,
    params: KernelParameters,
    geometry: GeometryDescriptor,
    gap_x_m: float = 0.0,
) -> RunResult:
    mode = build_mode_supply(omega, params)
    part = build_participation(omega, temp_K, params)
    boundary = build_boundary_coupling_from_geometry(omega, geometry, phi_q, params, gap_x_m=gap_x_m)
    spectrum = interaction_spectrum(mode, part, boundary)
    observables = observable_heads(mode, spectrum, boundary, phase_scale=params.phase_scale)
    return RunResult(
        omega=np.asarray(omega, dtype=float),
        params=params,
        mode=mode,
        participation=part,
        boundary=boundary,
        spectrum=spectrum,
        observables=observables,
        geometry=geometry,
        temp_K=float(temp_K),
        phi_q=float(phi_q),
        gap_x_m=float(gap_x_m),
        notes={},
    )


# -----------------------------------------------------------------------------
# Unified scans
# -----------------------------------------------------------------------------

VALID_HEADS = {
    "impedance_shift",
    "phase_sensitivity",
    "nonlinear_response",
    "force_gradient",
    "energy_proxy",
}


def extract_head(obs: ObservableSet, name: str) -> float:
    if name not in VALID_HEADS:
        raise ValueError(f"Unknown observable head: {name}")
    return float(getattr(obs, name))


def sweep_temperature_vs_phi(
    omega: np.ndarray,
    temperatures_K: Iterable[float],
    phi_values: Iterable[float],
    params: KernelParameters,
    geometry: GeometryDescriptor,
    observable: str = "energy_proxy",
    gap_x_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_arr = _as_float_array(list(temperatures_K))
    p_arr = _as_float_array(list(phi_values))
    out = np.zeros((len(t_arr), len(p_arr)), dtype=float)

    for i, temp in enumerate(t_arr):
        for j, phi in enumerate(p_arr):
            res = run_forward_model(omega, float(temp), float(phi), params, geometry, gap_x_m=gap_x_m)
            out[i, j] = extract_head(res.observables, observable)

    return t_arr, p_arr, out


def sweep_lossy_force_gradient(
    omega: np.ndarray,
    temp_K: float,
    phi_q: float,
    loss_tangents: Iterable[float],
    gap_values_m: Iterable[float],
    params: KernelParameters,
    geometry: GeometryDescriptor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loss_arr = _as_float_array(list(loss_tangents))
    gap_arr = _as_float_array(list(gap_values_m))
    out = np.zeros((len(loss_arr), len(gap_arr)), dtype=float)

    for i, loss_val in enumerate(loss_arr):
        params_i = replace(params, loss_tangent=float(loss_val))
        for j, gap in enumerate(gap_arr):
            res = run_forward_model(omega, temp_K, phi_q, params_i, geometry, gap_x_m=float(gap))
            out[i, j] = res.observables.force_gradient

    return loss_arr, gap_arr, out


# -----------------------------------------------------------------------------
# Fitting mode
# -----------------------------------------------------------------------------

FIT_PARAM_NAMES = [
    "log10_amplitude_g",
    "log10_cutoff_omega",
    "log10_boundary_scale",
    "log10_q_factor",
    "log10_loss_tangent",
    "phi_amplitude_exponent",
    "phi_resonance_exponent",
    "thermal_weight",
    "vacuum_floor",
]


def params_to_vector(params: KernelParameters) -> np.ndarray:
    return np.array(
        [
            float(safe_log10(max(params.amplitude_g, EPS))),
            float(safe_log10(max(params.cutoff_omega, EPS))),
            float(safe_log10(max(params.boundary_scale, EPS))),
            float(safe_log10(max(params.q_factor, EPS))),
            float(safe_log10(max(params.loss_tangent, EPS))),
            params.phi_amplitude_exponent,
            params.phi_resonance_exponent,
            params.thermal_weight,
            params.vacuum_floor,
        ],
        dtype=float,
    )


def vector_to_params(vec: np.ndarray, template: KernelParameters) -> KernelParameters:
    x = np.asarray(vec, dtype=float)
    if x.shape != (len(FIT_PARAM_NAMES),):
        raise ValueError("Parameter vector has unexpected shape")
    return replace(
        template,
        amplitude_g=float(10 ** x[0]),
        cutoff_omega=float(10 ** x[1]),
        boundary_scale=float(10 ** x[2]),
        q_factor=float(10 ** x[3]),
        loss_tangent=float(10 ** x[4]),
        phi_amplitude_exponent=float(x[5]),
        phi_resonance_exponent=float(x[6]),
        thermal_weight=float(x[7]),
        vacuum_floor=float(x[8]),
    )


def default_fit_bounds() -> tuple[np.ndarray, np.ndarray]:
    lb = np.array(
        [
            -12.0,   # amplitude_g
            8.0,     # cutoff_omega
            -12.0,   # boundary_scale
            0.0,     # q_factor
            -12.0,   # loss_tangent
            -4.0,    # phi_amplitude_exponent
            -2.0,    # phi_resonance_exponent
            0.0,     # thermal_weight
            0.0,     # vacuum_floor
        ],
        dtype=float,
    )
    ub = np.array(
        [
            12.0,    # amplitude_g
            18.0,    # cutoff_omega
            12.0,    # boundary_scale
            8.0,     # q_factor
            0.0,     # loss_tangent
            4.0,     # phi_amplitude_exponent
            2.0,     # phi_resonance_exponent
            10.0,    # thermal_weight
            10.0,    # vacuum_floor
        ],
        dtype=float,
    )
    return lb, ub


def predict_heads_for_dataset(
    omega: np.ndarray,
    dataset: MeasurementDataset,
    params: KernelParameters,
    geometry: GeometryDescriptor,
) -> dict[str, np.ndarray]:
    preds = {name: np.zeros(dataset.n_samples, dtype=float) for name in dataset.targets.keys()}
    for i in range(dataset.n_samples):
        res = run_forward_model(
            omega=omega,
            temp_K=float(dataset.temperature_K[i]),
            phi_q=float(dataset.phi_q[i]),
            params=params,
            geometry=geometry,
            gap_x_m=float(dataset.gap_x_m[i]),
        )
        for name in preds.keys():
            preds[name][i] = extract_head(res.observables, name)
    return preds


def residual_vector_for_fit(
    vec: np.ndarray,
    omega: np.ndarray,
    dataset: MeasurementDataset,
    template_params: KernelParameters,
    geometry: GeometryDescriptor,
) -> np.ndarray:
    params = vector_to_params(vec, template_params)
    preds = predict_heads_for_dataset(omega, dataset, params, geometry)

    residuals: list[np.ndarray] = []
    for name, target in dataset.targets.items():
        pred = preds[name]
        if dataset.weights is not None and name in dataset.weights:
            sigma = np.asarray(dataset.weights[name], dtype=float)
            sigma = np.maximum(sigma, 1e-12)
        else:
            scale = np.std(target)
            sigma = np.full_like(target, max(float(scale), 1e-9))
        residuals.append((pred - target) / sigma)
    return np.concatenate(residuals)


def fit_kernel_parameters(
    omega: np.ndarray,
    dataset: MeasurementDataset,
    initial_params: KernelParameters,
    geometry: GeometryDescriptor,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    loss: str = "soft_l1",
    verbose: int = 0,
) -> FitOutput:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is not available. Install scipy to use fitting mode.")

    x0 = params_to_vector(initial_params)
    lb, ub = default_fit_bounds() if bounds is None else bounds

    result = least_squares(
        fun=residual_vector_for_fit,
        x0=x0,
        bounds=(lb, ub),
        args=(omega, dataset, initial_params, geometry),
        loss=loss,
        verbose=verbose,
    )

    opt_params = vector_to_params(result.x, initial_params)
    fitted_heads = predict_heads_for_dataset(omega, dataset, opt_params, geometry)
    residuals = residual_vector_for_fit(result.x, omega, dataset, initial_params, geometry)

    return FitOutput(
        success=bool(result.success),
        message=str(result.message),
        cost=float(result.cost),
        nfev=int(result.nfev),
        optimized_params=opt_params,
        parameter_vector=np.asarray(result.x, dtype=float),
        fitted_heads=fitted_heads,
        residual_vector=residuals,
    )


def generate_synthetic_dataset(
    omega: np.ndarray,
    params_true: KernelParameters,
    geometry: GeometryDescriptor,
    temperatures_K: Iterable[float],
    phi_values: Iterable[float],
    gap_values_m: Iterable[float],
    heads: tuple[str, ...] = ("impedance_shift", "force_gradient"),
    noise_fraction: float = 0.03,
    rng_seed: int = 7,
) -> MeasurementDataset:
    rng = np.random.default_rng(rng_seed)

    temps = []
    phis = []
    gaps = []
    for t in temperatures_K:
        for phi in phi_values:
            for gap in gap_values_m:
                temps.append(float(t))
                phis.append(float(phi))
                gaps.append(float(gap))

    temperature_K = np.array(temps, dtype=float)
    phi_q = np.array(phis, dtype=float)
    gap_x_m = np.array(gaps, dtype=float)

    targets = {name: np.zeros(len(temperature_K), dtype=float) for name in heads}
    for i in range(len(temperature_K)):
        res = run_forward_model(
            omega=omega,
            temp_K=temperature_K[i],
            phi_q=phi_q[i],
            params=params_true,
            geometry=geometry,
            gap_x_m=gap_x_m[i],
        )
        for name in heads:
            val = extract_head(res.observables, name)
            sigma = noise_fraction * max(abs(val), 1e-12)
            targets[name][i] = val + rng.normal(0.0, sigma)

    weights = {}
    for name, arr in targets.items():
        weights[name] = np.maximum(np.abs(arr) * noise_fraction, 1e-9)

    return MeasurementDataset(
        temperature_K=temperature_K,
        phi_q=phi_q,
        gap_x_m=gap_x_m,
        targets=targets,
        weights=weights,
        metadata={"synthetic": True},
    )


def split_name_list(text: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in text.split(",") if item.strip())
    if not names:
        raise ValueError("Expected at least one comma-separated name")
    return names


# -----------------------------------------------------------------------------
# Plotting niceties
# -----------------------------------------------------------------------------

def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (9, 5.4),
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_spectrum(run: RunResult, path: str | Path | None = None) -> None:
    apply_plot_style()
    fig, ax = plt.subplots()
    ax.plot(run.omega, run.mode.g, label="g(ω)")
    ax.plot(run.omega, run.participation.p_occ, label="P_occ(ω)")
    ax.plot(run.omega, run.boundary.n_b, label="N_b(ω)")
    ax.plot(run.omega, run.spectrum, label="spectrum(ω)", linewidth=2.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Angular frequency ω")
    ax.set_ylabel("Normalized amplitude")
    title = f"Spectrum | T={run.temp_K:.3g} K | φ_q={run.phi_q:.3g}"
    if run.gap_x_m is not None:
        title += f" | gap={run.gap_x_m:.3e} m"
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_phase_diagram(
    temperatures_K: np.ndarray,
    phi_values: np.ndarray,
    matrix: np.ndarray,
    observable: str,
    path: str | Path | None = None,
) -> None:
    apply_plot_style()
    fig, ax = plt.subplots()
    im = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[phi_values.min(), phi_values.max(), temperatures_K.min(), temperatures_K.max()],
    )
    ax.set_xlabel("Quantum packing fraction φ_q")
    ax.set_ylabel("Temperature [K]")
    ax.set_title(f"T vs φ_q phase diagram | {observable}")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(observable)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_loss_scan(
    loss_tangents: np.ndarray,
    gap_values_m: np.ndarray,
    matrix: np.ndarray,
    path: str | Path | None = None,
) -> None:
    apply_plot_style()
    fig, ax = plt.subplots()
    im = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[gap_values_m.min(), gap_values_m.max(), loss_tangents.min(), loss_tangents.max()],
    )
    ax.set_xlabel("Gap / displacement x [m]")
    ax.set_ylabel("Loss tangent")
    ax.set_title("Lossy force-gradient scan")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("force_gradient")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fit_comparison(
    dataset: MeasurementDataset,
    fit_out: FitOutput,
    head: str,
    path: str | Path | None = None,
) -> None:
    apply_plot_style()
    y_true = dataset.targets[head]
    y_fit = fit_out.fitted_heads[head]

    fig, ax = plt.subplots()
    ax.scatter(y_true, y_fit)
    lo = min(np.min(y_true), np.min(y_fit))
    hi = max(np.max(y_true), np.max(y_fit))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel(f"Measured {head}")
    ax.set_ylabel(f"Fitted {head}")
    ax.set_title(f"Fit comparison | {head}")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Serialization helpers
# -----------------------------------------------------------------------------

def run_result_summary(run: RunResult) -> dict[str, Any]:
    geom = None
    if run.geometry is not None:
        geom = {
            "extents_m": run.geometry.extents_m.tolist(),
            "surface_area_m2": run.geometry.surface_area_m2,
            "volume_m3": run.geometry.volume_m3,
            "source": run.geometry.source,
            "metadata": run.geometry.metadata,
        }
    return {
        "temp_K": run.temp_K,
        "phi_q": run.phi_q,
        "gap_x_m": run.gap_x_m,
        "geometry": geom,
        "observables": {
            "impedance_shift": run.observables.impedance_shift,
            "phase_sensitivity": run.observables.phase_sensitivity,
            "nonlinear_response": run.observables.nonlinear_response,
            "force_gradient": run.observables.force_gradient,
            "energy_proxy": run.observables.energy_proxy,
        },
        "params": asdict(run.params),
    }


def fit_output_summary(fit_out: FitOutput) -> dict[str, Any]:
    return {
        "success": fit_out.success,
        "message": fit_out.message,
        "cost": fit_out.cost,
        "nfev": fit_out.nfev,
        "optimized_params": asdict(fit_out.optimized_params),
        "parameter_vector": fit_out.parameter_vector.tolist(),
        "residual_norm_l2": float(np.linalg.norm(fit_out.residual_vector)),
    }


def save_json(obj: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_extents(text: str) -> np.ndarray:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected comma-separated extents: Lx,Ly,Lz")
    return np.array(parts, dtype=float)


def build_geometry_from_args(args: argparse.Namespace) -> GeometryDescriptor:
    if args.mesh is not None:
        return geometry_from_mesh(args.mesh, oriented=not args.axis_aligned_mesh)
    if args.extents is None:
        raise ValueError("Need either --mesh or --extents")
    return geometry_from_box(args.extents)


def default_omega_from_args(args: argparse.Namespace) -> np.ndarray:
    return omega_grid_logspace(args.omega_min, args.omega_max, args.n_omega)


def default_params_from_args(args: argparse.Namespace) -> KernelParameters:
    return KernelParameters(
        amplitude_g=args.amplitude_g,
        spectral_exponent=args.spectral_exponent,
        cutoff_omega=args.cutoff_omega,
        rolloff_power=args.rolloff_power,
        thermal_weight=args.thermal_weight,
        vacuum_floor=args.vacuum_floor,
        use_zpf_boost=args.use_zpf_boost,
        boundary_scale=args.boundary_scale,
        boundary_baseline=args.boundary_baseline,
        q_factor=args.q_factor,
        loss_tangent=args.loss_tangent,
        loss_power=args.loss_power,
        resonance_strength=args.resonance_strength,
        n_mode_max=args.n_mode_max,
        mode_soft_cap=args.mode_soft_cap,
        allow_dense_mode_ladder=args.allow_dense_mode_ladder,
        phi_amplitude_exponent=args.phi_amp_exp,
        phi_resonance_exponent=args.phi_res_exp,
        geometry_axis=args.geometry_axis,
        dx_fraction=args.dx_fraction,
        phase_scale=args.phase_scale,
    )


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mesh", type=str, default=None, help="Optional path to a real mesh file")
    p.add_argument("--axis-aligned-mesh", action="store_true", help="Use axis-aligned bbox instead of oriented bbox")
    p.add_argument(
        "--extents",
        type=parse_extents,
        default=np.array([0.04, 0.03, 0.02]),
        help="Analytic box extents Lx,Ly,Lz in meters (default: 0.04,0.03,0.02)",
    )
    p.add_argument("--omega-min", type=float, default=1e9, help="Minimum ω grid value (default: %(default)s)")
    p.add_argument("--omega-max", type=float, default=1e16, help="Maximum ω grid value (default: %(default)s)")
    p.add_argument("--n-omega", type=int, default=1200, help="Number of ω samples (default: %(default)s)")

    p.add_argument("--amplitude-g", type=float, default=1.0, help="Mode-supply amplitude (default: %(default)s)")
    p.add_argument("--spectral-exponent", type=float, default=2.0, help="Mode-supply exponent (default: %(default)s)")
    p.add_argument("--cutoff-omega", type=float, default=3.0e15, help="Mode-supply cutoff ω (default: %(default)s)")
    p.add_argument("--rolloff-power", type=float, default=1.0, help="Mode-supply cutoff power (default: %(default)s)")
    p.add_argument("--thermal-weight", type=float, default=1.0, help="Thermal participation weight (default: %(default)s)")
    p.add_argument("--vacuum-floor", type=float, default=0.0, help="Participation floor / ZPF offset (default: %(default)s)")
    p.add_argument(
        "--use-zpf-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use phenomenological ZPF + thermal boost, i.e. 1 + 2*n_Bose (default: %(default)s)",
    )

    p.add_argument("--boundary-scale", type=float, default=1.0, help="Boundary-coupling amplitude (default: %(default)s)")
    p.add_argument("--boundary-baseline", type=float, default=1.0e-6, help="Boundary baseline floor (default: %(default)s)")
    p.add_argument("--q-factor", type=float, default=250.0, help="Phenomenological Q factor (default: %(default)s)")
    p.add_argument("--loss-tangent", type=float, default=1.0e-3, help="Loss tangent (default: %(default)s)")
    p.add_argument("--loss-power", type=float, default=1.0, help="Frequency scaling power for loss attenuation (default: %(default)s)")
    p.add_argument("--resonance-strength", type=float, default=1.0, help="Resonance strength multiplier (default: %(default)s)")
    p.add_argument("--n-mode-max", type=int, default=3, help="Requested cavity mode ladder depth (default: %(default)s)")
    p.add_argument("--mode-soft-cap", type=int, default=5, help="Soft cap for cavity ladder depth before warning/capping (default: %(default)s)")
    p.add_argument(
        "--allow-dense-mode-ladder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow dense cavity ladders beyond the soft cap (default: %(default)s)",
    )
    p.add_argument("--phi-amp-exp", type=float, default=1.0, help="φ_q amplitude exponent (default: %(default)s)")
    p.add_argument("--phi-res-exp", type=float, default=1.0 / 3.0, help="φ_q resonance exponent (default: %(default)s)")
    p.add_argument("--geometry-axis", type=int, default=0, choices=[0, 1, 2], help="Geometry axis used for displacement derivative (default: %(default)s)")
    p.add_argument("--dx-fraction", type=float, default=1.0e-3, help="Finite-difference displacement fraction (default: %(default)s)")
    p.add_argument("--phase-scale", type=float, default=None, help="Optional phase kernel scale override; defaults to max(ω)")

    p.add_argument("--outdir", type=str, default="phenomenology_out", help="Output directory (default: %(default)s)")


def cmd_demo(args: argparse.Namespace) -> int:
    omega = default_omega_from_args(args)
    params = default_params_from_args(args)
    geometry = build_geometry_from_args(args)

    run = run_forward_model(
        omega=omega,
        temp_K=args.temp_K,
        phi_q=args.phi_q,
        params=params,
        geometry=geometry,
        gap_x_m=args.gap_x_m,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_spectrum(run, outdir / "spectrum.png")
    save_json(run_result_summary(run), outdir / "summary.json")

    print(json.dumps(run_result_summary(run), indent=2))
    return 0


def cmd_phase_diagram(args: argparse.Namespace) -> int:
    omega = default_omega_from_args(args)
    params = default_params_from_args(args)
    geometry = build_geometry_from_args(args)

    temperatures = np.linspace(args.temp_min, args.temp_max, args.n_temp)
    phis = np.linspace(args.phi_min, args.phi_max, args.n_phi)

    t_arr, p_arr, mat = sweep_temperature_vs_phi(
        omega=omega,
        temperatures_K=temperatures,
        phi_values=phis,
        params=params,
        geometry=geometry,
        observable=args.observable,
        gap_x_m=args.gap_x_m,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_phase_diagram(t_arr, p_arr, mat, args.observable, outdir / "phase_diagram.png")
    save_json(
        {
            "temperatures_K": t_arr.tolist(),
            "phi_q": p_arr.tolist(),
            "observable": args.observable,
            "matrix": mat.tolist(),
        },
        outdir / "phase_diagram.json",
    )

    print(f"Saved phase diagram to {outdir}")
    return 0


def cmd_loss_scan(args: argparse.Namespace) -> int:
    omega = default_omega_from_args(args)
    params = default_params_from_args(args)
    geometry = build_geometry_from_args(args)

    loss_values = np.logspace(np.log10(args.loss_min), np.log10(args.loss_max), args.n_loss)
    gap_values = np.linspace(args.gap_min, args.gap_max, args.n_gap)

    loss_arr, gap_arr, mat = sweep_lossy_force_gradient(
        omega=omega,
        temp_K=args.temp_K,
        phi_q=args.phi_q,
        loss_tangents=loss_values,
        gap_values_m=gap_values,
        params=params,
        geometry=geometry,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_loss_scan(loss_arr, gap_arr, mat, outdir / "loss_force_scan.png")
    save_json(
        {
            "loss_tangents": loss_arr.tolist(),
            "gap_values_m": gap_arr.tolist(),
            "force_gradient": mat.tolist(),
        },
        outdir / "loss_force_scan.json",
    )

    print(f"Saved loss scan to {outdir}")
    return 0


def cmd_fit_demo(args: argparse.Namespace) -> int:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for fit-demo")

    omega = default_omega_from_args(args)
    geometry = build_geometry_from_args(args)

    params_true = replace(
        default_params_from_args(args),
        normalize_mode_supply=False,
        normalize_participation=False,
    )
    params_init = replace(
        params_true,
        amplitude_g=params_true.amplitude_g * args.init_amp_scale,
        cutoff_omega=params_true.cutoff_omega * args.init_cutoff_scale,
        boundary_scale=params_true.boundary_scale * args.init_boundary_scale,
        q_factor=max(params_true.q_factor * args.init_q_scale, 1.0),
        loss_tangent=max(params_true.loss_tangent * args.init_loss_scale, 1e-12),
        phi_amplitude_exponent=params_true.phi_amplitude_exponent + args.init_phi_amp_shift,
        phi_resonance_exponent=params_true.phi_resonance_exponent + args.init_phi_res_shift,
    )

    dataset = generate_synthetic_dataset(
        omega=omega,
        params_true=params_true,
        geometry=geometry,
        temperatures_K=np.linspace(args.temp_min, args.temp_max, args.fit_n_temp),
        phi_values=np.linspace(args.phi_min, args.phi_max, args.fit_n_phi),
        gap_values_m=np.linspace(args.gap_min, args.gap_max, args.fit_n_gap),
        heads=split_name_list(args.fit_heads),
        noise_fraction=args.noise_fraction,
        rng_seed=args.seed,
    )

    fit_out = fit_kernel_parameters(
        omega=omega,
        dataset=dataset,
        initial_params=params_init,
        geometry=geometry,
        loss=args.robust_loss,
        verbose=args.verbose_fit,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_json(fit_output_summary(fit_out), outdir / "fit_summary.json")
    for head in dataset.targets.keys():
        plot_fit_comparison(dataset, fit_out, head, outdir / f"fit_{head}.png")

    print(json.dumps(fit_output_summary(fit_out), indent=2))
    return 0


def load_dataset_from_args(args: argparse.Namespace) -> MeasurementDataset:
    dataset_path = Path(args.dataset)
    fmt = args.dataset_format
    if fmt == "auto":
        suffix = dataset_path.suffix.lower()
        if suffix == ".csv":
            fmt = "csv"
        elif suffix == ".json":
            fmt = "json"
        else:
            raise ValueError("Could not infer dataset format from file extension; use --dataset-format")

    target_columns = None if args.data_targets is None else split_name_list(args.data_targets)
    if fmt == "csv":
        return MeasurementDataset.from_csv(
            dataset_path,
            target_columns=target_columns,
            weight_prefix=args.weight_prefix,
        )
    if fmt == "json":
        return MeasurementDataset.from_json(
            dataset_path,
            target_columns=target_columns,
            weight_prefix=args.weight_prefix,
        )
    raise ValueError(f"Unsupported dataset format: {fmt}")


def cmd_fit_data(args: argparse.Namespace) -> int:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for fit-data")

    omega = default_omega_from_args(args)
    geometry = build_geometry_from_args(args)
    dataset = load_dataset_from_args(args)

    params_init = default_params_from_args(args)
    fit_out = fit_kernel_parameters(
        omega=omega,
        dataset=dataset,
        initial_params=params_init,
        geometry=geometry,
        loss=args.robust_loss,
        verbose=args.verbose_fit,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = fit_output_summary(fit_out)
    summary["dataset"] = dataset.metadata
    save_json(summary, outdir / "fit_summary.json")
    for head in dataset.targets.keys():
        plot_fit_comparison(dataset, fit_out, head, outdir / f"fit_{head}.png")

    print(json.dumps(summary, indent=2))
    return 0


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified phenomenological spectral kernel")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run a single forward model and save spectrum plot")
    add_common_args(demo)
    demo.add_argument("--temp-K", type=float, default=300.0)
    demo.add_argument("--phi-q", type=float, default=0.4)
    demo.add_argument("--gap-x-m", type=float, default=0.0)
    demo.set_defaults(func=cmd_demo)

    phase = sub.add_parser("phase-diagram", help="Sweep temperature vs packing fraction")
    add_common_args(phase)
    phase.add_argument("--temp-min", type=float, default=5.0)
    phase.add_argument("--temp-max", type=float, default=800.0)
    phase.add_argument("--n-temp", type=int, default=40)
    phase.add_argument("--phi-min", type=float, default=0.05)
    phase.add_argument("--phi-max", type=float, default=1.2)
    phase.add_argument("--n-phi", type=int, default=40)
    phase.add_argument("--gap-x-m", type=float, default=0.0)
    phase.add_argument("--observable", type=str, default="energy_proxy", choices=sorted(VALID_HEADS))
    phase.set_defaults(func=cmd_phase_diagram)

    loss_scan = sub.add_parser("loss-scan", help="Sweep loss tangent vs gap and record force gradient")
    add_common_args(loss_scan)
    loss_scan.add_argument("--temp-K", type=float, default=300.0)
    loss_scan.add_argument("--phi-q", type=float, default=0.4)
    loss_scan.add_argument("--loss-min", type=float, default=1e-6)
    loss_scan.add_argument("--loss-max", type=float, default=1e-1)
    loss_scan.add_argument("--n-loss", type=int, default=40)
    loss_scan.add_argument("--gap-min", type=float, default=-1e-3)
    loss_scan.add_argument("--gap-max", type=float, default=1e-3)
    loss_scan.add_argument("--n-gap", type=int, default=60)
    loss_scan.set_defaults(func=cmd_loss_scan)

    fit = sub.add_parser("fit-demo", help="Create synthetic data and recover parameters by least squares")
    add_common_args(fit)
    fit.add_argument("--temp-min", type=float, default=40.0)
    fit.add_argument("--temp-max", type=float, default=600.0)
    fit.add_argument("--phi-min", type=float, default=0.1)
    fit.add_argument("--phi-max", type=float, default=1.1)
    fit.add_argument("--gap-min", type=float, default=-8e-4)
    fit.add_argument("--gap-max", type=float, default=8e-4)
    fit.add_argument("--fit-n-temp", type=int, default=7)
    fit.add_argument("--fit-n-phi", type=int, default=6)
    fit.add_argument("--fit-n-gap", type=int, default=5)
    fit.add_argument("--fit-heads", type=str, default="impedance_shift,force_gradient")
    fit.add_argument("--noise-fraction", type=float, default=0.03)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--robust-loss", type=str, default="soft_l1")
    fit.add_argument("--verbose-fit", type=int, default=0)

    fit.add_argument("--init-amp-scale", type=float, default=0.75)
    fit.add_argument("--init-cutoff-scale", type=float, default=1.35)
    fit.add_argument("--init-boundary-scale", type=float, default=1.30)
    fit.add_argument("--init-q-scale", type=float, default=0.70)
    fit.add_argument("--init-loss-scale", type=float, default=2.50)
    fit.add_argument("--init-phi-amp-shift", type=float, default=-0.25)
    fit.add_argument("--init-phi-res-shift", type=float, default=0.10)
    fit.set_defaults(func=cmd_fit_demo)

    fit_data = sub.add_parser("fit-data", help="Fit kernel parameters against a real CSV/JSON dataset")
    add_common_args(fit_data)
    fit_data.add_argument("--dataset", type=str, required=True, help="Path to CSV or JSON measurement data")
    fit_data.add_argument("--dataset-format", type=str, default="auto", choices=["auto", "csv", "json"], help="Dataset format (default: %(default)s)")
    fit_data.add_argument("--data-targets", type=str, default=None, help="Optional comma-separated target columns to fit")
    fit_data.add_argument("--weight-prefix", type=str, default="sigma_", help="Prefix for per-head uncertainty columns (default: %(default)s)")
    fit_data.add_argument("--robust-loss", type=str, default="soft_l1")
    fit_data.add_argument("--verbose-fit", type=int, default=0)
    fit_data.set_defaults(func=cmd_fit_data)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
