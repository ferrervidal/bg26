#!/usr/bin/env python3
"""Generate spanwise turbine-blade sections and a TurboGrid .curve file.

The input is one BladeStacking.csv file. Its first two rows define the flow
path; later rows define the blade sections, including streamline radii and
axial/circumferential stacking coordinates.

Section CSV columns
--------------------
    R_LE, R_TE, Chord, Stagger_Deg, LE_Z_Stack, LE_Theta_Stack,
    Beta_LE_deg, Beta_TE_deg, Thk/c_%, Max Thk/c, Fwd Fullness,
    Aft Fullness, TE Thk/c_%, Camber_Points

Optional CSV columns
--------------------
    x_le                 Axial leading-edge coordinate; default 0.
    theta_le_deg         Circumferential angle of the LE; default 0.
    x_mid_1, beta_mid_1  Optional absolute camber-line tangent angle.
    x_mid_2, beta_mid_2  Optional absolute camber-line tangent angle.
    x_mid_3, beta_mid_3  Optional absolute camber-line tangent angle.
    num_points           Approximate number of points in the closed section.

The first two rows of the same file contain:

    NoB, Units, Curve_Type,
    hub_inlet_x, hub_inlet_r, hub_outlet_x, hub_outlet_r,
    shroud_inlet_x, shroud_inlet_r, shroud_outlet_x, shroud_outlet_r

The hub and shroud LE/TE points are obtained from the first and last blade
sections in the section CSV.  The flow-path CSV supplies only the inlet and
outlet points.  ``curve_type`` is currently ``linear``.

Angles are measured from the axial direction.  Positive circumferential angle
is positive in the direction of rotation.  The output coordinate convention is
an axial machine whose rotation axis is the Cartesian z-axis:

    X = r cos(theta)
    Y = r sin(theta)
    Z = axial coordinate

The generated profile points are ordered:

    TE -> pressure surface -> LE -> suction surface -> TE

This is the same ordering used by the supplied quadCamber function.

The .curve file is a free-format ASCII file.  Each profile is preceded by a
comment line beginning with '#', as expected by TurboGrid's profile-point
import workflow.
"""

from __future__ import annotations

import csv
import math
import os
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Iterable, Optional

import numpy as np


REQUIRED_COLUMNS = (
    "r_le",
    "r_te",
    "chord",
    "stagger_deg",
    "beta_le_deg",
    "beta_te_deg",
    "thickness_percent",
)

OPTIONAL_COLUMNS = (
    "x_le",
    "theta_le_deg",
    "x_mid_1",
    "beta_mid_1",
    "x_mid_2",
    "beta_mid_2",
    "x_mid_3",
    "beta_mid_3",
    "num_points",
)


@dataclass
class Section:
    """One spanwise blade section."""

    r_le: float
    r_te: float
    chord: float
    stagger_deg: float
    beta_le_deg: float
    beta_te_deg: float
    thickness_percent: float
    max_thickness_location: float = 0.30
    forward_fullness: float = 0.891
    aft_fullness: float = 0.685
    te_thickness_percent: float = 0.0
    x_le: float = 0.0
    theta_le_deg: float = 0.0
    x_mid: tuple[float, ...] = ()
    beta_mid_deg: tuple[float, ...] = ()
    num_points: int = 201
    row_number: int = 0

    @property
    def mean_radius(self) -> float:
        return 0.5 * (self.r_le + self.r_te)


@dataclass
class FlowPath:
    """Hub/shroud flow-path inputs."""

    blade_count: int
    hub_inlet_x: float
    hub_inlet_r: float
    hub_outlet_x: float
    hub_outlet_r: float
    shroud_inlet_x: float
    shroud_inlet_r: float
    shroud_outlet_x: float
    shroud_outlet_r: float
    units: str = "M"
    curve_type: str = "linear"


def _number(value: str, name: str, row_number: int) -> float:
    try:
        return float(value.strip())
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            f"CSV row {row_number}: '{name}' must be numeric; got {value!r}."
        ) from exc


def _parse_camber_points(value: str, row_number: int):
    if not value or not value.strip():
        return (), ()
    x_values = []
    beta_values = []
    for item in value.split(";"):
        try:
            x_text, beta_text = item.split(":", maxsplit=1)
            x_values.append(float(x_text))
            beta_values.append(float(beta_text))
        except ValueError as exc:
            raise ValueError(
                f"CSV row {row_number}: invalid Camber_Points value {item!r}."
            ) from exc
    return tuple(x_values), tuple(beta_values)


def read_blade_stacking(
    csv_path: str | Path, max_sections: int = 100
) -> tuple[FlowPath, list[Section]]:
    """Read the flow path and all sections from one BladeStacking.csv file."""

    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as file:
        rows = [[cell.strip() for cell in row] for row in csv.reader(file)]

    rows = [row for row in rows if any(cell for cell in row)]
    if len(rows) < 3:
        raise ValueError("BladeStacking.csv must contain a flow path and sections.")

    flow_header = rows[0]
    flow_values = rows[1]
    flow = {
        name.strip(): flow_values[index].strip()
        for index, name in enumerate(flow_header)
        if index < len(flow_values) and name.strip()
    }
    required_flow = (
        "NoB", "Units", "Curve_Type", "Hub_Inlet_Z", "Hub_Inlet_R",
        "Hub_Outlet_Z", "Hub_Outlet_R", "Shroud_Inlet_Z", "Shroud_Inlet_R",
        "Shroud_Outlet_Z", "Shroud_Outlet_R",
    )
    missing = [name for name in required_flow if name not in flow]
    if missing:
        raise ValueError("Flow path is missing column(s): " + ", ".join(missing))
    curve_type = flow["Curve_Type"].lower()
    if curve_type != "linear":
        raise ValueError("Curve_Type currently supports only 'linear'.")
    flowpath = FlowPath(
        blade_count=int(float(flow["NoB"])),
        units=flow["Units"].upper(),
        curve_type=curve_type,
        hub_inlet_x=_number(flow["Hub_Inlet_Z"], "Hub_Inlet_Z", 2),
        hub_inlet_r=_number(flow["Hub_Inlet_R"], "Hub_Inlet_R", 2),
        hub_outlet_x=_number(flow["Hub_Outlet_Z"], "Hub_Outlet_Z", 2),
        hub_outlet_r=_number(flow["Hub_Outlet_R"], "Hub_Outlet_R", 2),
        shroud_inlet_x=_number(flow["Shroud_Inlet_Z"], "Shroud_Inlet_Z", 2),
        shroud_inlet_r=_number(flow["Shroud_Inlet_R"], "Shroud_Inlet_R", 2),
        shroud_outlet_x=_number(flow["Shroud_Outlet_Z"], "Shroud_Outlet_Z", 2),
        shroud_outlet_r=_number(flow["Shroud_Outlet_R"], "Shroud_Outlet_R", 2),
    )

    section_header_index = next(
        (index for index, row in enumerate(rows) if row and row[0] == "R_LE"),
        None,
    )
    if section_header_index is None:
        raise ValueError("Could not find the R_LE section header.")
    section_header = rows[section_header_index]
    section_rows = rows[section_header_index + 1:]
    required_section = (
        "R_LE", "R_TE", "Chord", "Stagger_Deg", "LE_Z_Stack",
        "LE_Theta_Stack", "Beta_LE_deg", "Beta_TE_deg", "Thk/c_%",
        "Max Thk/c", "Fwd Fullness", "Aft Fullness", "TE Thk/c_%",
        "Camber_Points",
    )
    missing = [name for name in required_section if name not in section_header]
    if missing:
        raise ValueError("Sections are missing column(s): " + ", ".join(missing))

    sections = []
    for row_number, values in enumerate(section_rows, start=section_header_index + 2):
        data = {
            name: values[index].strip() if index < len(values) else ""
            for index, name in enumerate(section_header)
            if name
        }
        if not data.get("R_LE"):
            continue
        x_mid, beta_mid = _parse_camber_points(data.get("Camber_Points", ""), row_number)
        sections.append(Section(
            r_le=_number(data["R_LE"], "R_LE", row_number),
            r_te=_number(data["R_TE"], "R_TE", row_number),
            chord=_number(data["Chord"], "Chord", row_number),
            stagger_deg=_number(data["Stagger_Deg"], "Stagger_Deg", row_number),
            beta_le_deg=_number(data["Beta_LE_deg"], "Beta_LE_deg", row_number),
            beta_te_deg=_number(data["Beta_TE_deg"], "Beta_TE_deg", row_number),
            thickness_percent=_number(data["Thk/c_%"], "Thk/c_%", row_number),
            max_thickness_location=_number(data["Max Thk/c"], "Max Thk/c", row_number),
            forward_fullness=_number(data["Fwd Fullness"], "Fwd Fullness", row_number),
            aft_fullness=_number(data["Aft Fullness"], "Aft Fullness", row_number),
            te_thickness_percent=_number(data["TE Thk/c_%"], "TE Thk/c_%", row_number),
            x_le=_number(data["LE_Z_Stack"], "LE_Z_Stack", row_number),
            theta_le_deg=_number(data["LE_Theta_Stack"], "LE_Theta_Stack", row_number),
            x_mid=x_mid,
            beta_mid_deg=beta_mid,
            num_points=300,
            row_number=row_number,
        ))

    if not sections:
        raise ValueError("BladeStacking.csv contains no blade sections.")
    if len(sections) > max_sections:
        raise ValueError(f"The CSV contains more than {max_sections} sections.")
    validate_sections(sections)
    return flowpath, sections


def _optional_float(row: dict[str, str], name: str) -> Optional[float]:
    value = row.get(name, "")
    if value is None or not value.strip():
        return None
    return float(value)


def _required_float(row: dict[str, str], name: str, row_number: int) -> float:
    value = row.get(name, "")
    if value is None or not value.strip():
        raise ValueError(f"CSV row {row_number}: missing value for '{name}'.")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(
            f"CSV row {row_number}: '{name}' must be numeric; got {value!r}."
        ) from exc


def read_sections(csv_path: str | Path, max_sections: int = 11) -> list[Section]:
    """Read sections from a CSV file.

    Blank rows are ignored.  Rows beginning with '#' in the first column are
    also ignored.  The CSV must be ordered from hub to shroud by mean radius.
    """

    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("The CSV file does not contain a header row.")

        fieldnames = [name.strip() for name in reader.fieldnames]
        reader.fieldnames = fieldnames
        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(
                "CSV is missing required column(s): " + ", ".join(missing)
            )

        sections: list[Section] = []
        for row_number, raw_row in enumerate(reader, start=2):
            row = {
                (key.strip() if key is not None else ""): (value or "").strip()
                for key, value in raw_row.items()
            }

            first_value = row.get(fieldnames[0], "")
            if not first_value or first_value.startswith("#"):
                continue

            if len(sections) >= max_sections:
                raise ValueError(
                    f"The CSV contains more than {max_sections} nonblank sections."
                )

            x_mid: list[float] = []
            beta_mid: list[float] = []
            for index in range(1, 4):
                x_name = f"x_mid_{index}"
                beta_name = f"beta_mid_{index}"
                x_value = _optional_float(row, x_name)
                beta_value = _optional_float(row, beta_name)
                if (x_value is None) != (beta_value is None):
                    raise ValueError(
                        f"CSV row {row_number}: {x_name} and {beta_name} "
                        "must either both be supplied or both be blank."
                    )
                if x_value is not None and beta_value is not None:
                    x_mid.append(x_value)
                    beta_mid.append(beta_value)

            num_points_value = _optional_float(row, "num_points")
            num_points = 201 if num_points_value is None else int(num_points_value)

            sections.append(
                Section(
                    r_le=_required_float(row, "r_le", row_number),
                    r_te=_required_float(row, "r_te", row_number),
                    chord=_required_float(row, "chord", row_number),
                    stagger_deg=_required_float(row, "stagger_deg", row_number),
                    beta_le_deg=_required_float(row, "beta_le_deg", row_number),
                    beta_te_deg=_required_float(row, "beta_te_deg", row_number),
                    thickness_percent=_required_float(
                        row, "thickness_percent", row_number
                    ),
                    x_le=_optional_float(row, "x_le") or 0.0,
                    theta_le_deg=_optional_float(row, "theta_le_deg") or 0.0,
                    x_mid=tuple(x_mid),
                    beta_mid_deg=tuple(beta_mid),
                    num_points=num_points,
                    row_number=row_number,
                )
            )

    if not sections:
        raise ValueError("The CSV contains no nonblank section rows.")

    validate_sections(sections)
    return sections


def validate_sections(sections: Iterable[Section]) -> None:
    """Validate geometry inputs before profile generation."""

    sections = list(sections)
    previous_mean_radius: Optional[float] = None

    for section in sections:
        prefix = f"CSV row {section.row_number}: " if section.row_number else ""

        if section.r_le <= 0.0 or section.r_te <= 0.0:
            raise ValueError(prefix + "r_le and r_te must be positive.")
        if section.chord <= 0.0:
            raise ValueError(prefix + "chord must be positive.")
        if not 0.0 < section.thickness_percent < 50.0:
            raise ValueError(prefix + "thickness_percent must lie between 0 and 50.")
        if not 0.0 < section.max_thickness_location < 1.0:
            raise ValueError(prefix + "Max Thk/c location must lie between 0 and 1.")
        if not 0.0 <= section.forward_fullness <= 1.0:
            raise ValueError(prefix + "Fwd Fullness must lie between 0 and 1.")
        if not 0.0 <= section.aft_fullness <= 1.0:
            raise ValueError(prefix + "Aft Fullness must lie between 0 and 1.")
        if not 0.0 <= section.te_thickness_percent < 100.0:
            raise ValueError(prefix + "TE Thk/c_% must lie between 0 and 100.")
        if section.num_points < 40:
            raise ValueError(prefix + "num_points must be at least 40.")

        if len(section.x_mid) != len(section.beta_mid_deg):
            raise ValueError(prefix + "x_mid and beta_mid must have equal lengths.")
        if section.x_mid:
            if any(x <= 0.0 or x >= 1.0 for x in section.x_mid):
                raise ValueError(prefix + "all x_mid values must lie between 0 and 1.")
            if any(b <= a for a, b in zip(section.x_mid, section.x_mid[1:])):
                raise ValueError(prefix + "x_mid values must be strictly increasing.")

        if previous_mean_radius is not None and section.mean_radius <= previous_mean_radius:
            raise ValueError(
                prefix
                + "sections must be ordered from hub to shroud by mean radius."
            )
        previous_mean_radius = section.mean_radius


def read_flowpath(csv_path: str | Path) -> FlowPath:
    """Read one hub/shroud flow-path definition from a CSV file."""

    required = (
        "blade_count",
        "hub_inlet_x",
        "hub_inlet_r",
        "hub_outlet_x",
        "hub_outlet_r",
        "shroud_inlet_x",
        "shroud_inlet_r",
        "shroud_outlet_x",
        "shroud_outlet_r",
    )

    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("The flow-path CSV does not contain a header row.")

        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise ValueError(
                "Flow-path CSV is missing column(s): " + ", ".join(missing)
            )

        rows = []
        for raw_row in reader:
            row = {
                (key.strip() if key is not None else ""): (value or "").strip()
                for key, value in raw_row.items()
            }
            if any(value for value in row.values()):
                rows.append(row)

    if len(rows) != 1:
        raise ValueError("The flow-path CSV must contain exactly one nonblank row.")

    row = rows[0]

    def value(name: str) -> str:
        if not row.get(name, ""):
            raise ValueError(f"Flow-path CSV: missing value for '{name}'.")
        return row[name]

    try:
        blade_count = int(float(value("blade_count")))
        numeric = {
            name: float(value(name))
            for name in required
            if name != "blade_count"
        }
    except ValueError as exc:
        raise ValueError("Flow-path CSV contains a nonnumeric value.") from exc

    units = row.get("units", "M") or "M"
    curve_type = (row.get("curve_type", "linear") or "linear").lower()
    if blade_count < 1:
        raise ValueError("blade_count must be at least 1.")
    if curve_type != "linear":
        raise ValueError("curve_type currently supports only 'linear'.")
    if units.upper() not in {"M", "MM", "CM", "IN", "FT"}:
        raise ValueError("units must be one of M, MM, CM, IN, or FT.")
    if any(numeric[name] <= 0.0 for name in ("hub_inlet_r", "hub_outlet_r", "shroud_inlet_r", "shroud_outlet_r")):
        raise ValueError("All hub and shroud radii must be positive.")

    return FlowPath(
        blade_count=blade_count,
        units=units.upper(),
        curve_type=curve_type,
        **numeric,
    )


def _camberline(
    beta_le_deg: float,
    beta_te_deg: float,
    x_mid: tuple[float, ...],
    beta_mid_deg: tuple[float, ...],
    n_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, camber-line height and dy/dx in chord coordinates."""

    x_knots = np.array((0.0, *x_mid, 1.0), dtype=float)
    beta_knots = np.deg2rad(
        np.array((beta_le_deg, *beta_mid_deg, beta_te_deg), dtype=float)
    )
    slopes = np.tan(beta_knots)

    # Cosine spacing gives useful point density near both edges.
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_side + 1)))
    yc = np.zeros_like(x)
    dydx = np.zeros_like(x)
    y_start = 0.0

    for index in range(len(x_knots) - 1):
        xa = x_knots[index]
        xb = x_knots[index + 1]
        length = xb - xa
        mask = (x >= xa) & ((x <= xb) if index == len(x_knots) - 2 else (x < xb))
        t = (x[mask] - xa) / length
        slope_a = slopes[index]
        slope_b = slopes[index + 1]

        yc[mask] = y_start + length * (
            slope_a * t + 0.5 * (slope_b - slope_a) * t**2
        )
        dydx[mask] = slope_a + (slope_b - slope_a) * t
        y_start += length * 0.5 * (slope_a + slope_b)

    return x, yc, dydx


NACA_X_MAX = 0.30
NACA_MAX_SHAPE = 0.5000592594169145
NACA_FORWARD_FULLNESS = 0.8903448243565711
NACA_AFT_FULLNESS = 0.6852775896437835


def _thickness_distribution(
    x: np.ndarray,
    thickness_percent: float,
    max_location: float,
    forward_fullness: float,
    aft_fullness: float,
) -> np.ndarray:
    """Return the half-thickness distribution used by the profile editor."""

    x_naca = np.where(
        x <= max_location,
        x * NACA_X_MAX / max_location,
        NACA_X_MAX
        + (x - max_location) * (1.0 - NACA_X_MAX) / (1.0 - max_location),
    )
    thickness = thickness_percent / 100.0
    base = 5.0 * thickness * (
        0.2969 * np.sqrt(np.maximum(x_naca, 0.0))
        - 0.1260 * x_naca
        - 0.3516 * x_naca**2
        + 0.2843 * x_naca**3
        - 0.1036 * x_naca**4
    )
    maximum = 5.0 * thickness * NACA_MAX_SHAPE
    shape = base / maximum

    forward = x <= max_location
    s_forward = x[forward] / max_location
    shape[forward] += (
        forward_fullness - NACA_FORWARD_FULLNESS
    ) * 4.0 * s_forward * (1.0 - s_forward)

    aft = x > max_location
    s_aft = (x[aft] - max_location) / (1.0 - max_location)
    shape[aft] += (
        aft_fullness - NACA_AFT_FULLNESS
    ) * 4.0 * s_aft * (1.0 - s_aft)
    return maximum * np.maximum(shape, 0.0)


def quad_camber(
    beta_le_deg: float,
    beta_te_deg: float,
    stagger_deg: float,
    thickness_percent: float,
    num_points: int = 201,
    x_mid: tuple[float, ...] = (),
    beta_mid_deg: tuple[float, ...] = (),
    max_thickness_location: float = 0.30,
    forward_fullness: float = NACA_FORWARD_FULLNESS,
    aft_fullness: float = NACA_AFT_FULLNESS,
    te_thickness_percent: float = 0.0,
    flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a profile in axial--circumferential coordinates.

    The returned coordinates are nondimensionalized by chord.  Angles are
    measured from the axial direction.  Stagger is independent of the metal
    angles.  The NACA4 thickness distribution is applied normal to the
    camberline.  If ``flip`` is true, the section is reflected about its chord
    line, exchanging the geometric orientation of the pressure and suction
    sides while leaving the chord line unchanged.
    """

    # Match the supplied quadCamber behavior: an odd request is rounded down
    # to the nearest even number before the two sides are generated.
    if num_points % 2:
        num_points -= 1
    n_side = num_points // 2
    # The input metal angles are measured from the axial direction, whereas
    # _camberline works in the local chord coordinate system.  Convert all
    # absolute metal angles to chord-relative angles before constructing the
    # profile, then rotate the completed section by the independent stagger.
    relative_beta_le = beta_le_deg - stagger_deg
    relative_beta_te = beta_te_deg - stagger_deg
    relative_beta_mid = tuple(beta - stagger_deg for beta in beta_mid_deg)

    x, yc, dydx = _camberline(
        relative_beta_le,
        relative_beta_te,
        x_mid,
        relative_beta_mid,
        n_side,
    )

    if te_thickness_percent > 0.0:
        x_search = np.linspace(max_thickness_location, 1.0, 5001)
        y_search = _thickness_distribution(
            x_search, thickness_percent, max_thickness_location,
            forward_fullness, aft_fullness,
        )
        ratio = 2.0 * y_search / x_search
        if te_thickness_percent / 100.0 > ratio[0]:
            raise ValueError(
                "Requested TE thickness exceeds the available aft-body "
                "thickness distribution."
            )
        x_cut = float(np.interp(
            te_thickness_percent / 100.0,
            ratio[::-1], x_search[::-1],
        ))
        x_edge = x_cut * 0.5 * (
            1.0 - np.cos(np.linspace(0.0, math.pi, n_side + 1))
        )
        yc = np.interp(x_edge, x, yc)
        dydx = np.interp(x_edge, x, dydx)
        x = x_edge

    theta = np.arctan(dydx)
    nx = -np.sin(theta)
    ny = np.cos(theta)

    yt = _thickness_distribution(
        x, thickness_percent, max_thickness_location,
        forward_fullness, aft_fullness,
    )

    if te_thickness_percent > 0.0:
        x /= x_cut
        yc /= x_cut
        yt /= x_cut

    suction_x = x + yt * nx
    suction_y = yc + yt * ny
    pressure_x = x - yt * nx
    pressure_y = yc - yt * ny

    # TE -> pressure surface -> LE -> suction surface -> TE.
    local_x = np.concatenate((pressure_x[:0:-1], suction_x[:-1]))
    local_y = np.concatenate((pressure_y[:0:-1], suction_y[:-1]))

    if flip:
        local_y = -local_y

    stagger = math.radians(stagger_deg)
    axial = local_x * math.cos(stagger) - local_y * math.sin(stagger)
    circumferential = local_x * math.sin(stagger) + local_y * math.cos(stagger)

    return axial, circumferential


def section_coordinates(section: Section, flip: bool = False) -> np.ndarray:
    """Generate Cartesian XYZ coordinates for one section.

    The local circumferential coordinate is treated as arc length.  The radial
    coordinate follows the chordwise coordinate from r_le to r_te.  The
    resulting points are converted to Cartesian coordinates for a machine with
    its axis along Z.
    """

    axial_nd, circumferential_nd = quad_camber(
        beta_le_deg=section.beta_le_deg,
        beta_te_deg=section.beta_te_deg,
        stagger_deg=section.stagger_deg,
        thickness_percent=section.thickness_percent,
        num_points=section.num_points,
        x_mid=section.x_mid,
        beta_mid_deg=section.beta_mid_deg,
        max_thickness_location=section.max_thickness_location,
        forward_fullness=section.forward_fullness,
        aft_fullness=section.aft_fullness,
        te_thickness_percent=section.te_thickness_percent,
        flip=flip,
    )

    axial = section.x_le + section.chord * axial_nd
    arc = section.chord * circumferential_nd

    # Use the chordwise coordinate, rather than the offset surface coordinate,
    # to define the lean.  This keeps both surfaces at the same local radius.
    chordwise = np.clip(
        axial_nd * math.cos(math.radians(section.stagger_deg))
        + circumferential_nd * math.sin(math.radians(section.stagger_deg)),
        0.0,
        1.0,
    )
    radius = section.r_le + chordwise * (section.r_te - section.r_le)

    theta = np.deg2rad(section.theta_le_deg) + arc / radius
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = axial
    return np.column_stack((x, y, z))


def write_curve_file(
    sections: Iterable[Section],
    output_path: str | Path,
    decimals: int = 12,
    flip: bool = False,
) -> None:
    """Write all sections to one TurboGrid .curve file."""

    sections = list(sections)
    validate_sections(sections)
    path = Path(output_path)

    with path.open("w", encoding="utf-8", newline="\n") as file:
        for index, section in enumerate(sections, start=1):
            file.write(
                f"# Section {index}: "
                f"r_le={section.r_le:.8g}, r_te={section.r_te:.8g}\n"
            )
            coordinates = section_coordinates(section, flip=flip)
            for x_value, y_value, z_value in coordinates:
                file.write(
                    f"{x_value:.{decimals}e} "
                    f"{y_value:.{decimals}e} "
                    f"{z_value:.{decimals}e}\n"
                )


def _section_le_te_points(section: Section) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return LE and TE centerline points as (axial, radius)."""

    stagger = math.radians(section.stagger_deg)
    x_te = section.x_le + section.chord * math.cos(stagger)
    return (section.x_le, section.r_le), (x_te, section.r_te)


def _linear_curve_points(
    inlet: tuple[float, float],
    le: tuple[float, float],
    te: tuple[float, float],
    outlet: tuple[float, float],
    points_per_segment: int = 25,
) -> np.ndarray:
    """Return a piecewise-linear curve through four ordered points."""

    control_points = np.asarray([inlet, le, te, outlet], dtype=float)
    curves = []
    for start, end in zip(control_points[:-1], control_points[1:]):
        curves.append(
            np.linspace(start, end, points_per_segment, endpoint=False)
        )
    curves.append(control_points[-1][None, :])
    return np.vstack(curves)


def write_flowpath_files(
    sections: list[Section],
    flowpath: FlowPath,
    blade_curve_path: str | Path,
    output_directory: str | Path | None = None,
    points_per_segment: int = 25,
) -> tuple[Path, Path, Path]:
    """Write hub.curve, shroud.curve, and a TurboGrid .inf file.

    The radial coordinate is written as Cartesian X with Y=0, matching the
    blade-coordinate convention used by :func:`section_coordinates` when the
    circumferential angle is zero.
    """

    if len(sections) < 2:
        raise ValueError("At least two blade sections are required for hub/shroud files.")
    if points_per_segment < 2:
        raise ValueError("points_per_segment must be at least 2.")

    blade_curve_path = Path(blade_curve_path)
    directory = Path(output_directory) if output_directory else blade_curve_path.parent
    directory.mkdir(parents=True, exist_ok=True)

    hub_le, hub_te = _section_le_te_points(sections[0])
    shroud_le, shroud_te = _section_le_te_points(sections[-1])

    hub_points = _linear_curve_points(
        (flowpath.hub_inlet_x, flowpath.hub_inlet_r),
        hub_le,
        hub_te,
        (flowpath.hub_outlet_x, flowpath.hub_outlet_r),
        points_per_segment,
    )
    shroud_points = _linear_curve_points(
        (flowpath.shroud_inlet_x, flowpath.shroud_inlet_r),
        shroud_le,
        shroud_te,
        (flowpath.shroud_outlet_x, flowpath.shroud_outlet_r),
        points_per_segment,
    )

    hub_path = directory / "hub.curve"
    shroud_path = directory / "shroud.curve"
    inf_path = directory / (blade_curve_path.stem + ".inf")

    def write_meridional(path: Path, name: str, points: np.ndarray) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for axial, radius in points:
                # Axis of rotation is Z: X=radius, Y=0, Z=axial.
                file.write(f"{radius:.12e} 0.000000000000e+00 {axial:.12e}\n")

    write_meridional(hub_path, "Hub", hub_points)
    write_meridional(shroud_path, "Shroud", shroud_points)

    with inf_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("!====== Generated by turbogrid_profile_generator.py ======\n")
        file.write("Axis of Rotation: Z\n")
        # Blade sets are the repeated blade sets around the full circumference.
        # With no splitters, there is one blade per bladeset.
        file.write(f"Number of Blade Sets: {flowpath.blade_count}\n")
        file.write("Number of Blades Per Set: 1\n")
        file.write(f"Geometry Units: {flowpath.units}\n")
        file.write("Blade 0 LE: EllipseEnd\n")
        file.write("Blade 0 TE: CutOffEnd\n")
        file.write(f"Hub Data File: {hub_path.name}\n")
        file.write(f"Shroud Data File: {shroud_path.name}\n")
        file.write(f"Profile Data File: {blade_curve_path.name}\n")

    return hub_path, shroud_path, inf_path


def _plot_sections(
    sections: list[Section], output_path: str | Path, flip: bool = False
) -> None:
    """Create an optional diagnostic projection plot."""

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for index, section in enumerate(sections, start=1):
        xyz = section_coordinates(section, flip=flip)

        # With the machine axis along Z, the physical radius is sqrt(X^2+Y^2),
        # not X alone.  Recover local circumferential arc length from the
        # unwrapped polar angle so the second plot is independent of absolute
        # circumferential position.
        radius = np.hypot(xyz[:, 0], xyz[:, 1])
        theta = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        theta_le = math.radians(section.theta_le_deg)
        circumferential_arc = radius * (theta - theta_le)

        axes[0].plot(xyz[:, 2], radius, label=f"Section {index}")
        axes[1].plot(xyz[:, 2], circumferential_arc, label=f"Section {index}")

    axes[0].set_xlabel("Axial coordinate Z")
    axes[0].set_ylabel("Radial coordinate r")
    axes[0].set_title("Axial-radial projection")
    axes[1].set_xlabel("Axial coordinate Z")
    axes[1].set_ylabel("Local circumferential arc length")
    axes[1].set_title("Axial-circumferential projection")
    axes[0].axis("equal")
    axes[1].axis("equal")
    axes[0].legend()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def generate_outputs(
    csv_path: str | Path,
    output_directory: str | Path,
    flip: bool,
    create_plot: bool,
) -> list[Path]:
    """Generate all TurboGrid files selected through the GUI."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    flowpath, sections = read_blade_stacking(csv_path)

    blade_path = output_directory / "blade.curve"
    write_curve_file(sections, blade_path, flip=flip)
    hub_path, shroud_path, inf_path = write_flowpath_files(
        sections,
        flowpath,
        blade_path,
        output_directory=output_directory,
    )
    outputs = [blade_path, hub_path, shroud_path, inf_path]

    if create_plot:
        plot_path = output_directory / "blade.png"
        _plot_sections(sections, plot_path, flip=flip)
        outputs.append(plot_path)

    return outputs


class StackingGui:
    """Small file-selection GUI for the blade-stacking generator."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("bg26: Blade Staking Curve File Generator")
        self.root.geometry("720x250")
        self.root.resizable(False, False)

        self.csv_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.flip_var = tk.BooleanVar(value=False)
        self.plot_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Select an input file and output folder.")

        self._build()

    def _build(self):
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="BladeStacking.csv:").grid(
            row=0, column=0, padx=(0, 8), pady=6, sticky="w"
        )
        ttk.Entry(frame, textvariable=self.csv_var, width=65).grid(
            row=0, column=1, pady=6, sticky="ew"
        )
        ttk.Button(frame, text="Browse...", command=self._browse_csv).grid(
            row=0, column=2, padx=(8, 0), pady=6
        )

        ttk.Label(frame, text="Output folder:").grid(
            row=1, column=0, padx=(0, 8), pady=6, sticky="w"
        )
        ttk.Entry(frame, textvariable=self.output_var, width=65).grid(
            row=1, column=1, pady=6, sticky="ew"
        )
        ttk.Button(frame, text="Browse...", command=self._browse_output).grid(
            row=1, column=2, padx=(8, 0), pady=6
        )

        options = ttk.LabelFrame(frame, text="Options")
        options.grid(row=2, column=0, columnspan=3, pady=(10, 6), sticky="ew")
        ttk.Checkbutton(
            options, text="Flip profiles", variable=self.flip_var
        ).pack(side="left", padx=12, pady=6)
        ttk.Checkbutton(
            options, text="Create diagnostic plot", variable=self.plot_var
        ).pack(side="left", padx=12, pady=6)

        ttk.Button(frame, text="Generate TurboGrid Files", command=self._generate).grid(
            row=3, column=0, columnspan=3, pady=(8, 4)
        )
        ttk.Label(frame, textvariable=self.status_var).grid(
            row=4, column=0, columnspan=3, pady=4, sticky="w"
        )

    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Select BladeStacking.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.csv_var.set(path)
            if not self.output_var.get():
                self.output_var.set(str(Path(path).parent))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_var.set(path)

    def _generate(self):
        csv_path = self.csv_var.get().strip()
        output_directory = self.output_var.get().strip()
        if not csv_path or not Path(csv_path).is_file():
            messagebox.showerror("Input error", "Select a valid BladeStacking.csv file.")
            return
        if not output_directory:
            messagebox.showerror("Output error", "Select an output folder.")
            return

        try:
            outputs = generate_outputs(
                csv_path,
                output_directory,
                flip=self.flip_var.get(),
                create_plot=self.plot_var.get(),
            )
            if self.plot_var.get():
                os.startfile(outputs[-1])
        except Exception as exc:
            messagebox.showerror("Generation failed", str(exc))
            self.status_var.set("Generation failed.")
            return

        self.status_var.set(f"Generated {len(outputs)} files in {output_directory}")
        messagebox.showinfo(
            "Generation complete",
            "Generated:\n" + "\n".join(path.name for path in outputs),
        )


def main() -> None:
    root = tk.Tk()
    StackingGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
