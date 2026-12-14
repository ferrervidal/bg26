#!/usr/bin/env python3
"""Interactive turbine-blade profile editor and panel-solver interface.

The program expects the panel solver file to be in the same
directory.  It opens a Tkinter GUI containing:

* LE and TE metal angles;
* inlet flow angle for incidence studies;
* cascade solidity and Reynolds number;
* a NACA 4-digit maximum-thickness input;
* an interactive quadCamber metal-angle distribution and parameterized thickness distribution;
* a button for running the panel solution;
* a button for appending the profile definition to ``Profiles.csv``.

The camber distribution is defined by fixed LE and TE metal angles and an
editable set of intermediate (x/c, beta) knots. Each interval uses the
quadCamber piecewise-quadratic construction. Thickness is based on the direct
NACA 4-digit equation, with controls for maximum-thickness location and
forward/aft fullness.
"""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np


def load_cascade_class():
    """Load Cascade from panel(2).py or a nearby compatible panel file."""

    here = Path(__file__).resolve().parent
    candidates = [
        here / "panel.py",
        here / "bg26_panel.py",
    ]

    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("panel_backend", path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.Cascade

    names = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(
        f"Could not find a panel solver. Expected one of: {names}"
    )


def cubic_bezier(control_points: np.ndarray, parameter: np.ndarray) -> np.ndarray:
    """Evaluate a cubic Bezier curve."""

    p0, p1, p2, p3 = control_points
    t = parameter[:, None]
    return (
        (1.0 - t) ** 3 * p0
        + 3.0 * (1.0 - t) ** 2 * t * p1
        + 3.0 * (1.0 - t) * t**2 * p2
        + t**3 * p3
    )


def naca4_half_thickness(x: np.ndarray, max_thickness_pct: float) -> np.ndarray:
    """Return the NACA 4-digit half-thickness distribution."""

    thickness = max_thickness_pct / 100.0
    return 5.0 * thickness * (
        0.2969 * np.sqrt(np.maximum(x, 0.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )


NACA_X_MAX = 0.30
NACA_MAX_SHAPE = float(
    naca4_half_thickness(np.array([NACA_X_MAX]), 100.0)[0]
)
NACA_FORWARD_FULLNESS = float(
    naca4_half_thickness(np.array([NACA_X_MAX / 2.0]), 100.0)[0]
    / NACA_MAX_SHAPE
)
NACA_AFT_FULLNESS = float(
    naca4_half_thickness(np.array([(NACA_X_MAX + 1.0) / 2.0]), 100.0)[0]
    / NACA_MAX_SHAPE
)


def thickness_distribution(
    x: np.ndarray,
    max_thickness_pct: float,
    max_location: float,
    forward_fullness: float,
    aft_fullness: float,
):
    """Return half-thickness with direct NACA-based shape controls."""

    x = np.asarray(x, dtype=float)
    x_naca = np.where(
        x <= max_location,
        x * NACA_X_MAX / max_location,
        NACA_X_MAX
        + (x - max_location) * (1.0 - NACA_X_MAX) / (1.0 - max_location),
    )
    base = naca4_half_thickness(x_naca, max_thickness_pct)
    max_thickness = naca4_half_thickness(
        np.array([NACA_X_MAX]), max_thickness_pct
    )[0]
    shape = base / max_thickness

    forward = x <= max_location
    s_forward = np.zeros_like(x)
    s_forward[forward] = x[forward] / max_location
    shape[forward] += (
        forward_fullness - NACA_FORWARD_FULLNESS
    ) * 4.0 * s_forward[forward] * (1.0 - s_forward[forward])

    aft = x > max_location
    s_aft = np.zeros_like(x)
    s_aft[aft] = (x[aft] - max_location) / (1.0 - max_location)
    shape[aft] += (
        aft_fullness - NACA_AFT_FULLNESS
    ) * 4.0 * s_aft[aft] * (1.0 - s_aft[aft])

    return max_thickness * np.maximum(shape, 0.0)


def resample_bezier(control_points: np.ndarray, n_points: int = 401):
    """Return a Bezier curve resampled at monotonically increasing x."""

    parameter = np.linspace(0.0, 1.0, n_points)
    points = cubic_bezier(control_points, parameter)
    order = np.argsort(points[:, 0])
    points = points[order]

    x_unique, unique_indices = np.unique(points[:, 0], return_index=True)
    y_unique = points[unique_indices, 1]
    x_uniform = np.linspace(0.0, 1.0, n_points)
    y_uniform = np.interp(x_uniform, x_unique, y_unique)
    return x_uniform, y_uniform


def quad_camber_distribution(
    beta_le_deg: float,
    beta_te_deg: float,
    camber_points: np.ndarray,
    x: np.ndarray,
):
    """Evaluate the quadCamber camber line at the requested chord locations."""

    points = np.asarray(camber_points, dtype=float)
    if points.size:
        x_knots = np.concatenate(([0.0], points[:, 0], [1.0]))
        beta_knots = np.concatenate(
            ([beta_le_deg], points[:, 1], [beta_te_deg])
        )
    else:
        x_knots = np.array([0.0, 1.0])
        beta_knots = np.array([beta_le_deg, beta_te_deg])

    slope_knots = np.tan(np.deg2rad(beta_knots))
    yc = np.zeros_like(x, dtype=float)
    dydx = np.zeros_like(x, dtype=float)
    y_start = 0.0

    for n in range(len(x_knots) - 1):
        xa, xb = x_knots[n], x_knots[n + 1]
        length = xb - xa
        is_last = n == len(x_knots) - 2
        segment = (x >= xa) & ((x <= xb) if is_last else (x < xb))
        t = (x[segment] - xa) / length
        slope_a, slope_b = slope_knots[n], slope_knots[n + 1]
        yc[segment] = y_start + length * (
            slope_a * t + 0.5 * (slope_b - slope_a) * t**2
        )
        dydx[segment] = slope_a + (slope_b - slope_a) * t
        y_start += length * 0.5 * (slope_a + slope_b)

    return yc, dydx


def generate_profile(
    beta_le_deg: float,
    beta_te_deg: float,
    max_thickness_pct: float,
    camber_points: np.ndarray,
    max_thickness_location: float,
    forward_fullness: float,
    aft_fullness: float,
    te_thickness: float,
    n_points: int = 300,
):
    """Generate a closed profile with ``n_points`` total coordinates.

    The point-count convention matches ``quadCamber``: an even total count is
    split equally between the pressure and suction sides, with the leading
    edge shared by both sides and the trailing-edge point appearing once in
    the closed profile.
    """

    if n_points < 8 or n_points % 2:
        raise ValueError("n_points must be an even integer of at least 8.")

    # Cosine spacing matches quadCamber and gives adequate resolution near
    # the leading and trailing edges.
    n_side = n_points // 2
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_side + 1)))
    thickness_fraction = thickness_distribution(
        x,
        max_thickness_pct,
        max_thickness_location,
        forward_fullness,
        aft_fullness,
    )

    yc, dydx = quad_camber_distribution(
        beta_le_deg, beta_te_deg, camber_points, x
    )

    if max_thickness_pct <= 0.0:
        raise ValueError("Maximum thickness must be positive.")
    thickness_fraction = np.maximum(thickness_fraction, 0.0)

    if te_thickness < 0.0 or te_thickness >= 1.0:
        raise ValueError("Trailing-edge thickness must lie between 0 and 1.")

    theta = np.arctan(dydx)
    nx = -np.sin(theta)
    ny = np.cos(theta)
    yt = thickness_fraction

    suction_x = x + yt * nx
    suction_y = yc + yt * ny
    pressure_x = x - yt * nx
    pressure_y = yc - yt * ny

    # The panel code expects TE -> pressure surface -> LE -> suction surface.
    if te_thickness == 0.0:
        profile_x = np.concatenate((pressure_x[:0:-1], suction_x[:-1]))
        profile_y = np.concatenate((pressure_y[:0:-1], suction_y[:-1]))
    else:
        # Find the aft location at which the full thickness reaches the
        # requested cut-off thickness. The final profile is then normalized
        # so the cut-off edge remains at x/c = 1.
        x_search = np.linspace(max_thickness_location, 1.0, 5001)
        y_search = thickness_distribution(
            x_search, max_thickness_pct, max_thickness_location,
            forward_fullness, aft_fullness,
        )
        full_thickness_ratio = 2.0 * y_search / x_search
        if te_thickness > full_thickness_ratio[0]:
            raise ValueError(
                "Requested TE thickness exceeds the available aft-body "
                "thickness distribution."
            )
        x_cut = float(np.interp(
            te_thickness,
            full_thickness_ratio[::-1],
            x_search[::-1],
        ))

        # Resample both surfaces on the retained chord so the requested
        # default point count is preserved after the cut-off.
        x_edge = x_cut * 0.5 * (
            1.0 - np.cos(np.linspace(0.0, np.pi, n_side + 1))
        )
        pressure_x = np.interp(x_edge, x, pressure_x)
        pressure_y = np.interp(x_edge, x, pressure_y)
        suction_x = np.interp(x_edge, x, suction_x)
        suction_y = np.interp(x_edge, x, suction_y)
        profile_x = np.concatenate((pressure_x[:0:-1], suction_x[:-1]))
        profile_y = np.concatenate((pressure_y[:0:-1], suction_y[:-1]))
        profile_x /= x_cut
        profile_y /= x_cut

    return profile_x, profile_y, x, yc, thickness_fraction


class ProfileEditor:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Turbine Blade Profile Editor")
        self.root.geometry("1100x800")

        self.Cascade = load_cascade_class()

        self.camber_points = np.empty((0, 2), dtype=float)

        self.entries: dict[str, ttk.Entry] = {}
        self._build_inputs()
        self._build_plots()
        self._build_buttons()
        self.redraw_editor()

    def _build_inputs(self):
        frame = ttk.Frame(self.root)
        frame.pack(fill="x", padx=8, pady=8)

        groups = [
            (
                "Velocity triangles",
                [
                    ("beta_le", "LE beta [deg]", "50.0"),
                    ("beta_te", "TE beta [deg]", "30.0"),
                ],
            ),
            (
                "Blade geometry",
                [
                    ("solidity", "Solidity", "1.5"),
                    ("max_thickness", "NACA max thickness [%]", "8.0"),
                    ("max_thickness_location", "Max thickness x/c", "0.30"),
                    ("forward_fullness", "Forward fullness", f"{NACA_FORWARD_FULLNESS:.3f}"),
                    ("aft_fullness", "Aft fullness", f"{NACA_AFT_FULLNESS:.3f}"),
                    ("te_thickness", "TE thickness [% chord]", "0.40"),
                ],
            ),
            (
                "Boundary conditions",
                [
                    ("alpha_in", "Inlet flow angle [deg]", "0.0"),
                    ("reynolds", "Reynolds number", "1.0e6"),
                ],
            ),
        ]

        for column, (title, definitions) in enumerate(groups):
            group = ttk.LabelFrame(frame, text=title)
            group.grid(row=0, column=column, padx=4, pady=0, sticky="nsew")

            definition_columns = (
                (definitions[:3], definitions[3:])
                if title == "Blade geometry"
                else (definitions,)
            )
            for subcolumn, column_definitions in enumerate(definition_columns):
                for row, (name, label, default) in enumerate(column_definitions):
                    cell = ttk.Frame(group)
                    cell.grid(
                        row=row, column=subcolumn, padx=8, pady=3, sticky="w"
                    )
                    ttk.Label(cell, text=label).pack(side="left")
                    entry = ttk.Entry(cell, width=12)
                    entry.insert(0, default)
                    entry.pack(side="left", padx=(4, 0))
                    entry.bind(
                        "<Return>",
                        lambda _event, key=name: self._input_return(key),
                    )
                    self.entries[name] = entry
                group.columnconfigure(subcolumn, weight=1)

        for column in range(3):
            frame.columnconfigure(column, weight=1)

    def _input_return(self, key: str):
        """Apply an input change entered with Return."""

        self.redraw_editor()

    def _build_plots(self):
        self.figure = Figure(figsize=(10.5, 6.5), dpi=100)
        self.ax_camber = self.figure.add_subplot(1, 2, 1)
        self.ax_thickness = self.figure.add_subplot(1, 2, 2)
        self.figure.subplots_adjust(bottom=0.12, top=0.93, wspace=0.28)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.mpl_connect("button_press_event", self._plot_click)

    def _build_buttons(self):
        frame = ttk.Frame(self.root)
        frame.pack(fill="x", padx=8, pady=8)

        ttk.Button(frame, text="Panel Solve", command=self.panel_solve).pack(
            side="left", padx=4
        )

        ttk.Button(frame, text="Write Profile", command=self.write_profile).pack(
            side="left", padx=4
        )

        ttk.Label(frame, text="Profile name:").pack(side="left", padx=(20, 4))
        self.profile_name = ttk.Entry(frame, width=24)
        self.profile_name.insert(0, "profile_name")
        self.profile_name.pack(side="left", padx=4)

    def _read_inputs(self):
        try:
            values = {
                "beta_le": float(self.entries["beta_le"].get()),
                "beta_te": float(self.entries["beta_te"].get()),
                "alpha_in": float(self.entries["alpha_in"].get()),
                "solidity": float(self.entries["solidity"].get()),
                "reynolds": float(self.entries["reynolds"].get()),
                "max_thickness": float(self.entries["max_thickness"].get()),
                "max_thickness_location": float(
                    self.entries["max_thickness_location"].get()
                ),
                "forward_fullness": float(
                    self.entries["forward_fullness"].get()
                ),
                "aft_fullness": float(self.entries["aft_fullness"].get()),
                "te_thickness": 0.01 * float(self.entries["te_thickness"].get()),
            }
        except ValueError as exc:
            raise ValueError("All inputs must be numeric.") from exc

        if values["solidity"] <= 0.0:
            raise ValueError("Solidity must be positive.")
        if values["reynolds"] <= 0.0:
            raise ValueError("Reynolds number must be positive.")
        if values["max_thickness"] <= 0.0:
            raise ValueError("Maximum thickness must be positive.")
        if not 0.0 < values["max_thickness_location"] < 1.0:
            raise ValueError("Maximum-thickness location must lie between 0 and 1.")
        if not 0.0 <= values["forward_fullness"] <= 1.0:
            raise ValueError("Forward fullness must lie between 0 and 1.")
        if not 0.0 <= values["aft_fullness"] <= 1.0:
            raise ValueError("Aft fullness must lie between 0 and 1.")
        if not 0.0 <= values["te_thickness"] < 1.0:
            raise ValueError("Trailing-edge thickness must lie between 0 and 100% of chord.")
        return values

    def _plot_click(self, event):
        if event.inaxes is not self.ax_camber:
            return
        if event.xdata is None or event.ydata is None:
            return

        x_click = float(np.clip(event.xdata, 0.01, 0.99))
        beta_click = float(event.ydata)
        if event.button == 1:
            if self.camber_points.size and np.min(
                np.abs(self.camber_points[:, 0] - x_click)
            ) < 0.015:
                return
            self.camber_points = np.vstack((
                self.camber_points, [x_click, beta_click]
            ))
            self.camber_points = self.camber_points[
                np.argsort(self.camber_points[:, 0])
            ]
        elif event.button == 3 and self.camber_points.size:
            distances = np.hypot(
                self.camber_points[:, 0] - x_click,
                self.camber_points[:, 1] - beta_click,
            )
            nearest = int(np.argmin(distances))
            y_radius = max(1.0, 0.04 * self._camber_y_span())
            if (
                abs(self.camber_points[nearest, 0] - x_click) <= 0.035
                and abs(self.camber_points[nearest, 1] - beta_click) <= y_radius
            ):
                self.camber_points = np.delete(self.camber_points, nearest, axis=0)
        else:
            return
        self.redraw_editor()

    def _camber_y_span(self):
        try:
            values = self._read_inputs()
            angles = [values["beta_le"], values["beta_te"]]
        except ValueError:
            angles = [0.0, 5.0]
        if self.camber_points.size:
            angles.extend(self.camber_points[:, 1])
        return max(10.0, max(angles) - min(angles))

    def redraw_editor(self):
        try:
            values = self._read_inputs()
        except ValueError:
            values = {}

        self.ax_camber.clear()
        self.ax_thickness.clear()

        try:
            beta_le = values["beta_le"]
            beta_te = values["beta_te"]
            max_thickness = values["max_thickness"]
            max_location = values["max_thickness_location"]
            forward_fullness = values["forward_fullness"]
            aft_fullness = values["aft_fullness"]
            te_thickness = values["te_thickness"]
        except (KeyError, TypeError):
            beta_le, beta_te = 0.0, 5.0
            max_thickness = 8.0
            max_location = NACA_X_MAX
            forward_fullness = NACA_FORWARD_FULLNESS
            aft_fullness = NACA_AFT_FULLNESS
            te_thickness = 0.004
        x_plot = np.linspace(0.0, 1.0, 401)
        _, slope_plot = quad_camber_distribution(
            beta_le, beta_te, self.camber_points, x_plot
        )
        beta_plot = np.rad2deg(np.arctan(slope_plot))
        beta_knots = np.concatenate(
            ([beta_le], self.camber_points[:, 1], [beta_te])
        )

        self.ax_camber.plot(x_plot, beta_plot, "b-")
        self.ax_camber.plot([0.0, 1.0], [beta_le, beta_te], "o", color="tab:green")
        if self.camber_points.size:
            self.ax_camber.plot(
                self.camber_points[:, 0], self.camber_points[:, 1],
                "o", color="tab:red"
            )
        self.ax_camber.set_title("Camber-line metal-angle distribution")
        self.ax_camber.set_xlabel("Fractional chord, x/c")
        self.ax_camber.set_ylabel("Camber-line beta [deg]")
        self.ax_camber.set_xlim(0.0, 1.0)
        beta_min = np.min(beta_knots)
        beta_max = np.max(beta_knots)
        margin = max(2.0, 0.12 * (beta_max - beta_min))
        self.ax_camber.set_ylim(beta_min - margin, beta_max + margin)
        self.ax_camber.grid(True, alpha=0.3)
        self.ax_camber.text(
            0.02, 0.98,
            "Left click: add point    Right click: remove point",
            transform=self.ax_camber.transAxes,
            ha="left", va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

        profile_x, profile_y, *_ = generate_profile(
            beta_le,
            beta_te,
            max_thickness,
            self.camber_points,
            max_location,
            forward_fullness,
            aft_fullness,
            te_thickness,
        )
        self.ax_thickness.plot(profile_x, profile_y, "b-")
        self.ax_thickness.set_title("Generated airfoil profile")
        self.ax_thickness.set_xlabel("Fractional chord, x/c")
        self.ax_thickness.set_ylabel("Camber-normal coordinate, y/c")
        self.ax_thickness.set_xlim(0.0, 1.0)
        y_min = np.min(profile_y)
        y_max = np.max(profile_y)
        y_margin = max(0.005, 0.12 * (y_max - y_min))
        self.ax_thickness.set_ylim(y_min - y_margin, y_max + y_margin)
        self.ax_thickness.set_aspect("equal", adjustable="box")
        self.ax_thickness.grid(True, alpha=0.3)

        self.canvas.draw_idle()

    def _profile(self, te_thickness_override=None):
        values = self._read_inputs()
        te_thickness = (
            values["te_thickness"]
            if te_thickness_override is None
            else te_thickness_override
        )
        return values, generate_profile(
            values["beta_le"],
            values["beta_te"],
            values["max_thickness"],
            self.camber_points,
            values["max_thickness_location"],
            values["forward_fullness"],
            values["aft_fullness"],
            te_thickness,
        )

    def panel_solve(self):
        try:
            # The simple panel method uses a sharp-TE aerodynamic surrogate.
            # The finite TE remains in the profile written for CFD/TurboGrid.
            values, profile = self._profile(te_thickness_override=0.0)
            profile_x, profile_y = profile[:2]
            cascade = self.Cascade(
                (profile_x, profile_y), solidity=values["solidity"]
            )
            cascade.calculate_pot(values["alpha_in"])
            cascade.calculate_BL(values["reynolds"])
            cascade.output()
        except Exception as exc:
            messagebox.showerror("Panel solve failed", str(exc))

    def write_profile(self):
        try:
            values, _profile = self._profile()
            name = self.profile_name.get().strip() or "profile_name"
            path = Path.cwd() / "Profiles.csv"

            row = {
                "profile_name": name,
                "beta_le_deg": values["beta_le"],
                "beta_te_deg": values["beta_te"],
                "max_thickness_pct": values["max_thickness"],
                "max_thickness_location": values["max_thickness_location"],
                "forward_fullness": values["forward_fullness"],
                "aft_fullness": values["aft_fullness"],
                "te_thickness_pct_chord": 100.0 * values["te_thickness"],
                "camber_points": ";".join(
                    f"{x:.8g}:{beta:.8g}"
                    for x, beta in self.camber_points
                ),
            }
            fieldnames = list(row.keys())
            file_exists = path.exists() and path.stat().st_size > 0

            with path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)

            messagebox.showinfo("Profile written", f"Profile appended to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Profile write failed", str(exc))


def main():
    root = tk.Tk()
    ProfileEditor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
