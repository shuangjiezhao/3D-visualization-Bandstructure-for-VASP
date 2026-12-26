"""Tests for the three scripts. Run with: python3 -m pytest tests"""
import contextlib
import io
import os
import re
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example"
sys.path.insert(0, str(ROOT))

try:
    import tkinter  # noqa: F401
except ImportError:  # the k-point generator itself does not need a window
    sys.modules["tkinter"] = types.ModuleType("tkinter")
    sys.modules["tkinter"].filedialog = sys.modules["tkinter"].messagebox = None

import kpoints_grid
import kpoints_gui_weighted as generator


# ---------- visualization.py ----------

def valence(kx, ky):
    """Band with its maximum of -0.5 eV at Gamma"""
    return -0.5 - (2 - np.cos(2 * np.pi * kx) - np.cos(2 * np.pi * ky)) / 2


def visualize(folder, kx, ky, homo, lumo, draw=False, **settings):
    """Run visualization.py on the given bands and return its variables and printed text"""
    for name, data in zip(("KX", "KY", "BAND_HOMO", "BAND_LUMO"), (kx, ky, homo, lumo)):
        np.savetxt(folder / f"{name}.grd", np.ravel(data), fmt="%.8f")
    head, body = (ROOT / "visualization.py").read_text(encoding="utf-8").split("# Load data files", 1)
    for name, value in {"GUI_MODE": False, "INTERPOLATION_FACTOR": 4, **settings}.items():
        head, found = re.subn(rf"(?m)^(\s*){name} = [^#\n]*", rf"\g<1>{name} = {value!r}  ", head)
        assert found, name
    if not draw:
        body = body.split("# Create separate publication-quality figures")[0]
    variables, printed, cwd = {"__name__": "__main__"}, io.StringIO(), os.getcwd()
    os.chdir(folder)
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(head + "# Load data files" + body, "visualization.py", "exec"), variables)
    finally:
        os.chdir(cwd)
    return variables, printed.getvalue()


def error(variables):
    """Largest distance between the drawn valence surface and the exact band, in eV"""
    kx, ky = variables["kx_mesh"], variables["ky_mesh"]
    return np.abs(variables["VBM_mesh"] - valence(kx, ky)).max()


def mesh(nx, ny, kx_max=0.5, ky_max=0.5):
    return np.meshgrid(np.linspace(0, kx_max, nx), np.linspace(0, ky_max, ny))


def mesh_with_cone():
    base, cone = mesh(11, 11), np.meshgrid(np.linspace(0.29, 0.36, 11), np.linspace(0.29, 0.36, 11))
    return [np.concatenate((b.ravel(), c.ravel())) for b, c in zip(base, cone)]


def test_surfaces_are_not_shifted_and_reach_gamma(tmp_path):
    kx, ky = mesh(11, 11)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky))
    assert v["kx_mesh"].min() == 0 and v["kx_mesh"].max() == 0.5
    assert v["VBM_mesh"][0, 0] == pytest.approx(-0.5, abs=1e-6)
    assert v["original_gap"] == pytest.approx(1.0, abs=1e-6)
    assert error(v) < 0.008


@pytest.mark.parametrize("method", [0, 1, 2, 3])
def test_long_mesh_keeps_its_shape(tmp_path, method):
    kx, ky = mesh(30, 10, kx_max=1.0)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), SMOOTHING_METHOD=method)
    assert v["kx_original"].shape == (10, 30)
    assert error(v) < 0.02


@pytest.mark.parametrize("method", [1, 2, 3])
@pytest.mark.parametrize("points", [242, 241])  # 241 is prime, so it has no 2D factorization
def test_mesh_with_refined_region(tmp_path, method, points):
    kx, ky = (k[:points] for k in mesh_with_cone())
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), SMOOTHING_METHOD=method)
    assert min(v["kx_mesh"].shape) > 50
    assert error(v) < 0.008


def test_uneven_mesh_in_any_order_keeps_all_computed_points(tmp_path):
    lines = np.array([0, 0.1, 0.2, 0.3, 0.32, 1 / 3, 0.35, 0.4, 0.5])
    kx, ky = (k.ravel() for k in np.meshgrid(lines, lines, indexing="ij"))
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), SMOOTHING_METHOD=0)
    assert np.allclose(v["kx_mesh"][0, ::4], lines, atol=1e-7)
    assert np.allclose(v["VBM_mesh"][::4, ::4], valence(*np.meshgrid(lines, lines)), atol=1e-6)


def test_skewed_mesh_has_no_energies_outside_the_data(tmp_path):
    i, j = mesh(9, 9)
    kx, ky = i + j / 2, j * np.sqrt(3) / 2
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), SMOOTHING_METHOD=0)
    assert v["kx_original"].shape == (9, 9)
    assert np.isnan(v["VBM_mesh"][0, -1]) and np.isnan(v["VBM_mesh"][-1, 0])


def test_ticks_and_labels(tmp_path):
    kx, ky = mesh(5, 5)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky))
    ticks, labels = v["create_ticks"], v["format_ticks"]
    assert labels(ticks(-0.8, 0.8, 0.3), 1) == ["-0.6", "-0.3", "0.0", "0.3", "0.6"]
    assert labels(ticks(-0.5, 0.7, 0.2), 1) == ["-0.4", "-0.2", "0.0", "0.2", "0.4", "0.6"]
    assert labels(ticks(-0.5, 0.5, 0.25), 1) == ["-0.50", "-0.25", "0.00", "0.25", "0.50"]
    assert len(ticks(0.28, 0.38, 0.1)) >= 3
    assert len(ticks(-8, 8, 0.3)) <= 16
    assert all(float(text) == pytest.approx(t) for t in [ticks(-0.31, 0.47)] for text, t in zip(labels(t, 1), t))


def drawn_corners(v, elev=25, azim=45):
    """Draw the plot and return the axes and the corners of the valence and conduction surfaces"""
    surfaces, collection = [], v["Poly3DCollection"]

    def record(polygons, **kwargs):
        surfaces.append(np.concatenate(polygons))
        return collection(polygons, **kwargs)
    v["Poly3DCollection"] = record
    ax = v["plt"].figure().add_subplot(111, projection="3d")
    with contextlib.redirect_stdout(io.StringIO()):
        v["setup_publication_subplot"](ax, elev, azim)
    return ax, surfaces


def test_drawn_surface_keeps_the_tip_and_the_ranges(tmp_path):
    kx, ky = mesh(12, 12)
    v, printed = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), INTERPOLATION_FACTOR=40,
                           KX_RANGE=(0.0, 0.3), Z_RANGE=(-0.9, 0.9))
    ax, (corners, _) = drawn_corners(v)
    x, z = corners[:, 0], corners[:, 2]
    assert x.min() == 0 and x.max() <= 0.3 + 1e-9
    assert z.max() == pytest.approx(-0.5, abs=1e-6)
    assert z.min() >= -0.9
    assert ax.get_xlabel() == v["K_LABELS"]["fractional"][0]


def test_surfaces_are_cut_exactly_at_the_limits(tmp_path):
    kx, ky = mesh(12, 12)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), Z_RANGE=(-0.9, 0.9))
    ax, (valence_corners, conduction_corners) = drawn_corners(v)
    assert valence_corners[:, 2].min() == -0.9
    assert conduction_corners[:, 2].max() == 0.9
    # Zooming in cuts the surfaces again, along all three axes
    limits = (0.1, 0.15), (0.05, 0.3), (-0.8, 0.8)
    corners = np.concatenate([
        np.concatenate(polygons) for polygons in
        (cut_cells(v, band, limits) for band in ax.band_data)])
    low, high = np.array(limits).T
    assert np.all(corners >= low - 1e-12) and np.all(corners <= high + 1e-12)
    assert corners[:, 0].min() == 0.1 and corners[:, 0].max() == 0.15


def cut_cells(v, band, limits):
    polygons = []
    v["Poly3DCollection"] = lambda cells, **kwargs: polygons.extend(cells)
    v["make_surface"](limits=limits, **band)
    return polygons


def test_colors_span_the_drawn_energies(tmp_path):
    kx, ky = mesh(5, 5)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), Z_RANGE=(-0.8, 0.8))
    norm = v["color_range"](np.array([-7.0, np.nan, -0.1]))
    assert (norm.vmin, norm.vmax) == (-0.8, -0.1)
    norm = v["color_range"](np.array([-7.0, -5.0]))
    assert (norm.vmin, norm.vmax) == (-7.0, -5.0)


A = 2.46  # graphene
GRAPHENE = f"graphene\n1.0\n {A} 0 0\n {-A / 2} {A * np.sqrt(3) / 2} 0\n 0 0 20\nC\n2\n"
GEOMETRY = f"# graphene\nlattice_vector {A} 0 0\nlattice_vector {-A / 2} {A * np.sqrt(3) / 2} 0\nlattice_vector 0 0 20\n"


def round_cone(kx, ky):
    """Cone around K = (1/3, 1/3) that is round in 1/Å, with fractional kx and ky"""
    dx, dy = kx - 1 / 3, ky - 1 / 3
    return 4 * np.pi / (np.sqrt(3) * A) * np.sqrt(dx**2 + dy**2 + dx * dy)


@pytest.mark.parametrize("name, text", [
    ("POSCAR", GRAPHENE),
    ("POSCAR", GRAPHENE.replace("\n1.0\n", f"\n{-A**2 * np.sqrt(3) / 2 * 20}\n")),  # scale given as volume
    ("geometry.in", GEOMETRY),
])
def test_axes_in_inverse_angstrom_show_a_round_cone(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    lines = np.linspace(0.2, 0.2 + 4 / 15, 9)  # K is on a mesh point
    kx, ky = np.meshgrid(lines, lines)
    cone = round_cone(kx, ky)
    v, _ = visualize(tmp_path, kx, ky, -cone, cone, SMOOTHING_METHOD=0, INTERPOLATION_FACTOR=1, Z_RANGE=None)
    ax = v["setup_publication_subplot"](v["plt"].figure().add_subplot(111, projection="3d"), 25, 45)

    band = ax.band_data[1]
    tip = np.unravel_index(np.argmin(band["band"]), band["band"].shape)
    k_tip = np.array([band["kx"][tip], band["ky"][tip]])
    assert np.linalg.norm(k_tip) == pytest.approx(4 * np.pi / (3 * A), abs=1e-5)  # 1.703 1/Å
    assert np.hypot(band["kx"] - k_tip[0], band["ky"] - k_tip[1]) == pytest.approx(band["band"], abs=1e-5)

    # One 1/Å has the same length along both axes
    box = ax._box_aspect
    assert np.ptp(ax.get_xlim()) / box[0] == pytest.approx(np.ptp(ax.get_ylim()) / box[1])
    assert "Å" in ax.get_xlabel()


def test_fractional_axes_without_a_lattice_or_on_request(tmp_path):
    kx, ky = mesh(5, 5)
    v, printed = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky))
    assert v["B_VECTORS"] is None and "no POSCAR or geometry.in" in printed
    (tmp_path / "POSCAR").write_text(GRAPHENE)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), K_UNITS="fractional")
    assert v["B_VECTORS"] is None
    ax = v["setup_publication_subplot"](v["plt"].figure().add_subplot(111, projection="3d"), 25, 45)
    assert ax.band_data[0]["kx"].max() == 0.5


def test_k_ranges_stay_fractional_in_inverse_angstrom(tmp_path):
    (tmp_path / "POSCAR").write_text(GRAPHENE)
    kx, ky = mesh(11, 11)
    v, _ = visualize(tmp_path, kx, ky, valence(kx, ky), -valence(kx, ky), KX_RANGE=(0.0, 0.3), KY_RANGE=(0.0, 0.2))
    ax = v["setup_publication_subplot"](v["plt"].figure().add_subplot(111, projection="3d"), 25, 45)
    band = ax.band_data[0]
    k = np.stack((band["kx"], band["ky"]), axis=-1) @ np.linalg.inv(v["B_VECTORS"])
    assert k[..., 0].max() == pytest.approx(0.3) and k[..., 1].max() == pytest.approx(0.2)
    assert len(ax.k_labels) == 2  # Gamma is marked


def test_example_figures(tmp_path):
    data = [np.loadtxt(EXAMPLE / f"{name}.grd") for name in ("KX", "KY", "BAND_HOMO", "BAND_LUMO")]
    v, printed = visualize(tmp_path, *data)
    assert v["original_gap"] * 1000 == pytest.approx(6.1, abs=0.1)
    for band, computed in (("VBM_mesh", data[2]), ("CBM_mesh", data[3])):
        at = {(round(x, 6), round(y, 6)): e for x, y, e in
              zip(v["kx_mesh"].ravel(), v["ky_mesh"].ravel(), v[band].ravel())}
        edge = np.argmax(computed) if band == "VBM_mesh" else np.argmin(computed)
        assert at[(data[0][edge], data[1][edge])] == pytest.approx(computed[edge], abs=1e-6)


# ---------- kpoints_grid.py ----------

def write_eigenval(path, nelect, energies, occupations, ispin):
    """energies and occupations have shape (k-points, bands, spins)"""
    nk, nb, _ = energies.shape
    lines = [f"1 1 1 {ispin}", "0 0 0 0 0", "0", "CAR", "test", f"{nelect} {nk} {nb}"]
    for k in range(nk):
        lines += ["", f"{k / nk} 0 0 {1 / nk}"]
        for b in range(nb):
            lines.append(" ".join(map(str, [b + 1, *energies[k, b], *occupations[k, b]])))
    path.write_text("\n".join(lines) + "\n")


BANDS = np.array([[-3, -2, -1, 1, 2, 3], [-3.1, -2.1, -1.1, 1.1, 2.1, 3.1]])[:, :, None]


def test_homo_lumo_without_spin(tmp_path):
    write_eigenval(tmp_path / "EIGENVAL", 6, BANDS, (BANDS < 0) * 1.0, ispin=1)
    homo, lumo = kpoints_grid.parse_eigenval_for_bands(tmp_path / "EIGENVAL", fermi_energy=0.5)
    assert homo == pytest.approx([-1.5, -1.6]) and lumo == pytest.approx([0.5, 0.6])


def test_homo_lumo_with_spin_orbit_coupling(tmp_path):
    write_eigenval(tmp_path / "EIGENVAL", 3, BANDS, (BANDS < 0) * 1.0, ispin=1)
    homo, lumo = kpoints_grid.parse_eigenval_for_bands(tmp_path / "EIGENVAL")
    assert homo == pytest.approx([-1, -1.1]) and lumo == pytest.approx([1, 1.1])


def test_homo_lumo_of_a_magnetic_system(tmp_path):
    # 4 electrons with spin up and 2 with spin down
    energies = np.concatenate((BANDS - 1.5, BANDS + 1.5), axis=2)
    write_eigenval(tmp_path / "EIGENVAL", 6, energies, (energies < 0) * 1.0, ispin=2)
    homo, lumo = kpoints_grid.parse_eigenval_for_bands(tmp_path / "EIGENVAL")
    assert homo == pytest.approx([-0.5, -0.4]) and lumo == pytest.approx([0.5, 0.4])


def test_example_grids(tmp_path, monkeypatch):
    for name in ("KPOINTS", "EIGENVAL", "FERMI_ENERGY"):
        (tmp_path / name).symlink_to(EXAMPLE / name)
    monkeypatch.chdir(tmp_path)
    kpoints_grid.main()
    for name in ("KX", "KY", "BAND_HOMO", "BAND_LUMO"):
        assert np.allclose(np.loadtxt(f"{name}.grd"), np.loadtxt(EXAMPLE / f"{name}.grd"), atol=5.1e-5, rtol=0)


def test_files_of_different_runs_are_refused(tmp_path, monkeypatch):
    write_eigenval(tmp_path / "EIGENVAL", 6, BANDS, (BANDS < 0) * 1.0, ispin=1)
    (tmp_path / "KPOINTS").symlink_to(EXAMPLE / "KPOINTS")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="different runs"):
        kpoints_grid.main()
    assert not (tmp_path / "KX.grd").exists()


def test_cartesian_kpoints_become_fractional(tmp_path, monkeypatch):
    write_eigenval(tmp_path / "EIGENVAL", 6, BANDS, (BANDS < 0) * 1.0, ispin=1)
    (tmp_path / "KPOINTS").write_text("test\n2\nCartesian\n0 0 0 1\n0.2 0.3 0 1\n")
    monkeypatch.chdir(tmp_path)
    kpoints_grid.main()
    assert np.loadtxt("KX.grd") == pytest.approx([0, 0.5]) and np.loadtxt("KY.grd") == pytest.approx([0, 0])


# ---------- kpoints_gui_weighted.py ----------

@pytest.fixture
def no_plot(monkeypatch):
    monkeypatch.setattr(generator, "plot_kpoints", lambda *args, **kwargs: None)


def test_generator_reproduces_the_example(tmp_path, no_plot):
    generator.generate_kpoints("G 5 5 1 0.01", "0.1,0.5", "0.1,0.5", 0.0, tmp_path / "KPOINTS", "K", 15, "0.29,0.36")
    new, example = (np.unique(np.loadtxt(f, skiprows=3), axis=0) for f in (tmp_path / "KPOINTS", EXAMPLE / "KPOINTS"))
    assert np.allclose(new, example)  # the example lists (0.3, 0.3) twice


def test_cone_distances_are_measured_from_the_center(tmp_path, no_plot, capsys):
    generator.generate_kpoints("G 5 5 1 0.01", "0.1,0.5", "0.1,0.5", 0.0, tmp_path / "KPOINTS", "K", 5, "-0.04,0.04")
    cone = np.loadtxt(tmp_path / "KPOINTS", skiprows=3)[25:, :2]
    assert np.allclose(cone.mean(axis=0), 1 / 3)
    assert "not in the mesh" not in capsys.readouterr().out


def test_incomplete_cone_settings_are_refused(tmp_path, no_plot):
    with pytest.raises(ValueError, match="all three"):
        generator.generate_kpoints("G 5 5 1 0.01", "0,1", "0,1", 0.0, tmp_path / "KPOINTS", "K", 15, None)
