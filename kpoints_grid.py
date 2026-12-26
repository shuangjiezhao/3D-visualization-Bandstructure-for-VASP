#!/usr/bin/env python3
"""
Writes KX.grd, KY.grd, BAND_HOMO.grd and BAND_LUMO.grd from the KPOINTS and EIGENVAL files of a
VASP run. All four files keep the k-point order of the run.

KX.grd and KY.grd hold fractional coordinates, that is, multiples of the reciprocal lattice vectors
b1 and b2. Energies are in eV, relative to the value in FERMI_ENERGY.
"""

import os
import sys

import numpy as np

def parse_kpoints_file(filename="KPOINTS"):
    with open(filename, 'r') as f:
        lines = f.readlines()

    kpoint_count = None
    start_line = None
    for i, line in enumerate(lines):
        if line.strip().isdigit():
            kpoint_count = int(line.strip())
            start_line = i + 2
            break

    if kpoint_count is None:
        raise ValueError("Could not find number of k-points in KPOINTS file")
    mode = lines[start_line - 1].strip()
    if kpoint_count == 0 or mode[:1].lower() == 'l':
        raise ValueError("KPOINTS does not list the k-points one by one")
    if mode[:1].lower() in ('c', 'k'):
        # EIGENVAL always lists fractional coordinates, which visualization.py needs
        print("KPOINTS is in Cartesian coordinates. Taking the fractional ones from EIGENVAL.")
        return read_eigenval()['kpoints']

    kpoints = []
    for i in range(start_line, start_line + kpoint_count):
        coords = lines[i].strip().split()[:3]
        kx, ky, kz = map(float, coords)
        kpoints.append((kx, ky, kz))

    return np.array(kpoints)

def save_grid_file(grid, filename):
    with open(filename, 'w') as f:
        for row in grid:
            f.write("".join(f"{val:16.8f}" for val in row) + "\n")

def read_fermi_energy(fermi_file="FERMI_ENERGY"):
    """Return the first number in the file, or None if there is no usable file"""
    try:
        with open(fermi_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    return float(line.split()[0])
    except FileNotFoundError:
        return None
    except ValueError as e:
        print(f"Could not read a number from {fermi_file}: {e}")
    return None

def read_eigenval(eigenval_file="EIGENVAL"):
    """Read an EIGENVAL file.

    Returns a dict with the number of electrons, the k-points, their weights, and the energies and
    occupations with shape (k-points, bands, spins). Occupations are None if the file has none.
    """
    with open(eigenval_file, 'r') as f:
        lines = f.read().splitlines()

    nspins = int(lines[0].split()[3])
    header = lines[5].split()
    nelect, nkpts, nbands = int(float(header[0])), int(header[1]), int(header[2])

    rows = [line.split() for line in lines[6:] if line.strip()]
    if len(rows) < nkpts * (nbands + 1):
        raise ValueError(f"{eigenval_file} is incomplete: it should have {nkpts} k-points with {nbands} bands each")

    kpoints = np.array(rows[0:nkpts * (nbands + 1):nbands + 1], dtype=float)
    bands = np.array([row for i, row in enumerate(rows[:nkpts * (nbands + 1)]) if i % (nbands + 1)], dtype=float)
    bands = bands.reshape(nkpts, nbands, -1)
    has_occupations = bands.shape[2] >= 1 + 2 * nspins

    return {
        'nelect': nelect,
        'kpoints': kpoints[:, :3],
        'weights': kpoints[:, 3],
        'energies': bands[:, :, 1:1 + nspins],
        'occupations': bands[:, :, 1 + nspins:1 + 2 * nspins] if has_occupations else None,
    }

def electrons_per_state(data):
    """2 when each state holds a spin pair; 1 for spin-polarized and spin-orbit (noncollinear) runs"""
    if data['energies'].shape[2] == 2:
        return 1
    if data['occupations'] is None:
        print("Note: EIGENVAL has no occupations, so two electrons per band are assumed (no spin-orbit coupling).")
        return 2
    weights = data['weights'] if data['weights'].sum() > 0 else np.ones(len(data['weights']))
    occupied = np.average(data['occupations'].sum(axis=(1, 2)), weights=weights)
    return 1 if abs(occupied - data['nelect']) < abs(2 * occupied - data['nelect']) else 2

def find_homo_lumo(data):
    """Highest occupied and lowest empty energy at each k-point, found by counting electrons"""
    per_state = electrons_per_state(data)
    if data['nelect'] % per_state:
        print("Note: odd number of electrons without spin polarization. LUMO is the half-filled band.")
    occupied = data['nelect'] // per_state

    # Both spins share one Fermi level, so their states are counted together
    states = np.sort(data['energies'].reshape(len(data['energies']), -1), axis=1)
    if occupied < 1 or occupied >= states.shape[1]:
        raise ValueError(f"{data['nelect']} electrons fill all {states.shape[1]} calculated states. Increase NBANDS.")
    return states[:, occupied - 1], states[:, occupied]

def parse_eigenval_for_bands(eigenval_file="EIGENVAL", fermi_energy=None):
    try:
        homo, lumo = find_homo_lumo(read_eigenval(eigenval_file))
    except (OSError, ValueError, IndexError) as e:
        print(f"Could not read the bands from {eigenval_file}: {e}")
        return None, None

    shift = 0.0 if fermi_energy is None else fermi_energy
    return homo - shift, lumo - shift

def main():
    print("Reading KPOINTS...")
    try:
        kpoints = parse_kpoints_file()
    except (OSError, ValueError, IndexError) as e:
        sys.exit(f"Could not read KPOINTS: {e}")
    print(f"Loaded {len(kpoints)} k-points")

    fermi = read_fermi_energy()
    homo, lumo = parse_eigenval_for_bands(fermi_energy=fermi)
    if homo is not None and len(homo) != len(kpoints):
        sys.exit(f"KPOINTS has {len(kpoints)} k-points but EIGENVAL has {len(homo)}, so they come from "
                 "different runs. No files were written.")

    # Preserve order as in KPOINTS
    save_grid_file(kpoints[:, 0].reshape(-1, 1), "KX.grd")
    save_grid_file(kpoints[:, 1].reshape(-1, 1), "KY.grd")
    print("Saved KX.grd and KY.grd (unsorted)")

    if homo is None or lumo is None:
        if os.path.exists("BAND_HOMO.grd") or os.path.exists("BAND_LUMO.grd"):
            print("WARNING: the BAND_*.grd files in this folder are from an earlier run.")
        sys.exit("Could not create band energy grids (EIGENVAL missing or invalid)")

    save_grid_file(homo.reshape(-1, 1), "BAND_HOMO.grd")
    save_grid_file(lumo.reshape(-1, 1), "BAND_LUMO.grd")
    print("Saved BAND_HOMO.grd and BAND_LUMO.grd")

    if fermi is None:
        print("WARNING: no Fermi level found in FERMI_ENERGY, so the energies are NOT shifted.")
        print("         Z_RANGE in visualization.py must then cover the absolute energies.")
    else:
        print(f"Energies are relative to the Fermi level, {fermi} eV")
    print(f"Highest HOMO: {homo.max():.4f} eV at k=({kpoints[homo.argmax(), 0]:.4f}, {kpoints[homo.argmax(), 1]:.4f})")
    print(f"Lowest LUMO:  {lumo.min():.4f} eV at k=({kpoints[lumo.argmin(), 0]:.4f}, {kpoints[lumo.argmin(), 1]:.4f})")
    print(f"Band gap on this mesh: {(lumo.min() - homo.max())*1000:.1f} meV")

if __name__ == "__main__":
    main()
