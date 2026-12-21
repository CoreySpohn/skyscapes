"""Resample the planet-type geometric albedo spectra onto a common 1 nm grid.

Reads the albedo files named in ``albedo_list.csv`` from an ExoVista data
directory and writes ``population/data/albedo_spectra.npz``. Each file holds
wavelength in micron and geometric albedo, as two columns. The spectra are
linearly interpolated on the whole nanometers shared by all the sources.
The source limits are 300.012 nm (Venus) and 1999.6 nm (Proterozoic Earth).
A source that no longer covers the grid fails the build.

Usage: python tools/build_albedo_table.py <exovista data dir>
"""

import csv
import sys
from pathlib import Path

import numpy as np
from hwoutils.constants import um2nm
from scipy.interpolate import interp1d

GRID_NM = np.arange(301.0, 2000.0)
OUT = (
    Path(__file__).resolve().parents[1]
    / "src/skyscapes/population/data/albedo_spectra.npz"
)


def _read(path):
    text = path.read_text().replace("\r\n", "\n").replace("\r", "\n")
    rows = [line.split() for line in text.split("\n") if line.strip()]
    if any(len(row) != 2 for row in rows):
        raise ValueError(f"{path.name} is not a two-column albedo file")
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1]


def main(data_dir):
    """Write the albedo table from the ExoVista data directory `data_dir`."""
    data_dir = Path(data_dir)
    with (data_dir / "albedo_list.csv").open() as stream:
        names = [row["Files"].strip() for row in csv.DictReader(stream)]
    albedo = np.zeros((len(names), GRID_NM.size))
    for k, name in enumerate(names):
        wavelength_um, value = _read(
            data_dir / "geometric_albedo_files" / f"{name}.txt"
        )
        interpolate = interp1d(wavelength_um, value, kind="linear", bounds_error=True)
        albedo[k] = interpolate(GRID_NM / um2nm)
    np.savez_compressed(
        OUT, wavelength_nm=GRID_NM, albedo=albedo, names=np.array(names)
    )
    print(OUT, albedo.shape, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
