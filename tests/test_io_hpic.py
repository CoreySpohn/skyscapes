"""Reader of the public HWO input catalog, on a small made-up file."""

import numpy as np
import pytest

from skyscapes.io import read_hpic

COLUMNS = (
    "star_name sy_ujmag sy_bmag sy_vmag sy_rcmag sy_icmag sy_jmag sy_hmag sy_kmag "
    "sy_tmag sy_gaiamag sy_dist dwarf_fl st_teff st_lum st_rad st_mass brightest_sep "
    "brightest_Gmag nearest_sep nearest_Gmag wds_sep wds_deltamag GCNS_sep "
    "GCNS_mag_diff"
).split()
# The first star has the numbers that the catalog prints for tau Ceti.
NEAR = dict(
    star_name="near", sy_bmag=4.22, sy_vmag=3.5, sy_gaiamag=3.3004, dwarf_fl=1,
    sy_dist=3.652168, st_teff=5356.0, st_lum=-0.284308, st_rad=0.837177, st_mass=0.92,
    wds_sep=160.5, wds_deltamag=10.32,
)  # fmt: skip
PAIR = dict(
    star_name="pair", sy_vmag=8.82, sy_gaiamag=8.5, dwarf_fl=0, sy_dist=45.0,
    st_teff=4000.0, st_lum=-1.0, st_rad=0.7, st_mass=0.6, wds_sep=-1.0, wds_deltamag=1,
    brightest_sep=6.2, brightest_Gmag=7.5, nearest_sep=0.5, nearest_Gmag=19.1,
    GCNS_sep=6.2, GCNS_mag_diff=-1.0,
)  # fmt: skip


def write(path, *rows):
    lines = ["|".join(COLUMNS)]
    lines += ["|".join(str(r.get(c, "null")) for c in COLUMNS) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def without(row, column, name):
    return {k: v for k, v in row.items() if k != column} | {"star_name": name}


def test_stars_photometry_and_neighbors(tmp_path, precision):
    """Fails if the logarithm of the luminosity is taken for the luminosity, if the
    light misses the V magnitude, or if the G magnitude of a neighbor is read as a
    difference (7.5 in place of -1.0, the value of the other catalog of the pair).
    """
    dark = [without(NEAR, c, c) for c in ("st_lum", "sy_dist", "sy_vmag", "st_teff")]
    catalog = read_hpic(write(tmp_path / "list.txt", dark[0], NEAR, *dark[1:], PAIR))
    assert catalog.names == ("near", "pair")
    np.testing.assert_array_equal(catalog.stars.star_id, [1, 5])
    np.testing.assert_allclose(catalog.stars.dist_pc, [3.652168, 45.0], rtol=1e-6)
    np.testing.assert_allclose(
        catalog.stars.luminosity_Lsun, [10**-0.284308, 0.1], rtol=1e-6
    )
    assert catalog.magnitudes["V"][0] == 3.5
    assert np.isnan(catalog.magnitudes["B"][1])
    # 3636 Jy for V = 0, over h times 545 nm.
    photons = catalog.stars.star.photon_flux_density(
        precision.type(545.0), 0.0, dist_pc=catalog.stars.dist_pc
    )
    zero = 3636e-26 / (6.62607015e-34 * 545.0)
    np.testing.assert_allclose(
        photons, zero * 10 ** (-0.4 * np.array([3.5, 8.82])), rtol=1e-5
    )
    near = catalog.companions
    assert near.sources == ("wds", "gaia_brightest", "gaia_nearest", "gcns")
    np.testing.assert_allclose(near.separation_arcsec[0], [160.5] + 3 * [np.nan])
    np.testing.assert_allclose(near.separation_arcsec[1], [np.nan, 6.2, 0.5, 6.2])
    np.testing.assert_allclose(near.delta_mag[1], [1.0, -1.0, 10.6, -1.0])

    assert catalog.left_out["st_lum"] == "luminosity"
    for name, what in (("st_lum", "no luminosity"), ("sy_dist", "no distance"),
                       ("sy_vmag", "no V"), ("nobody", "not in this")):  # fmt: skip
        with pytest.raises(KeyError, match=what):
            catalog.index(name)
    dwarfs = catalog.select(catalog.dwarf)
    assert dwarfs.names == ("near",) and dwarfs.stars.star.radius_m.shape == (1,)
    swapped = catalog.select([1, 0])
    assert swapped.names == ("pair", "near")
    np.testing.assert_array_equal(swapped.stars.star_id, [5, 1])


def test_another_file_is_refused(tmp_path):
    """Fails if a file without the columns, or without any whole star, gives a list."""
    path = tmp_path / "other.txt"
    path.write_text("a|b\n1|2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="st_lum"):
        read_hpic(path)
    with pytest.raises(ValueError, match="no star"):
        read_hpic(write(path, without(NEAR, "st_mass", "x")))
