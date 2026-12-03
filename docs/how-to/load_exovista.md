# Load an ExoVista system

{func}`skyscapes.from_exovista` reads one ExoVista FITS file into a
{class}`skyscapes.Scene`. The file is user-supplied, so the blocks on this page
are shown and not executed.

## Load everything

By default the scene gets the star, every planet, the disk and an
{class}`~skyscapes.AYOZodi` local zodi.

Needs an ExoVista file on disk.

```python notest
from skyscapes import from_exovista

scene = from_exovista("path/to/exovista_system.fits")
print(scene)
```

The printout lists the star, the shared orbit system, each planet group and the
disk. The scene is the same kind of object as one built by hand in the
[first tutorial](../tutorials/first_scene.md).

## Choose planets and drop the disk

- `planet_indices` selects planets by zero-based index.
- `only_earths=True` keeps the Earth-like planets when `planet_indices` is `None`.
- `load_disk=False` leaves `scene.disk` as `None`, for a pipeline that cannot
  render a disk.
- `local_zodi=None` removes the local zodi, or pass any
  {class}`~skyscapes.scene.AbstractLocalZodi`.

Needs an ExoVista file on disk.

```python notest
from skyscapes import LeinertZodi, from_exovista

scene = from_exovista(
    "path/to/exovista_system.fits",
    planet_indices=[0, 1],
    load_disk=False,
    local_zodi=LeinertZodi(),
)
```

## Keep the recorded time dependence, or reduce it to phase

`planet_spectra` sets the planet contrast model: `"time"` keeps the recorded
spectra at their epochs, `"phase"` reduces them to a function of phase angle, and
`"auto"` chooses by file layout. The choices and what each discards are in the
[ExoVista page](../explanation/exovista.md).

## Observe several files on one clock

Pass the same `epoch` to every call and offsets from that epoch address all the
scenes at the same dates; see the time conventions on the
[ExoVista page](../explanation/exovista.md).
