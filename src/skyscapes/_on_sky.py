"""Where on the sky the axes of a detector point."""

from optixstuff.exposure import Pointing
from optixstuff.grids import SkyOrientation


def on_sky(x_arcsec, y_arcsec, pointing: Pointing, magnification=None):
    """Return the place (east, north) of the star of a place on the axes of an optic.

    Args:
        x_arcsec: Places from the optical axis along x of the detector.
        y_arcsec: The same along y.
        pointing: Where the star lands, and the roll at this instant.
        magnification: Factor s by which these axes show angles on the sky larger than
            they are, or None for 1.
    """
    if magnification is not None:
        x_arcsec, y_arcsec = x_arcsec / magnification, y_arcsec / magnification
    if pointing.offset_xy_arcsec is not None:
        aim = pointing.offset_xy_arcsec
        x_arcsec, y_arcsec = x_arcsec - aim[0], y_arcsec - aim[1]
    return SkyOrientation(pointing.roll_deg).detector_to_sky(x_arcsec, y_arcsec)
