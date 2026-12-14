import pytest
from src.calibration.reference_object import reference_depth_from_height


def test_reference_depth_from_height():
    depth = reference_depth_from_height(
        reference_real_height_m=2.0,
        reference_pixel_height=100.0,
        fy=500.0,
    )
    assert depth == pytest.approx(10.0)


@pytest.mark.parametrize(
    "height,pixels,fy",
    [(0, 100, 500), (-1, 100, 500), (2, 0, 500), (2, -10, 500), (2, 100, 0)],
)
def test_reference_depth_from_height_rejects_invalid_inputs(
    height, pixels, fy
):
    with pytest.raises(ValueError):
        reference_depth_from_height(height, pixels, fy)
