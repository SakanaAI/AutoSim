"""Grid layout: arrangement choice and encoder-safe frame size."""
import numpy as np

from autosim_render import animate as A


def test_wide_and_many_channels_use_columns_and_two_square_channels_use_rows():
    assert A._landscape_geometry(4, 256, 512)["name"] == "columns"   # shear_ds
    assert A._landscape_geometry(5, 128, 128)["name"] == "columns"   # euler
    assert A._landscape_geometry(2, 128, 128)["name"] == "rows"      # two square channels


def test_frame_is_1280_wide_with_an_even_pixel_height():
    for nf, h, w in [(1, 64, 64), (2, 128, 128), (4, 256, 512), (5, 128, 128), (3, 64, 256)]:
        g = A._landscape_geometry(nf, h, w)
        assert round(A.LANDSCAPE_W * A.LANDSCAPE_DPI) == 1280
        px = g["height"] * A.LANDSCAPE_DPI
        assert abs(px - round(px)) < 1e-6 and round(px) % 2 == 0


def test_readout_names_the_version_and_never_the_dataset():
    assert A.simulation_caption("invented_a-v11", 5) == "V11 · t = 5"
    assert A.simulation_caption("shear_ds-v22", 32) == "V22 · t = 32"
    # A version id of a run made before the `v` form reads the same.
    assert A.simulation_caption("shear_ds-s022", 32) == "V22 · t = 32"
    assert A.simulation_caption("invented_a", 1) == "Simulation · t = 1"
