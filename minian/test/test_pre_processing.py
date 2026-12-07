import holoviews as hv
import numpy as np
import pytest
from tifffile import imwrite

from ..io import load_videos
from ..preprocessing import denoise, remove_background, stripe_correction

param_load_videos = {
    "pattern": "msCam[0-9].avi",
    "dtype": np.uint8,
    "downsample": {"frame": 2, "height": 1, "width": 1},
    "downsample_strategy": "subset",
}

param_denoise = {"method": "median", "ksize": 7}

param_background_removal = {"method": "tophat", "wnd": 15}


# Module-scoped: resolving the dataset hashes ~688 MB, so do it once and share
# the (read-only) videos across the tests below. These tests don't write any
# dataset outputs, so they pull from the session-scoped ``fetch_dataset``
# resolver directly rather than the output-cleaning ``dataset`` fixture.
@pytest.fixture(scope="module")
def varr(fetch_dataset):
    # Same demo recording as the pipeline notebook (the msCam .avi files).
    dpath = fetch_dataset("pipeline-demo")
    return load_videos(str(dpath), **param_load_videos)


def test_can_load_videos(varr):
    assert varr.shape[0] == 900  # frames
    assert varr.shape[1] == 480  # height
    assert varr.shape[2] == 752  # width


@pytest.mark.parametrize("suffix", [".tif", ".tiff"])
def test_load_tiff_stack(tmp_path, suffix):
    frames = np.arange(3 * 5 * 7, dtype=np.uint16).reshape(3, 5, 7)
    imwrite(tmp_path / f"recording{suffix}", frames, photometric="minisblack")

    movie = load_videos(str(tmp_path), pattern=r"\.tiff?$")
    np.testing.assert_array_equal(movie.values, frames)


def test_remove_background(varr):
    varr_ref = denoise(varr, **param_denoise)
    varr_ref_remove = remove_background(varr_ref, **param_background_removal)
    # when both are equal the denoise didn't do anything --> fail
    assert (varr_ref != varr_ref_remove).any()


def test_denoise(varr):
    varr_ref = denoise(varr, **param_denoise)
    # when both are equal the denoise didn't do anything --> fail
    assert (varr_ref != varr).any()
