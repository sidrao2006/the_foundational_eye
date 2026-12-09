import numpy as np
import pytest
from PIL import Image

from preprocess.decode import decode_image


@pytest.fixture
def save(tmp_path):
    def _save(name, image):
        image.save(tmp_path / name)
        return tmp_path / name
    return _save


def test_greyscale_and_colour_images(save):
    grey = np.arange(48, dtype=np.uint8).reshape(6, 8)
    plain = decode_image(save("grey.png", Image.fromarray(grey)))
    assert plain.status == "ok" and np.array_equal(plain.pixels, grey) and plain.stats["intensity_mean"] == pytest.approx(23.5)
    same_channels = decode_image(save("rgb_grey.png", Image.fromarray(grey).convert("RGB")))
    assert same_channels.status == "ok" and np.array_equal(same_channels.pixels, grey)
    colour = decode_image(save("colour.png", Image.fromarray(np.stack([grey, grey + 1, grey], axis=-1))))
    assert colour.status == "visible_light" and colour.pixels is None


def test_deep_and_other_modes_and_unreadable_files(save, tmp_path):
    ramp = np.array([[0, 1000, 65535]], dtype=np.uint16)
    deep = decode_image(save("deep.png", Image.fromarray(ramp)))
    assert deep.pixels.tolist() == [[0, 4, 255]]                      # the image's own range, 0..65535, mapped to 0..255
    assert decode_image(save("flat.png", Image.fromarray(np.full((2, 2), 500, dtype=np.uint16)))).status == "unreadable"
    palette = decode_image(save("palette.png", Image.fromarray(ramp.astype(np.uint8)).convert("P")))
    assert palette.status == "ok" and palette.flags == ("mode_converted_P",)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert decode_image(tmp_path / "broken.png").status == "unreadable"



def test_jpeg_quality_survives_the_exif_rotation(tmp_path):
    image = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8), (32, 1)))
    exif = Image.Exif()
    exif[0x0112] = 6                                                  # "rotate 90 degrees": decode_image transposes the pixels
    image.save(tmp_path / "rotated.jpg", quality=90, exif=exif)
    image.save(tmp_path / "upright.jpg", quality=90)
    rotated, upright = decode_image(tmp_path / "rotated.jpg"), decode_image(tmp_path / "upright.jpg")
    assert rotated.status == "ok" and rotated.pixels.shape == (64, 32)
    assert upright.stats["jpeg_quality"] == pytest.approx(90, abs=2)
    assert rotated.stats["jpeg_quality"] == upright.stats["jpeg_quality"]   # was None before the fix: the transposed copy has no tables
