import numpy as np

from cellmoa.images import informative_tiles, load_field, normalize, tiles


def test_normalize_clips_to_unit_range():
    rng = np.random.default_rng(0)
    img = rng.gamma(2.0, 100.0, size=(3, 64, 64)).astype(np.float32)
    img[0, 0, 0] = 1e6  # one hot pixel must not squash the rest
    out = normalize(img)
    assert out.min() >= 0 and out.max() <= 1
    assert out[0].mean() > 0.1


def test_tiles_cover_image_without_overflow():
    img = np.zeros((3, 500, 700), np.float32)
    got = list(tiles(img, size=224))
    assert len(got) == 2 * 3
    assert all(t.shape == (3, 224, 224) for _, _, t in got)


def test_informative_tiles_drop_empty_background():
    img = np.zeros((3, 448, 448), np.float32)
    img[0, :224, :224] = 1.0  # nuclei only in the top-left tile
    assert len(informative_tiles(img, size=224)) == 1


def test_load_field_stacks_channels(tmp_path):
    import tifffile

    paths = []
    for c in range(3):
        p = tmp_path / f"c{c}.tif"
        tifffile.imwrite(p, np.full((8, 8), c, np.uint16))
        paths.append(p)
    field = load_field(paths)
    assert field.shape == (3, 8, 8) and field[2, 0, 0] == 2
