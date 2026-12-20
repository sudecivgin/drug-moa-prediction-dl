import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cellmoa.features import PretrainedExtractor, field_embedding  # noqa: E402


@pytest.fixture(scope="module")
def extractor():
    torch.manual_seed(0)
    # a small random network: no download, same code path as resnet50
    return PretrainedExtractor("resnet18", pretrained=False, device="cpu", batch_size=4)


def test_embed_shapes_and_batching(extractor):
    rng = np.random.default_rng(0)
    tiles = [rng.random((3, 64, 64), dtype=np.float32) for _ in range(6)]  # 6 = one full + one partial batch
    emb = extractor.embed(tiles)
    assert emb.shape == (6, extractor.num_features)
    assert np.allclose(emb[2], extractor.embed(tiles[2:3])[0], atol=1e-4)
    assert extractor.embed([]).shape == (0, extractor.num_features)


def test_field_embedding_uses_tiles_with_cells(extractor):
    img = np.zeros((3, 128, 128), np.float32)
    img[0, :64, :64] = 1.0  # cells only in the top-left tile
    vec, n = field_embedding(img, extractor, size=64)
    assert n == 1
    assert np.allclose(vec, extractor.embed([img[:, :64, :64]])[0], atol=1e-4)


def test_field_embedding_falls_back_to_all_tiles(extractor):
    vec, n = field_embedding(np.zeros((3, 128, 128), np.float32), extractor, size=64)
    assert n == 4 and np.isfinite(vec).all()


def test_missing_weights_file_is_reported():
    with pytest.raises(FileNotFoundError):
        PretrainedExtractor("resnet18", weights="does/not/exist.pth", device="cpu")
