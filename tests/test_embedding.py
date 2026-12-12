import numpy as np

from aero.embedding import encode


def test_semantic_search_and_tail():
    vectors = encode(
        [
            "airplane",
            "The jet landed on the runway.",
            "apple juice",
            "apple juice " * 160 + "airplane " * 200,
        ]
    )
    assert vectors.shape == (4, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
    assert vectors[0] @ vectors[3] > vectors[0] @ vectors[2]


def test_persisted_vectors_validate_order_and_checksum(tmp_path, monkeypatch):
    from aero import embedding

    texts = ["sky blue", "stone gray"]
    vectors = embedding.passage_vectors(texts, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(embedding, "encode", lambda _: None)
        np.testing.assert_equal(embedding.passage_vectors(texts, tmp_path), vectors)
    np.testing.assert_equal(embedding.passage_vectors(texts[::-1], tmp_path), vectors[::-1])
    cache = tmp_path / "passages.bin"
    cache.write_bytes(bytes(cache.stat().st_size))
    np.testing.assert_equal(embedding.passage_vectors(texts, tmp_path), vectors)
