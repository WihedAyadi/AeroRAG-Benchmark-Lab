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
