import numpy as np
import pytest

from lab10.app.config import EXACT_NORM_MAX, EXACT_NORM_MIN, MEAN, STD
from lab10.app.preprocessing import input_sha256, normalize_uint8, softmax, validate_normalized_image


def test_normalize_uint8_bounds_and_shape():
    raw = np.zeros((28, 28), dtype=np.uint8)
    raw[0, 0] = 255
    out = normalize_uint8(raw)
    assert out.shape == (1, 1, 28, 28)
    assert out.dtype == np.float32
    assert np.isclose(out[0, 0, 0, 0], EXACT_NORM_MAX, atol=1e-5)
    assert np.isclose(out[0, 0, 1, 1], EXACT_NORM_MIN, atol=1e-5)


def test_validate_normalized_image_valid():
    t = validate_normalized_image([[0.0] * 28 for _ in range(28)])
    assert t.shape == (1, 1, 28, 28)
    assert t.dtype == np.float32


@pytest.mark.parametrize("bad_img,match", [
    ("not-a-list", "nested list"),
    ([[0.0] * 28 for _ in range(27)], "28 rows"),
    ([[0.0] * 27 for _ in range(28)], "28 values"),
    ([[0.0] * 28 if i != 5 else [0.0] * 10 for i in range(28)], "row 5"),
    ([[float("nan")] * 28 for _ in range(28)], "NaN or Inf"),
    ([[float("inf")] * 28 for _ in range(28)], "NaN or Inf"),
    ([[255.0] * 28 for _ in range(28)], "out of normalized range"),
    ([[-1.5] * 28 for _ in range(28)], "out of normalized range"),
    ([["bad"] * 28 for _ in range(28)], "finite number"),
    ([[True] * 28 for _ in range(28)], "finite number"),
])
def test_validate_normalized_image_rejects_bad_inputs(bad_img, match):
    with pytest.raises(ValueError, match=match):
        validate_normalized_image(bad_img)


def test_softmax_stability_and_sum():
    logits = np.array([[1000.0, 1001.0, 999.0, 1000.0, 998.0, 997.0, 996.0, 995.0, 994.0, 993.0]], dtype=np.float32)
    probs = softmax(logits)
    assert probs.shape == (1, 10)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)


def test_input_sha256_deterministic_and_sensitive():
    a = np.zeros((1, 1, 28, 28), dtype=np.float32)
    b = a.copy()
    assert input_sha256(a) == input_sha256(b)
    b[0, 0, 0, 0] = (1.0 - MEAN) / STD
    assert input_sha256(a) != input_sha256(b)
