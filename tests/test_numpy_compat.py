"""Tests for the numpy compatibility layer."""

import numpy as np
import holodiv as hd
from holodiv import array, DimensionalArray
from holodiv.numpy_registry import get_numpy_function
from holodiv.numpy_compat import sin, pi


def test_numpy_compat_exports_functions_and_constants():
    """sin and constants like pi should be available from numpy_compat."""
    arr = array([0, pi / 2])
    result = sin(arr)

    assert isinstance(result, DimensionalArray)
    assert np.allclose(result.array, np.sin(arr.array))
    assert np.isclose(pi, np.pi)


def test_array_function_protocol():
    """Test the __array_function__ protocol."""
    arr = array([1, 2, 3])
    result = np.sum(arr)
    assert isinstance(result, np.int64)


def test_numpy_compat_exports_only_numpy_names():
    compat = hd.numpy_compat
    assert {"sin", "pi", "linalg"} <= set(compat.__all__) <= set(dir(np))
    for helper in ("np", "inspect", "types", "wrap_and_register_numpy_function", "_exported_names"):
        assert not hasattr(compat, helper)


def test_numpy_compat_distinguishes_functions_with_the_same_name():
    compat = hd.numpy_compat
    values = array([-1.0, 4.0])
    np.testing.assert_allclose(compat.emath.sqrt(values).array, [1j, 2.0])
    with np.errstate(invalid="ignore"):
        np.testing.assert_allclose(compat.sqrt(values).array, [np.nan, 2.0])
    assert get_numpy_function("numpy.sqrt") is compat.sqrt
    assert get_numpy_function("sqrt") is compat.sqrt


def test_top_level_numpy_passthrough_keeps_bare_names():
    assert "add" in hd.__all__
    assert all("." not in name for name in hd.__all__)
    np.testing.assert_array_equal(hd.add([1], [2]).array, [3])
    np.testing.assert_allclose(hd.pinv(array([[2.0]])).array, [[0.5]])
