"""Test suite for core array functionality."""

import pytest
import numpy as np
import holodiv as hd
from holodiv import array, DimensionalArray
from holodiv.exceptions import DimensionalError, ReconstructionError
from . import generate_test_array, assert_array_equal_with_tolerance

class TestDimensionalArray:
    """Test suite for DimensionalArray class."""
    
    def test_array_creation(self):
        """Test array initialization."""
        # Test basic creation
        data = generate_test_array()
        arr = array(data)
        assert_array_equal_with_tolerance(arr.array, data)
        
        # Test creation from list
        arr = array([1, 2, 3])
        assert arr.shape == (3,)
        
        # Test creation from another DimensionalArray
        arr2 = array(arr)
        assert_array_equal_with_tolerance(arr2.array, arr.array)

    def test_basic_operations(self):
        """Test standard arithmetic operations."""
        arr = array([1, 2, 3])
        
        # Test multiplication
        result = arr * 2
        assert_array_equal_with_tolerance(result.array, np.array([2, 4, 6]))
        
        # Test addition
        result = arr + 1
        assert_array_equal_with_tolerance(result.array, np.array([2, 3, 4]))
        
        # Test regular division
        result = arr / 2
        assert_array_equal_with_tolerance(result.array, np.array([0.5, 1, 1.5]))

    def test_divide_by_zero_scalar(self):
        """Test division by zero for scalar values."""
        arr = array([1, 2, 3])
        result = arr / 0
        
        # Check dimension reduction
        assert result.ndim < arr.ndim or result.shape[-1] < arr.shape[-1]
        
        # Test reconstruction
        reconstructed = result.elevate()
        assert reconstructed.shape == arr.shape
        
        # Check information preservation (approximate)
        assert np.abs(reconstructed.array.mean() - arr.array.mean()) < 0.1

    def test_divide_by_zero_matrix(self):
        """Test division by zero for matrices."""
        arr = array(generate_test_array((3, 3)))
        result = arr / 0
        
        # Verify dimension reduction
        assert result.ndim < arr.ndim
        
        # Test reconstruction
        reconstructed = result.elevate()
        assert reconstructed.shape == arr.shape
        
        # Check singular values preservation
        original_sv = np.linalg.svd(arr.array, compute_uv=False)[0]
        reconstructed_sv = np.linalg.svd(reconstructed.array, compute_uv=False)[0]
        assert np.abs(original_sv - reconstructed_sv) < 0.1

    def test_partial_division_by_zero(self):
        """Test division where only some elements are zero."""
        arr = array([[1, 2], [3, 4]])
        divisor = array([[0, 2], [3, 0]])
        result = arr / divisor
        
        # Check that non-zero divisions are correct
        assert np.isclose(result.array[0, 1], 1.0)  # 2/2
        assert np.isclose(result.array[1, 0], 1.0)  # 3/3

    def test_error_handling(self):
        """Test error conditions and exception handling."""
        arr = array([1, 2, 3])
        
        # Test reconstruction without division
        with pytest.raises(ReconstructionError):
            arr.elevate()
        
        # Test SVD failure in dimensional reduction
        bad_matrix = array([[float('nan'), 1], [1, float('nan')]])  # NaN values will definitely cause SVD to fail
        with pytest.raises(DimensionalError):
            bad_matrix._divide_by_zero()

    @pytest.mark.parametrize("scalar", [2j, np.int32(2), np.float32(0.5),
                                        np.complex64(1j), array(1j)])
    def test_division_by_numeric_scalars(self, scalar):
        values = np.array([1 + 2j, 4 - 3j])
        np.testing.assert_allclose((array(values) / scalar).array, values / np.asarray(scalar))

    @pytest.mark.parametrize("zero", [0, 0j, np.int64(0), np.float32(0),
                                      np.complex64(0), array(0j)])
    def test_orbital_division_removes_last_axis(self, zero):
        from holodiv.operators import reduce_dimension

        rng = np.random.default_rng(17)
        orbital = rng.normal(size=(8, 8, 16)) + 1j * rng.normal(size=(8, 8, 16))
        reduced = array(orbital) / zero
        expected, _ = reduce_dimension(orbital)
        assert reduced.shape == (8, 8)
        np.testing.assert_allclose(reduced.array, expected)

        elevated = reduced.elevate(noise_scale=0).array
        error = reduced.error_registry.retrieve(reduced._error_id)
        assert elevated.shape == orbital.shape
        np.testing.assert_allclose(elevated + error.error_tensor, orbital)

    def test_elevation_retains_singleton_svd_factor(self):
        data = np.array([[[2j, 3, -4j]]])
        reduced = array(data) / 0
        assert reduced.shape == (1, 1)
        assert (reduced / 0).shape == (1,)
        np.testing.assert_allclose(reduced.elevate(noise_scale=0).array, data)

    def test_partial_division_broadcasts_and_preserves_complex_values(self, monkeypatch):
        numerator = array([[2 + 4j], [6 - 2j]])
        divisor = array([[1j, 0, 2], [0, 0, 0]])
        quotient = numerator / divisor
        expected = np.array([[4 - 2j, 2 + 4j, 1 + 2j], [0, 0, 0]])
        np.testing.assert_allclose(quotient.array, expected)

        mask = divisor.array == 0
        error = quotient.error_registry.retrieve(quotient._error_id)
        np.testing.assert_array_equal(error.mask, mask)
        monkeypatch.setattr(np.random, "normal", lambda scale, size: np.ones(size))
        elevated = quotient.elevate().array
        np.testing.assert_array_equal(elevated[~mask], expected[~mask])
        np.testing.assert_allclose(elevated[mask], np.broadcast_to(numerator.array, mask.shape)[mask])

    def test_partial_division_expands_the_divisor_mask(self):
        values = array([[1, 2, 8], [4, 5, 8]])
        divisor = array([0, 1j, 2])
        result = values / divisor
        np.testing.assert_allclose(result.array, [[5, -2j, 4], [6.5, -5j, 4]])
        error = result.error_registry.retrieve(result._error_id)
        np.testing.assert_array_equal(error.mask, [[True, False, False], [True, False, False]])

    def test_vector_partial_division_retains_mask_and_imaginary_mean(self):
        result = array([1 + 2j, 7 + 8j, 3 + 4j]) / array([2, 0, 1])
        np.testing.assert_allclose(result.array, [0.5 + 1j, 2 + 3j, 3 + 4j])
        error = result.error_registry.retrieve(result._error_id)
        np.testing.assert_array_equal(error.mask, [False, True, False])

    def test_numpy_compatibility(self):
        """Test NumPy function compatibility."""
        arr = array([[1, 2], [3, 4]])
        
        # Test NumPy functions
        assert np.mean(arr.array) == 2.5
        assert arr.sum() == 10
        assert arr.max() == 4
        
        # Test shape and dimension properties
        assert arr.shape == (2, 2)
        assert arr.ndim == 2

    def test_dimensional_reduction_errors(self):
        """Test dimensional reduction errors."""
        # Test dimensional reduction errors
        singular_matrix = array([[float('nan'), 1], [1, float('nan')]])  # Matrix that will fail SVD
        with pytest.raises(DimensionalError):
            singular_matrix._divide_by_zero()  # Should raise error when SVD fails

    def test_complex_operations(self):
        """Test operations with complex numbers."""
        # Test complex array creation and operations
        arr = array([1+1j, 2+2j, 3+3j])
        
        # Test complex multiplication
        result = arr * (1+1j)
        expected = np.array([1+1j, 2+2j, 3+3j]) * (1+1j)
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test conjugate
        result = arr.conjugate()
        expected = np.array([1-1j, 2-2j, 3-3j])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test real and imag properties
        assert_array_equal_with_tolerance(arr.real.array, np.array([1, 2, 3]))
        assert_array_equal_with_tolerance(arr.imag.array, np.array([1, 2, 3]))

    def test_matrix_operations(self):
        """Test matrix multiplication operations."""
        a = array([[1, 2], [3, 4]])
        b = array([[5, 6], [7, 8]])
        
        # Test @ operator
        result = a @ b
        expected = np.array([[19, 22], [43, 50]])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test right matrix multiplication
        result = np.array([[1, 2], [3, 4]]) @ a
        assert isinstance(result, DimensionalArray)
        
        # Test matrix-vector multiplication
        c = array([1, 2])
        result = a @ c
        expected = np.array([5, 11])  # [1*1 + 2*2, 3*1 + 4*2]
        assert_array_equal_with_tolerance(result.array, expected)

    def test_comparison_operations(self):
        """Test comparison operations."""
        a = array([1, 2, 3])
        b = array([2, 2, 1])
        
        # Test equality
        eq_result = (a == b)
        assert_array_equal_with_tolerance(eq_result.array, np.array([False, True, False]))
        
        # Test less than
        lt_result = (a < b)
        assert_array_equal_with_tolerance(lt_result.array, np.array([True, False, False]))
        
        # Test greater than
        gt_result = (a > b)
        assert_array_equal_with_tolerance(gt_result.array, np.array([False, False, True]))
        
        # Test comparison with scalar
        scalar_result = (a > 2)
        assert_array_equal_with_tolerance(scalar_result.array, np.array([False, False, True]))

    def test_type_conversions(self):
        """Test type conversion operations."""
        # Test scalar conversions
        scalar = array(3.14)
        assert float(scalar) == 3.14
        assert int(scalar) == 3
        assert complex(scalar) == (3.14 + 0j)
        
        # Test item() method
        assert scalar.item() == 3.14
        
        # Test conversion errors for non-scalar arrays
        arr = array([1, 2, 3])
        with pytest.raises(TypeError):
            float(arr)
        with pytest.raises(TypeError):
            int(arr)
        with pytest.raises(TypeError):
            complex(arr)

    def test_array_reshaping(self):
        """Test array reshaping and transposition operations."""
        # Test reshape
        arr = array([1, 2, 3, 4])
        reshaped = arr.reshape(2, 2)
        assert reshaped.shape == (2, 2)
        assert_array_equal_with_tolerance(reshaped.array, np.array([[1, 2], [3, 4]]))
        
        # Test transpose
        transposed = reshaped.transpose()
        assert transposed.shape == (2, 2)
        assert_array_equal_with_tolerance(transposed.array, np.array([[1, 3], [2, 4]]))
        
        # Test T property
        assert_array_equal_with_tolerance(reshaped.T.array, transposed.array)
        
        # Test flatten
        flattened = reshaped.flatten()
        assert flattened.shape == (4,)
        assert_array_equal_with_tolerance(flattened.array, np.array([1, 2, 3, 4]))

    def test_array_types(self):
        """Test array type casting and dtype operations."""
        # Test dtype property
        arr = array([1, 2, 3])
        assert arr.dtype == np.int64  # or whatever the default int type is
        
        # Test astype conversion
        float_arr = arr.astype(np.float64)
        assert float_arr.dtype == np.float64
        assert_array_equal_with_tolerance(float_arr.array, np.array([1.0, 2.0, 3.0]))
        
        # Test complex type
        complex_arr = arr.astype(np.complex128)
        assert complex_arr.dtype == np.complex128
        assert_array_equal_with_tolerance(complex_arr.array, np.array([1+0j, 2+0j, 3+0j]))
        
        # Test creation with specific dtype
        uint_arr = array([1, 2, 3], dtype=np.uint8)
        assert uint_arr.dtype == np.uint8

    def test_arithmetic_operations(self):
        """Test arithmetic operations not covered by other tests."""
        a = array([1, 2, 3])
        
        # Test negation
        neg = -a
        assert_array_equal_with_tolerance(neg.array, np.array([-1, -2, -3]))
        
        # Test right subtraction
        result = 10 - a
        assert_array_equal_with_tolerance(result.array, np.array([9, 8, 7]))
        
        # Test absolute value
        neg_arr = array([-1, -2, -3])
        abs_result = abs(neg_arr)
        assert_array_equal_with_tolerance(abs_result.array, np.array([1, 2, 3]))
        
        # Test power operation
        pow_result = a ** 2
        assert_array_equal_with_tolerance(pow_result.array, np.array([1, 4, 9]))

    def test_reduction_operations(self):
        """Test array reduction operations with different axis parameters."""
        arr = array([[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]])
        
        # Test mean with different axes
        assert_array_equal_with_tolerance(arr.mean(axis=0).array, np.array([4., 5., 6.]))
        assert_array_equal_with_tolerance(arr.mean(axis=1).array, np.array([2., 5., 8.]))
        assert_array_equal_with_tolerance(arr.mean(keepdims=True).array, np.array([[5.]]))
        
        # Test min/max with different axes
        assert_array_equal_with_tolerance(arr.max(axis=0).array, np.array([7, 8, 9]))
        assert_array_equal_with_tolerance(arr.min(axis=1).array, np.array([1, 4, 7]))
        
        # Test sum with keepdims
        assert_array_equal_with_tolerance(arr.sum(axis=0, keepdims=True).array, np.array([[12, 15, 18]]))

    def test_memory_operations(self):
        """Test array memory operations and copying."""
        # Test copy
        original = array([[1, 2], [3, 4]])
        copied = original.copy()
        
        # Verify it's a deep copy
        copied.array[0, 0] = 99
        assert original.array[0, 0] == 1
        
        # Test nbytes property
        assert original.nbytes == original.array.nbytes
        
        # Test array creation from another DimensionalArray
        another = array(original)
        assert_array_equal_with_tolerance(another.array, original.array)
        
        # Verify error registry is preserved
        assert another.error_registry == original.error_registry

    def test_partial_division_higher_dims(self):
        """Test partial division by zero with higher dimensional arrays."""
        # Test 3D array division
        arr = array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # Shape (2, 2, 2)
        divisor = array([[[0, 2], [3, 0]], [[5, 0], [0, 8]]])
        result = arr / divisor
        
        # Check shape preservation
        assert result.shape == arr.shape
        
        # Check non-zero divisions are correct
        assert np.isclose(result.array[0, 0, 1], 1.0)  # 2/2
        assert np.isclose(result.array[0, 1, 0], 1.0)  # 3/3
        assert np.isclose(result.array[1, 0, 0], 1.0)  # 5/5
        assert np.isclose(result.array[1, 1, 1], 1.0)  # 8/8
        
        # Test reconstruction
        elevated = result.elevate()
        assert elevated.shape == arr.shape
        
        # Check information preservation for non-zero elements
        non_zero_mask = divisor.array != 0
        assert np.allclose(
            elevated.array[non_zero_mask],
            arr.array[non_zero_mask] / divisor.array[non_zero_mask],
            rtol=0.1
        )

    def test_broadcasting(self):
        """Test array broadcasting operations."""
        # Create arrays with different shapes
        a = array([[1, 2, 3],
                  [4, 5, 6]])  # Shape (2, 3)
        b = array([10, 20, 30])  # Shape (3,)
        
        # Test broadcasting in addition
        result = a + b
        expected = np.array([[11, 22, 33],
                           [14, 25, 36]])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test broadcasting in multiplication
        result = a * b
        expected = np.array([[10, 40, 90],
                           [40, 100, 180]])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test broadcasting with scalars in comparison
        mask = a > 3
        expected = np.array([[False, False, False],
                           [True, True, True]])
        assert_array_equal_with_tolerance(mask.array, expected)

    def test_array_function_protocol(self):
        """Test NumPy function protocol implementation."""
        a = array([[1, 2], [3, 4]])
        b = array([[5, 6], [7, 8]])
        
        # Test basic NumPy functions
        result = np.concatenate([a, b])
        assert result.shape == (4, 2)
        
        # Test with mixed inputs
        result = np.concatenate([a, [[9, 10]]])
        assert result.shape == (3, 2)
        
        # Test with keyword arguments
        result = np.concatenate([a, b], axis=1)
        assert result.shape == (2, 4)
        
        # Test function returning tuple
        u, s, vh = np.linalg.svd(a)
        assert isinstance(u, DimensionalArray)
        assert isinstance(s, DimensionalArray)
        assert isinstance(vh, DimensionalArray)

    def test_partial_divide_by_zero_edge_cases(self):
        """Test edge cases in partial division by zero."""
        # Test 1D array with all zeros
        arr = array([0, 0, 0])
        divisor = array([0, 1, 0])
        result = arr / divisor
        assert result.shape == (3,)
        
        # Test 2D array with zero row
        arr = array([[1, 2], [0, 0]])
        divisor = array([[1, 0], [0, 0]])
        result = arr / divisor
        assert result.shape == (2, 2)
        
        # Test 3D array with all zeros in one slice
        arr_3d = array([[[1, 2], [3, 4]], [[0, 0], [0, 0]]])
        divisor_3d = array([[[1, 1], [1, 1]], [[0, 0], [0, 0]]])
        result = arr_3d / divisor_3d
        assert result.shape == (2, 2, 2)
        
        # Test reconstruction
        elevated = result.elevate()
        assert elevated.shape == arr_3d.shape
        # Check information preservation in non-zero slice
        assert np.allclose(elevated.array[0], arr_3d.array[0], rtol=0.1)

    def test_elevation_methods(self):
        """Test elevation with different shapes and noise scales."""
        # Test complete elevation
        arr = array([[1, 2], [3, 4]])
        reduced = arr / 0
        elevated = reduced.elevate(noise_scale=0.0)  # No noise for deterministic test
        assert elevated.shape == arr.shape
        
        # Test partial elevation
        arr = array([1, 2, 3])
        divisor = array([1, 0, 1])
        result = arr / divisor
        elevated = result.elevate(noise_scale=0.0)
        assert elevated.shape == arr.shape
        
        # Test elevation errors
        arr = array([1, 2, 3])
        with pytest.raises(ReconstructionError):
            arr.elevate()  # No error info available

    def test_copy_and_deepcopy(self):
        """Test copy operations."""
        import copy
        original = array([[1, 2], [3, 4]])
        
        # Test shallow copy
        shallow = copy.copy(original)
        shallow.array[0, 0] = 99
        assert original.array[0, 0] == 1
        
        # Test deep copy
        deep = copy.deepcopy(original)
        deep.array[0, 0] = 99
        assert original.array[0, 0] == 1
        
        # Test error registry copying
        assert deep.error_registry is not original.error_registry

    def test_array_conversion(self):
        """Test NumPy array conversion."""
        arr = array([[1, 2], [3, 4]])
        
        # Test direct conversion
        np_arr = np.array(arr)
        assert isinstance(np_arr, np.ndarray)
        assert np.array_equal(np_arr, arr.array)
        
        # Test with dtype
        np_arr = np.array(arr, dtype=np.float32)
        assert np_arr.dtype == np.float32

    def test_type_conversion_errors(self):
        """Test error handling in type conversions."""
        arr = array([[1, 2], [3, 4]])
        
        with pytest.raises(TypeError):
            float(arr)
        
        with pytest.raises(TypeError):
            int(arr)
        
        with pytest.raises(TypeError):
            complex(arr)
        
        # Test scalar conversions
        scalar = array(3.14)
        assert float(scalar) == 3.14
        assert int(scalar) == 3
        assert complex(scalar) == (3.14 + 0j)

    def test_advanced_broadcasting(self):
        """Test advanced broadcasting operations."""
        # Test broadcasting with different dimensions
        a = array([[[1, 2]], [[3, 4]]])  # Shape (2, 1, 2)
        b = array([10, 20])              # Shape (2,)
        
        result = a + b
        assert result.shape == (2, 1, 2)
        
        # Test broadcasting in multiplication
        result = a * b[:, None, None]
        assert result.shape == (2, 1, 2)
        
        # Test broadcasting in comparison
        mask = a > array([2])
        assert mask.shape == (2, 1, 2)

    def test_error_registry_handling(self):
        """Test error registry handling in operations."""
        from holodiv import get_registry
        from holodiv import DimensionalArray
        
        # Test custom registry
        custom_registry = get_registry()
        arr = DimensionalArray([1, 2, 3], error_registry=custom_registry)  # Use DimensionalArray directly
        assert arr.error_registry is custom_registry
        
        # Test registry propagation
        result = arr + 1
        assert result.error_registry is custom_registry
        
        # Test registry in division by zero
        result = arr / 0
        assert result.error_registry is custom_registry
        assert result._error_id is not None

    def test_comprehensive_matrix_operations(self):
        """Test comprehensive matrix multiplication operations matching NumPy behavior."""
        # 2D @ 2D
        a = array([[1, 2], [3, 4]])
        b = array([[5, 6], [7, 8]])
        result = a @ b
        expected = np.array([[19, 22], [43, 50]])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # 2D @ 1D
        c = array([1, 2])
        result = a @ c
        expected = np.array([5, 11])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # 1D @ 2D
        result = c @ a
        expected = np.array([7, 10])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test broadcasting with higher dimensions
        # 3D @ 2D
        d = array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # Shape: (2, 2, 2)
        result = d @ b
        expected = np.array([[[19, 22], [43, 50]], [[67, 78], [91, 106]]])
        assert_array_equal_with_tolerance(result.array, expected)
        
        # Test with numpy arrays
        result = np.array([[1, 2], [3, 4]]) @ a
        assert isinstance(result, DimensionalArray)
        assert_array_equal_with_tolerance(result.array, np.array([[7, 10], [15, 22]]))
        
        # Test with mixed types
        result = a @ [1, 2]  # List should work too
        assert_array_equal_with_tolerance(result.array, np.array([5, 11]))
        
        # Ensure divide by zero still works after matmul
        result = (a @ b) / 0
        assert result._error_id is not None  # Should have error info
        elevated = result.elevate()
        assert elevated.shape == (2, 2)  # Should restore original shape

    def test_numpy_ufunc_compatibility(self):
        """Test compatibility with NumPy universal functions."""
        a = array([[1, 2], [3, 4]])
        
        # Test basic ufuncs
        assert_array_equal_with_tolerance(np.sin(a).array, np.sin(a.array))
        assert_array_equal_with_tolerance(np.exp(a).array, np.exp(a.array))
        assert_array_equal_with_tolerance(np.log(a).array, np.log(a.array))
        
        # Test ufuncs with multiple arguments
        b = array([[5, 6], [7, 8]])
        assert_array_equal_with_tolerance(np.maximum(a, b).array, np.maximum(a.array, b.array))
        assert_array_equal_with_tolerance(np.minimum(a, b).array, np.minimum(a.array, b.array))
        
        # Test ufuncs that return multiple arrays
        magnitude, angle = np.frexp(a)
        assert isinstance(magnitude, DimensionalArray)
        assert isinstance(angle, DimensionalArray)
        
        # Test with mixed types
        result = np.add(a, [[1, 2], [3, 4]])
        assert isinstance(result, DimensionalArray)
        
    def test_numpy_function_compatibility(self):
        """Test compatibility with general NumPy functions."""
        a = array([[1, 2], [3, 4]])
        
        # Test array manipulation
        assert_array_equal_with_tolerance(np.transpose(a).array, a.array.T)
        assert_array_equal_with_tolerance(np.flip(a).array, np.flip(a.array))
        assert_array_equal_with_tolerance(np.rot90(a).array, np.rot90(a.array))
        
        # Test shape manipulation
        assert_array_equal_with_tolerance(np.reshape(a, (4,)).array, a.array.reshape(4))
        assert_array_equal_with_tolerance(np.ravel(a).array, a.array.ravel())
        
        # Test stacking operations
        b = array([[5, 6], [7, 8]])
        assert_array_equal_with_tolerance(np.vstack((a, b)).array, np.vstack((a.array, b.array)))
        assert_array_equal_with_tolerance(np.hstack((a, b)).array, np.hstack((a.array, b.array)))
        
        # Test splitting operations
        splits = np.array_split(a, 2, axis=0)  # array_split returns a list of arrays
        assert all(isinstance(split, np.ndarray) for split in splits)
        # Verify the content is correct
        expected_splits = np.array_split(a.array, 2, axis=0)
        for split, expected in zip(splits, expected_splits):
            assert_array_equal_with_tolerance(split, expected)
        
    def test_numpy_linalg_compatibility(self):
        """Test compatibility with NumPy linear algebra operations."""
        a = array([[1, 2], [3, 4]])
        
        # Test basic linear algebra
        assert_array_equal_with_tolerance(np.linalg.inv(a).array, np.linalg.inv(a.array))
        
        # Test determinant (returns scalar)
        det_val = np.linalg.det(a)
        assert isinstance(det_val, (float, np.floating))
        assert np.isclose(det_val, np.linalg.det(a.array))
        
        # Test decompositions
        u, s, vh = np.linalg.svd(a)
        assert isinstance(u, DimensionalArray)
        assert isinstance(s, DimensionalArray)
        assert isinstance(vh, DimensionalArray)
        
        # Test eigenvalues
        w, v = np.linalg.eig(a)
        assert isinstance(w, DimensionalArray)
        assert isinstance(v, DimensionalArray)
        
        # Test matrix operations
        assert_array_equal_with_tolerance(np.linalg.matrix_power(a, 2).array, np.linalg.matrix_power(a.array, 2))
        
    def test_mixed_operations(self):
        """Test mixing NumPy operations with divide-by-zero functionality."""
        a = array([[1, 2], [3, 4]])
        
        # Test NumPy op followed by division
        result = np.sin(a) / 0
        assert result._error_id is not None
        elevated = result.elevate()
        assert elevated.shape == (2, 2)
        
        # Test division followed by NumPy op
        result = np.exp(a / 0)
        assert isinstance(result, DimensionalArray)
        
        # Test complex chains
        b = array([[5, 6], [7, 8]])
        # Division by zero should happen first to ensure error info is preserved
        zero_div = a / 0
        assert zero_div._error_id is not None
        result = np.matmul(zero_div, np.sin(b))
        assert isinstance(result, DimensionalArray)
        assert result._error_id is not None  # Error info should be preserved
        
        # Test broadcasting with division
        c = array([0, 1])
        result = a / c  # Broadcasting division by zero
        assert result._error_id is not None
        elevated = result.elevate()
        assert elevated.shape == (2, 2)
def test_array_creation():
    """Test DimensionalArray creation with various inputs."""
    # From numpy array
    np_arr = np.array([1, 2, 3])
    hd_arr = hd.array(np_arr)
    assert isinstance(hd_arr, DimensionalArray)

    # From list
    list_arr = [1, 2, 3]
    hd_arr_from_list = hd.array(list_arr)
    assert isinstance(hd_arr_from_list, DimensionalArray)

    # With dimensions, this is not a feature
    # hd_arr_dims = hd.array(np_arr, dimensions={'time': 0})
    # assert hd_arr_dims.dimensions == {'time': 0}

def test_array_properties():
    """Test properties of DimensionalArray."""
    arr = hd.array(np.random.rand(2, 3, 4))
    assert arr.shape == (2, 3, 4)
    assert arr.ndim == 3
    assert arr.size == 24
    assert arr.dtype == np.float64

def test_array_arithmetic():
    """Test arithmetic operations."""
    arr1 = hd.array([1, 2, 3])
    arr2 = hd.array([4, 5, 6])

    # Addition
    add_res = arr1 + arr2
    assert np.allclose(add_res.array, [5, 7, 9])

    # Subtraction
    sub_res = arr1 - arr2
    assert np.allclose(sub_res.array, [-3, -3, -3])

    # Multiplication
    mul_res = arr1 * arr2
    assert np.allclose(mul_res.array, [4, 10, 18])

    # Power
    pow_res = arr1 ** 2
    assert np.allclose(pow_res.array, [1, 4, 9])

    # Matmul
    mat1 = hd.array(np.random.rand(2, 2))
    mat2 = hd.array(np.random.rand(2, 2))
    matmul_res = mat1 @ mat2
    assert matmul_res.shape == (2, 2)

def test_array_slicing_and_indexing():
    """Test slicing and indexing."""
    arr = hd.array(np.arange(10))

    # Get item
    assert arr[5] == 5

    # Set item
    arr[5] = 100
    assert arr[5] == 100

    # Slicing
    slc = arr[2:5]
    assert isinstance(slc, DimensionalArray)
    assert np.allclose(slc.array, [2, 3, 4])

def test_array_reduce_methods():
    """Test reduction methods like sum, mean, etc."""
    arr = hd.array(np.arange(12).reshape(3, 4))

    # Sum
    assert arr.sum() == 66
    assert arr.sum(axis=0).shape == (4,)

    # Mean
    assert arr.mean().array.item() == 5.5
    assert arr.mean(axis=1).shape == (3,)

    # Std
    assert isinstance(arr.std(), float)

    # Min/Max
    assert arr.min() == 0
    assert arr.max() == 11

def test_array_other_methods():
    """Test other miscellaneous methods."""
    arr = hd.array(np.random.rand(2, 3))

    # Transpose
    assert arr.T.shape == (3, 2)

    # Reshape
    reshaped = arr.reshape(3, 2)
    assert reshaped.shape == (3, 2)

    # Flatten
    assert arr.flatten().shape == (6,)

    # Unary ops
    assert np.allclose((-arr).array, -arr.array)
    assert np.allclose(abs(arr).array, abs(arr.array))

def test_array_repr():
    """Test the __repr__ of DimensionalArray."""
    arr = hd.array([1, 2, 3])
    assert "DimensionalArray" in repr(arr)

def test_array_full_coverage():
    """Tests for full coverage of array.py."""
    import holodiv as hd
    import numpy as np
    from holodiv.array import DimensionalArray

    # Test __array_wrap__ with a scalar result
    arr = hd.array([1, 2, 3])
    result = np.mean(arr)
    assert not isinstance(result, DimensionalArray)

    # Test __truediv__ with non-zero tensor
    arr2 = hd.array([1, 1, 1])
    result = arr / arr2
    assert isinstance(result, DimensionalArray)

    # Test _reconstruct_partial
    arr = hd.array([1, 2, 3])
    result = arr / hd.array([1, 0, 1])
    reconstructed = result.elevate()
    assert reconstructed.shape == arr.shape
