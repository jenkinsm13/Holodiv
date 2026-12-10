"""
Core array implementation with division by zero support.

Access through ``hd.array`` and ``hd.DimensionalArray`` after
``import holodiv as hd``.
"""

import numpy as np
from typing import Union, Optional, Tuple, Any
from .registry import ErrorRegistry, ErrorData
from .exceptions import ReconstructionError, DimensionalError
import copy

class DimensionalArray:
    """
    Array class supporting division by zero through dimensional reduction.
    """
    def __init__(self, 
                 array_like: Union[np.ndarray, list, tuple, 'DimensionalArray'],
                 error_registry: Optional[ErrorRegistry] = None,
                 dtype: Any = None):
        """
        Initialize a DimensionalArray.
        
        Parameters:
            array_like: Input array or array-like object
            error_registry: Optional error registry for tracking dimensional operations
            dtype: Data type for the array (numpy dtype)
        """
        if isinstance(array_like, DimensionalArray):
            self.array = array_like.array.copy()
            self._right_singular_vector = getattr(array_like, '_right_singular_vector', None)
        else:
            self.array = np.array(array_like, dtype=dtype)
            self._right_singular_vector = None
            
        from . import get_registry
        self.error_registry = error_registry or get_registry()
        self._error_id = None

    def __setitem__(self, key, value):
        """Support item assignment."""
        if isinstance(value, DimensionalArray):
            self.array[key] = value.array
        else:
            self.array[key] = value

    def __getitem__(self, key):
        """Support item access."""
        result = self.array[key]
        if isinstance(result, np.ndarray):
            return DimensionalArray(result, self.error_registry)
        return result
    
    def __array_function__(self, func, types, args, kwargs):
        """Implement numpy function protocol."""
        def convert_to_array(obj):
            if isinstance(obj, DimensionalArray):
                return obj.array
            elif isinstance(obj, (list, tuple)):
                return type(obj)(convert_to_array(x) for x in obj)
            return obj
        
        # Convert inputs to numpy arrays, handling nested structures
        args = tuple(convert_to_array(arg) for arg in args)
        kwargs = {k: convert_to_array(v) for k, v in kwargs.items()}
        
        # Call the numpy function directly
        result = func(*args, **kwargs)
        
        # Convert result back to DimensionalArray if needed
        if isinstance(result, np.ndarray):
            return DimensionalArray(result, self.error_registry)
        elif isinstance(result, tuple):
            return tuple(DimensionalArray(r, self.error_registry) if isinstance(r, np.ndarray) else r for r in result)
        return result
    
    def __mul__(self, other: Union[int, float, complex, 'DimensionalArray']) -> 'DimensionalArray':
        """Support multiplication with scalars (including complex) or other DimensionalArray instances."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array * other.array, self.error_registry)
        return DimensionalArray(self.array * other, self.error_registry)

    def __mul__(self, other: Union[int, float, complex, 'DimensionalArray']) -> 'DimensionalArray':
        """Support multiplication with scalars (including complex) or other DimensionalArray instances."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array * other.array, self.error_registry)
        return DimensionalArray(self.array * other, self.error_registry)

    def __rmul__(self, other: Union[int, float, complex]) -> 'DimensionalArray':
        """Support right multiplication with scalars (including complex)."""
        return DimensionalArray(other * self.array, self.error_registry)

    def __rtruediv__(self, other: Union[int, float, complex]) -> 'DimensionalArray':
        """Support right division (other / self)."""
        return DimensionalArray(other)._divide(self)

    def _divide(self, other: Union[int, float, complex, np.number, 'DimensionalArray']) -> 'DimensionalArray':
        """Unified division method."""
        if isinstance(other, DimensionalArray):
            divisor = other.array
        elif isinstance(other, (int, float, complex, np.number, np.bool_)):
            divisor = other
        else:
            raise TypeError(f"Unsupported type for division: {type(other)}")

        if np.ndim(divisor) == 0:
            if divisor == 0:
                return self._divide_by_zero()
        else:
            mask = divisor == 0
            if np.any(mask):
                return self._partial_divide_by_zero(divisor, mask)
        return DimensionalArray(self.array / divisor, self.error_registry)

    def _divide_by_zero(self) -> 'DimensionalArray':
        """
        Implement complete division by zero.

        Scalars retain their magnitude, and vectors reduce to their mean
        magnitude. For higher-dimensional arrays, the leading SVD component
        replaces the final axis, leaving a result of shape `self.shape[:-1]`.
        """
        original_shape = self.array.shape
        ndim = self.array.ndim
        right_singular_vector = None
        
        if ndim == 0:  # scalar case
            result = np.array([np.abs(self.array)])
            error = np.array([self.array - result[0]])
            original_shape = (1,)  # Use (1,) as the shape for scalars
        elif ndim == 1:
            # For 1D arrays, reduce to a single value
            mean_val = np.abs(self.array).mean()
            result = np.array([mean_val])  # Reduce to scalar
            error = self.array - mean_val
        else:
            # Treat the final axis as the columns and keep all leading axes.
            reshaped = self.array.reshape(-1, original_shape[-1])
            try:
                U, S, Vt = np.linalg.svd(reshaped, full_matrices=False)
                result = (U[:, 0] * S[0]).reshape(original_shape[:-1])
                right_singular_vector = Vt[0]
                reconstructed = result[..., None] * right_singular_vector
                error = self.array - reconstructed
            except np.linalg.LinAlgError:
                raise DimensionalError("SVD failed during division by zero")
        
        # Store error information
        error_data = ErrorData(
            original_shape=original_shape,
            error_tensor=error,
            reduction_type='complete'
        )
        error_id = self.error_registry.store(error_data)
        
        reduced = DimensionalArray(result, self.error_registry)
        reduced._error_id = error_id
        reduced._right_singular_vector = right_singular_vector
        return reduced
    
    def _partial_divide_by_zero(self, divisor: np.ndarray, mask: np.ndarray) -> 'DimensionalArray':
        """Impute zero-divisor entries from valid numerators along the last axis."""
        data, divisor, mask = np.broadcast_arrays(self.array, divisor, mask)
        valid = ~mask
        dtype = np.result_type(data, divisor, np.float64)
        result = np.zeros(data.shape, dtype=dtype)
        np.divide(data, divisor, out=result, where=valid)

        # An entirely masked slice has sum zero and is imputed with zero.
        counts = valid.sum(axis=-1, keepdims=True)
        sums = np.sum(data, where=valid, axis=-1, keepdims=True, dtype=dtype, initial=0)
        np.copyto(result, sums / np.maximum(counts, 1), where=mask)

        error = np.zeros_like(result)
        np.subtract(data, result, out=error, where=mask)
        error_data = ErrorData(
            original_shape=result.shape,
            error_tensor=error,
            reduction_type='partial',
            mask=mask
        )
        error_id = self.error_registry.store(error_data)
        
        reduced = DimensionalArray(result, self.error_registry)
        reduced._error_id = error_id
        return reduced
    
    def elevate(self, 
                target_shape: Optional[Tuple[int, ...]] = None,
                noise_scale: float = 1e-6) -> 'DimensionalArray':
        """
        Reconstruct higher dimensional representation.
        
        Parameters:
            target_shape: Optional shape for reconstruction
            noise_scale: Scale of random fluctuations in reconstruction
        """
        if not self._error_id:
            raise ReconstructionError("No error information available for elevation")
            
        error_data = self.error_registry.retrieve(self._error_id)
        if not error_data:
            raise ReconstructionError("Error information has been garbage collected")
        
        if error_data.reduction_type == 'complete':
            return self._complete_elevation(error_data, noise_scale)
        else:
            return self._partial_elevation(error_data, noise_scale)
        
    def elevate_dimension(reduced: 'DimensionalArray', 
                        error: 'DimensionalArray', 
                        original_shape: Tuple[int, ...],
                        noise_scale: float = 1.0) -> 'DimensionalArray':
        """
        Reconstruct the original dimensional array from its reduced form and error tensor.
        """
        reconstructed = reduced.array.reshape(original_shape)
        elevated = reconstructed + error.array * noise_scale
        return DimensionalArray(elevated, reduced.error_registry)
    
    def _complete_elevation(self, 
                          error_data: ErrorData,
                          noise_scale: float) -> 'DimensionalArray':
        """Handle elevation for complete reduction"""
        noise = np.random.normal(
            scale=noise_scale,
            size=error_data.original_shape
        )
        
        if self._right_singular_vector is not None:
            reconstructed = np.outer(self.array, self._right_singular_vector).reshape(error_data.original_shape)
        elif self.array.size == 1:
            reconstructed = np.full(error_data.original_shape, self.array.item())
        else:
            # For other cases, reshape and broadcast
            reconstructed = np.broadcast_to(
                self.array.reshape(*self.array.shape, 1),
                error_data.original_shape
            )
            
        result = reconstructed + error_data.error_tensor * noise
        return DimensionalArray(result, self.error_registry)
    
    def _partial_elevation(self,
                         error_data: ErrorData,
                         noise_scale: float) -> 'DimensionalArray':
        """Handle elevation for partial reduction"""
        result = self.array.copy()
        noise = np.random.normal(
            scale=noise_scale,
            size=error_data.original_shape
        )
        
        # Apply elevation only where reduction occurred
        mask = error_data.mask
        result[mask] += error_data.error_tensor[mask] * noise[mask]
        
        return DimensionalArray(result, self.error_registry)
    
    def __getattr__(self, name: str) -> Any:
        """Get attribute from underlying numpy array if not found in DimensionalArray."""
        if name == '_left_singular_vector':
            return self._left_singular_vector
        if name == '_right_singular_vector':
            return self._right_singular_vector
        if name == '_error_registry':
            return self._error_registry
        if name == '_array':
            return self._array
        return getattr(self.array, name)
    
    def __repr__(self) -> str:
        return f"DimensionalArray({self.array.__repr__()})"
    
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.array.shape
    
    @property
    def ndim(self) -> int:
        return self.array.ndim
        
    def __truediv__(self, other: Union[int, float, complex, np.number, 'DimensionalArray']) -> 'DimensionalArray':
        """Support division with scalars or other DimensionalArray instances."""
        return self._divide(other)
    
    def __add__(self, other: Union[int, float, complex, 'DimensionalArray']) -> 'DimensionalArray':
        """Support addition with scalars or other DimensionalArray instances."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array + other.array, self.error_registry)
        return DimensionalArray(self.array + other, self.error_registry)
    
    def __radd__(self, other: Union[int, float, complex]) -> 'DimensionalArray':
        """Support right addition with scalars."""
        # This is called when other + self is invoked
        # Needed for sum() to work properly
        return DimensionalArray(other + self.array, self.error_registry)
        
    def __sub__(self, other: Union[int, float, 'DimensionalArray']) -> 'DimensionalArray':
        """Support subtraction with scalars or other DimensionalArray instances."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array - other.array, self.error_registry)
        return DimensionalArray(self.array - other, self.error_registry)
    
    def __float__(self):
        """Convert to float. Only works for scalar arrays."""
        if self.array.size != 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        return float(self.array.item())
    
    def __int__(self):
        """Convert to int. Only works for scalar arrays."""
        if self.array.size != 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        return int(self.array.item())
    
    def __complex__(self):
        """Convert to complex. Only works for scalar arrays."""
        if self.array.size != 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        return complex(self.array.item())
    
    def item(self):
        """Get the scalar value for single-element arrays."""
        return self.array.item()
    
    def __array__(self, dtype=None):
        """Convert to numpy array."""
        return np.asarray(self.array, dtype=dtype)
    
    def __pow__(self, power, modulo=None):
        """Support power operation."""
        if modulo is None:
            return DimensionalArray(np.power(self.array, power), self.error_registry)
        else:
            return DimensionalArray(pow(self.array, power, modulo), self.error_registry)
    
    def __matmul__(self, other: 'DimensionalArray') -> 'DimensionalArray':
        """Support matrix multiplication with @ operator."""
        if isinstance(other, DimensionalArray):
            other_array = other.array
        else:
            other_array = np.asarray(other)
        return DimensionalArray(self.array @ other_array, self.error_registry)
    
    def __rmatmul__(self, other) -> 'DimensionalArray':
        """Support right matrix multiplication with @ operator."""
        other_array = np.asarray(other)
        return DimensionalArray(other_array @ self.array, self.error_registry)

    def __neg__(self) -> 'DimensionalArray':
        """Support negation (-x)."""
        return DimensionalArray(-self.array, self.error_registry)

    def __rsub__(self, other: Union[int, float, complex]) -> 'DimensionalArray':
        """Support right subtraction."""
        return DimensionalArray(other - self.array, self.error_registry)

    def __abs__(self) -> 'DimensionalArray':
        """Support absolute value."""
        return DimensionalArray(np.abs(self.array), self.error_registry)
    
    def __eq__(self, other) -> 'DimensionalArray':
        """Support equality comparison."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array == other.array, self.error_registry)
        return DimensionalArray(self.array == other, self.error_registry)

    def __lt__(self, other) -> 'DimensionalArray':
        """Support less than comparison."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array < other.array, self.error_registry)
        return DimensionalArray(self.array < other, self.error_registry)

    def __le__(self, other) -> 'DimensionalArray':
        """Support less than or equal comparison."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array <= other.array, self.error_registry)
        return DimensionalArray(self.array <= other, self.error_registry)

    def __gt__(self, other) -> 'DimensionalArray':
        """Support greater than comparison."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array > other.array, self.error_registry)
        return DimensionalArray(self.array > other, self.error_registry)

    def __ge__(self, other) -> 'DimensionalArray':
        """Support greater than or equal comparison."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(self.array >= other.array, self.error_registry)
        return DimensionalArray(self.array >= other, self.error_registry)
    
    def reshape(self, *shape) -> 'DimensionalArray':
        """Reshape array."""
        return DimensionalArray(self.array.reshape(*shape), self.error_registry)

    def transpose(self, *axes) -> 'DimensionalArray':
        """Transpose array."""
        return DimensionalArray(self.array.transpose(*axes), self.error_registry)

    def flatten(self) -> 'DimensionalArray':
        """Flatten array to 1D."""
        return DimensionalArray(self.array.flatten(), self.error_registry)

    @property
    def T(self) -> 'DimensionalArray':
        """Array transpose."""
        return DimensionalArray(self.array.T, self.error_registry)
    
    @property
    def dtype(self):
        """Array data type."""
        return self.array.dtype

    def astype(self, dtype) -> 'DimensionalArray':
        """Cast array to specified type."""
        return DimensionalArray(self.array.astype(dtype), self.error_registry)

    def conjugate(self) -> 'DimensionalArray':
        """Complex conjugate."""
        return DimensionalArray(self.array.conjugate(), self.error_registry)

    @property
    def real(self) -> 'DimensionalArray':
        """Real part of array."""
        return DimensionalArray(self.array.real, self.error_registry)

    @property
    def imag(self) -> 'DimensionalArray':
        """Imaginary part of array."""
        return DimensionalArray(self.array.imag, self.error_registry)
    
    def sum(self, axis=None, keepdims=False):
        """Sum of array elements.
        
        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which to perform the sum
        keepdims : bool, optional
            If True, the axes which are reduced are left as dimensions of size one
            
        Returns
        -------
        sum_along_axis : DimensionalArray or float
            An array with the same shape as self, with specified axes removed if keepdims=False.
            If the sum is performed over the entire array, a float is returned.
        """
        result = self.array.sum(axis=axis, keepdims=keepdims)
        return DimensionalArray(result, self.error_registry) if isinstance(result, np.ndarray) else result

    def mean(self, axis=None, keepdims=False) -> 'DimensionalArray':
        """Mean of array elements."""
        return DimensionalArray(self.array.mean(axis=axis, keepdims=keepdims), self.error_registry)

    def max(self, axis=None, keepdims=False):
        """Maximum of array elements."""
        result = self.array.max(axis=axis, keepdims=keepdims)
        return DimensionalArray(result, self.error_registry) if isinstance(result, np.ndarray) else float(result)

    def min(self, axis=None, keepdims=False):
        """Minimum of array elements."""
        result = self.array.min(axis=axis, keepdims=keepdims)
        return DimensionalArray(result, self.error_registry) if isinstance(result, np.ndarray) else float(result)
    
    def copy(self) -> 'DimensionalArray':
        """Return a copy of the array."""
        return DimensionalArray(self.array.copy(), self.error_registry)

    @property
    def nbytes(self) -> int:
        """Total bytes consumed by the array."""
        return self.array.nbytes
    
    def __len__(self) -> int:
        """Support len() function."""
        return len(self.array)
    
    def __copy__(self):
        """Return a shallow copy of the DimensionalArray."""
        return DimensionalArray(self.array.copy(), error_registry=self.error_registry)

    def __deepcopy__(self, memo):
        """Return a deep copy of the DimensionalArray."""
        array_copy = copy.deepcopy(self.array, memo)
        registry_copy = copy.deepcopy(self.error_registry, memo)
        return DimensionalArray(array_copy, error_registry=registry_copy)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """Implement numpy ufunc protocol."""
        if method != '__call__':
            return NotImplemented

        def convert_to_array(obj):
            if isinstance(obj, DimensionalArray):
                return obj.array
            return obj

        # Track error info from inputs
        error_id = None
        error_registry = self.error_registry
        for input_arg in inputs:
            if isinstance(input_arg, DimensionalArray) and input_arg._error_id is not None:
                error_id = input_arg._error_id
                error_registry = input_arg.error_registry
                break

        inputs = tuple(convert_to_array(x) for x in inputs)
        result = getattr(ufunc, method)(*inputs, **kwargs)

        if isinstance(result, np.ndarray):
            da_result = DimensionalArray(result, error_registry)
            if error_id is not None:
                da_result._error_id = error_id
            return da_result
        elif isinstance(result, tuple):
            return tuple(
                DimensionalArray(x, error_registry) if isinstance(x, np.ndarray) else x 
                for x in result
            )
        return result

    def __mod__(self, other: Union[int, float, 'DimensionalArray']) -> 'DimensionalArray':
        """Implements modulo operation (%) for DimensionalArray"""
        if isinstance(other, DimensionalArray):
            return self - (self / other).floor() * other
        return self - (self / other).floor() * other

    def __rmod__(self, other: Union[int, float]) -> 'DimensionalArray':
        """Implements right-hand modulo operation for DimensionalArray"""
        return other - (other / self).floor() * self

    def __floordiv__(self, other: Union[int, float, 'DimensionalArray']) -> 'DimensionalArray':
        """Implements floor division (//) for DimensionalArray"""
        if isinstance(other, DimensionalArray):
            return (self / other).floor()
        return (self / other).floor()

    def __rfloordiv__(self, other: Union[int, float]) -> 'DimensionalArray':
        """Implements right-hand floor division (//) for DimensionalArray"""
        return (other / self).floor()

    def floor(self) -> 'DimensionalArray':
        """Return the floor of the input, element-wise."""
        return DimensionalArray(np.floor(self.array), self.error_registry)

    def remainder(self, other: Union[int, float, 'DimensionalArray']) -> 'DimensionalArray':
        """Return element-wise remainder of division.
        
        Computes the remainder complementary to the __floordiv__ quotient.
        Result has the same sign as the divisor."""
        if isinstance(other, DimensionalArray):
            return DimensionalArray(np.remainder(self.array, other.array), self.error_registry)
        return DimensionalArray(np.remainder(self.array, other), self.error_registry)

def array(array_like: Any, dtype: Any = None, error_registry: Optional[ErrorRegistry] = None) -> DimensionalArray:
    """
    Create a DimensionalArray.
    
    Parameters:
        array_like: Input array or array-like object
        dtype: Data type for the array (numpy dtype)
        error_registry: Optional error registry for tracking dimensional operations
    
    Returns:
        DimensionalArray: A new array instance
    """
    return DimensionalArray(array_like, error_registry=error_registry, dtype=dtype)
