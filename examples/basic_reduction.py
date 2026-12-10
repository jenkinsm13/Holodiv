"""Basic dimensional reduction demonstration."""

import holodiv as hd


def main() -> None:
    # Create a 2D array and divide by zero to trigger dimensional reduction
    arr = hd.array([[1, 2, 3], [4, 5, 6]])
    reduced = arr / 0

    print("Original shape:", arr.shape)
    print("Reduced representation:", reduced.array)

    # Reconstruct the original dimensions
    reconstructed = reduced.elevate()
    print("Reconstructed shape:", reconstructed.shape)
    print("Reconstructed array:\n", reconstructed.array)

    # Inspect the stored error information
    registry = hd.get_registry()
    # The record ID is internal. Use elevate() for reconstruction in application code.
    error = registry.retrieve(reduced._error_id)
    print("Stored error reduction type:", error.reduction_type)
    print("Error tensor shape:", error.error_tensor.shape)


if __name__ == "__main__":
    main()
