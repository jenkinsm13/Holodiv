"""Demonstrate NumPy compatibility of Holodiv."""

import holodiv as hd


def main() -> None:
    a = hd.array([[1, 2], [3, 4]])
    b = hd.array([[2, 0], [0, 2]])

    # Use NumPy-style operations through the hd namespace
    c = hd.matmul(a, b)
    print("Matrix product:\n", c.array)

    # Apply element-wise functions
    s = hd.sin(a)
    print("Sine of array:\n", s.array)

    # Safe division by zero with reconstruction
    reduced = b / 0
    print("Reduced after division by zero:\n", reduced.array)
    print("Elevated back:\n", reduced.elevate().array)

    # Example of a linear algebra routine
    logm_a = hd.linalg.logm(a)
    print("Matrix logarithm:\n", logm_a.array)


if __name__ == "__main__":
    main()
