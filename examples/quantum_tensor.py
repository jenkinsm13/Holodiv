"""Quantum tensor dimensional reduction example."""

import holodiv as hd


def main() -> None:
    # Construct a simple 3-qubit state
    data = [[[1, 0], [0, 1]],
            [[0, 1], [1, 0]]]
    qt = hd.quantum.QuantumTensor(data, physical_dims=(2, 2, 2))

    print("Original tensor shape:", qt.data.shape)

    # Reduce tensor dimensions while preserving entanglement
    reduced = qt.reduce_dimension(target_dims=2)
    print("Reduced tensor shape:", reduced.data.shape)

    # QuantumTensor.elevate perturbs amplitudes in the reduced tensor shape.
    elevated = reduced.elevate()
    print("Elevated tensor shape:", elevated.data.shape)


if __name__ == "__main__":
    main()
