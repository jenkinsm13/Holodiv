"""Image normalization with zero-valued illumination."""

import holodiv as hd


def main() -> None:
    # Grayscale image and illumination map with dark pixels
    image = hd.array([
        [0, 50, 100],
        [150, 200, 0],
    ])
    illumination = hd.array([
        [1, 0, 2],
        [3, 4, 0],
    ])

    normalized = image / illumination

    print("Image:\n", image.array)
    print("Illumination:\n", illumination.array)
    print("Normalized image:\n", normalized.array)

    # Sample another estimate for the pixels with zero illumination.
    elevated = normalized.elevate()
    print("Elevated normalized image:\n", elevated.array)


if __name__ == "__main__":
    main()
