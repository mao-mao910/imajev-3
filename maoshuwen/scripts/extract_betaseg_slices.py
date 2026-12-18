
import argparse
from pathlib import Path

import numpy as np
import tifffile


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=5)

    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)

    if not source.is_file():
        raise FileNotFoundError(source)

    if args.count <= 0:
        raise ValueError("--count must be positive")

    with tifffile.TiffFile(source) as tif:

        series = tif.series[0]

        shape = series.shape
        axes = series.axes
        dtype = series.dtype

        print("Source:", source)
        print("Shape:", shape)
        print("Axes:", axes)
        print("Dtype:", dtype)
        print("Pages:", len(series.pages))

        # Support 3D grayscale image stacks.
        if len(shape) != 3 or axes not in ("ZYX", "QYX"):
            raise ValueError(
                f"Expected ZYX or QYX volume, "
                f"got {shape}, {axes}"
            )

        # Preserve original pixel intensities.
        if dtype != np.uint8:
            raise ValueError(
                f"Expected uint8, got {dtype}"
            )

        depth, height, width = shape

        # Confirm that each page is one 2D slice.
        if len(series.pages) != depth:
            raise ValueError(
                f"Page count {len(series.pages)} "
                f"does not match depth {depth}"
            )

        count = min(args.count, depth)

        if count == 1:
            indices = np.array([depth // 2])
        else:
            indices = np.unique(
                np.linspace(
                    0.1 * (depth - 1),
                    0.9 * (depth - 1),
                    count
                ).astype(int)
            )

        print("Selected slices:", indices.tolist())

        output.mkdir(parents=True, exist_ok=True)

        paths = [
            output / f"{source.stem}_z{z:04d}.tif"
            for z in indices
        ]

        # Prevent overwriting previous experiments.
        for path in paths:
            if path.exists():
                raise FileExistsError(path)

        for z, path in zip(indices, paths):

            # Read only the selected page.
            image = series.pages[int(z)].asarray()

            if image.ndim != 2:
                raise ValueError(
                    f"Slice {z} is not 2D: {image.shape}"
                )

            if image.shape != (height, width):
                raise ValueError(
                    f"Unexpected slice shape: {image.shape}"
                )

            if image.dtype != np.uint8:
                raise ValueError(
                    f"Unexpected slice dtype: {image.dtype}"
                )

            image = np.ascontiguousarray(image)

            tifffile.imwrite(
                path,
                image,
                photometric="minisblack",
                compression=None,
                metadata={"axes": "YX"}
            )

            print(
                f"Saved: {path.name}, "
                f"shape={image.shape}, "
                f"dtype={image.dtype}, "
                f"min={image.min()}, "
                f"max={image.max()}"
            )

    print("Extraction completed.")
    print("Output:", output.resolve())


if __name__ == "__main__":
    main()
