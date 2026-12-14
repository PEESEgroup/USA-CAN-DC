from __future__ import annotations

import re
import shutil
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MULTI_YEAR_DIR = ROOT / "inputs" / "variability" / "multi_year"
BA_THRESHOLD = 137

FILE_GROUPS = [
    (
        MULTI_YEAR_DIR / "upv-reference_ba.h5",
        [
            MULTI_YEAR_DIR / "upv-open_ba.h5",
            MULTI_YEAR_DIR / "upv-limited_ba.h5",
        ],
    ),
    (
        MULTI_YEAR_DIR / "wind-ofs_radial-reference_ba.h5",
        [
            MULTI_YEAR_DIR / "wind-ofs_radial-open_ba.h5",
            MULTI_YEAR_DIR / "wind-ofs_radial-limited_ba.h5",
        ],
    ),
    (
        MULTI_YEAR_DIR / "wind-ons-reference_ba.h5",
        [
            MULTI_YEAR_DIR / "wind-ons-open_ba.h5",
            MULTI_YEAR_DIR / "wind-ons-limited_ba.h5",
        ],
    ),
]


def decode_ascii(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8", "ignore") for value in values.tolist()]


def encode_ascii(strings: list[str], dtype: np.dtype) -> np.ndarray:
    width = max(dtype.itemsize, max(len(s.encode("utf-8")) for s in strings))
    return np.asarray(strings, dtype=f"S{width}")


def is_canadian_ba_column(column: str) -> bool:
    match = re.search(r"\|p(\d+)$", column)
    return bool(match and int(match.group(1)) >= BA_THRESHOLD)


def load_reference_columns(reference_path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(reference_path, "r") as ref:
        columns = decode_ascii(ref["columns"][:])
        selected_indices = [idx for idx, col in enumerate(columns) if is_canadian_ba_column(col)]
        if not selected_indices:
            raise ValueError(f"No BA columns >= p{BA_THRESHOLD} found in {reference_path.name}")

        selected_columns = [columns[idx] for idx in selected_indices]
        selected_data = ref["data"][:, selected_indices]
        index_0 = ref["index_0"][:]
        index_names = ref["index_names"][:]
        return selected_columns, selected_data, index_0, index_names


def validate_target_structure(
    target_path: Path,
    reference_index_0: np.ndarray,
    reference_index_names: np.ndarray,
) -> None:
    with h5py.File(target_path, "r") as target:
        if target["data"].shape[0] != len(reference_index_0):
            raise ValueError(
                f"Row count mismatch between {target_path.name} and reference file"
            )
        if not np.array_equal(target["index_0"][:], reference_index_0):
            raise ValueError(
                f"index_0 mismatch between {target_path.name} and reference file"
            )
        if not np.array_equal(target["index_names"][:], reference_index_names):
            raise ValueError(
                f"index_names mismatch between {target_path.name} and reference file"
            )


def rewrite_target_file(
    target_path: Path,
    reference_columns: list[str],
    reference_data: np.ndarray,
) -> tuple[int, int]:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")

    with h5py.File(target_path, "r") as src:
        existing_columns = decode_ascii(src["columns"][:])
        existing_index = {col: idx for idx, col in enumerate(existing_columns)}

        columns_to_append = [col for col in reference_columns if col not in existing_index]
        columns_to_keep = existing_columns + columns_to_append

        overwrite_pairs = [
            (existing_index[col], ref_idx)
            for ref_idx, col in enumerate(reference_columns)
            if col in existing_index
        ]
        append_pairs = [
            (len(existing_columns) + idx, reference_columns.index(col))
            for idx, col in enumerate(columns_to_append)
        ]

        row_chunk = src["data"].chunks[0] if src["data"].chunks else min(2048, src["data"].shape[0])
        with h5py.File(tmp_path, "w") as dst:
            dst.create_dataset("index_0", data=src["index_0"][:], dtype=src["index_0"].dtype)
            dst.create_dataset(
                "index_names",
                data=src["index_names"][:],
                dtype=src["index_names"].dtype,
            )
            encoded_columns = encode_ascii(columns_to_keep, src["columns"].dtype)
            dst.create_dataset("columns", data=encoded_columns, dtype=encoded_columns.dtype)

            data_ds = dst.create_dataset(
                "data",
                shape=(src["data"].shape[0], len(columns_to_keep)),
                dtype=src["data"].dtype,
                compression=src["data"].compression,
                compression_opts=src["data"].compression_opts,
                chunks=src["data"].chunks,
            )

            for start in range(0, src["data"].shape[0], row_chunk):
                end = min(start + row_chunk, src["data"].shape[0])
                block = np.empty((end - start, len(columns_to_keep)), dtype=src["data"].dtype)
                block[:, : len(existing_columns)] = src["data"][start:end]

                for target_idx, ref_idx in overwrite_pairs:
                    block[:, target_idx] = reference_data[start:end, ref_idx].astype(src["data"].dtype, copy=False)
                for target_idx, ref_idx in append_pairs:
                    block[:, target_idx] = reference_data[start:end, ref_idx].astype(src["data"].dtype, copy=False)

                data_ds[start:end] = block

    shutil.move(tmp_path, target_path)
    return len(overwrite_pairs), len(append_pairs)


def main() -> None:
    for reference_path, target_paths in FILE_GROUPS:
        reference_columns, reference_data, reference_index_0, reference_index_names = (
            load_reference_columns(reference_path)
        )
        print(
            f"{reference_path.name}: selected {len(reference_columns)} columns "
            f"with BA >= p{BA_THRESHOLD}"
        )

        for target_path in target_paths:
            validate_target_structure(target_path, reference_index_0, reference_index_names)
            overwritten, appended = rewrite_target_file(
                target_path=target_path,
                reference_columns=reference_columns,
                reference_data=reference_data,
            )
            print(
                f"  {target_path.name}: overwritten {overwritten} columns, "
                f"appended {appended} columns"
            )


if __name__ == "__main__":
    main()
