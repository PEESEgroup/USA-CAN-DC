"""Merge Canada outputs into ReEDS_required_data templates.

This script appends rows from ``examples/canada/output`` to files with the same
name in ``ReEDS_required_data`` and writes merged files to
``examples/canada/merged``.

For H5 files, dataset storage settings (compression/chunks/shuffle/etc.) and
group/file structure are cloned from the ReEDS template to preserve optimization
and format consistency.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Set

import h5py
import numpy as np
import pandas as pd


CSV_FILES = [
    "supplycurve_upv-reference.csv",
    "supplycurve_wind-ons-reference.csv",
    "supplycurve_wind-ofs-reference.csv",
]

H5_FILES = [
    "sitemap.h5",
    "interconnection_land.h5",
    "interconnection_offshore.h5",
]


def _decode_if_bytes(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "S":
        return arr.astype("U")
    return arr


def _coerce_to_target_dtype(
    source_values: np.ndarray,
    target_dtype: np.dtype,
    dataset_name: str,
    reeds_values: np.ndarray,
) -> np.ndarray:
    target_kind = np.dtype(target_dtype).kind
    src = np.asarray(source_values)

    if target_kind in ("i", "u"):
        try:
            return src.astype(target_dtype)
        except (TypeError, ValueError):
            if dataset_name != "trans_gid":
                raise ValueError(
                    f"Cannot coerce dataset '{dataset_name}' from {src.dtype} to {target_dtype}"
                )
            return _hash_map_strings_to_int32(src, reeds_values)

    if target_kind == "f":
        return src.astype(target_dtype)

    if target_kind == "b":
        return src.astype(np.bool_)

    if target_kind in ("S", "U"):
        return _decode_if_bytes(src).astype(target_dtype)

    raise TypeError(
        f"Unsupported dtype coercion for dataset '{dataset_name}': {src.dtype} -> {target_dtype}"
    )


def _hash_to_int32(label: str, salt: int = 0) -> np.int32:
    payload = f"{label}|{salt}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # Keep in signed int32 positive range.
    value = int.from_bytes(digest[:8], "little", signed=False) % 2_147_483_647
    if value == 0:
        value = 1
    return np.int32(value)


def _hash_map_strings_to_int32(source_values: np.ndarray, reeds_values: np.ndarray) -> np.ndarray:
    labels = _decode_if_bytes(np.asarray(source_values)).astype(str)
    out = np.empty(labels.shape, dtype=np.int32)

    used_ids: Set[int] = set(np.asarray(reeds_values).astype(np.int64).tolist())
    label_to_id: Dict[str, int] = {}
    id_to_label: Dict[int, str] = {}

    # Deterministic mapping independent of input row order.
    for label in sorted(set(labels.tolist())):
        salt = 0
        while True:
            candidate = int(_hash_to_int32(label, salt))
            occupied_by = id_to_label.get(candidate)
            if candidate not in used_ids or occupied_by == label:
                label_to_id[label] = candidate
                id_to_label[candidate] = label
                used_ids.add(candidate)
                break
            salt += 1

    for i, label in enumerate(labels):
        out[i] = np.int32(label_to_id[label])

    return out


def _dataset_create_kwargs(template_ds: h5py.Dataset) -> Dict[str, object]:
    kwargs: Dict[str, object] = {}
    if template_ds.chunks is not None:
        kwargs["chunks"] = template_ds.chunks
    if template_ds.compression is not None:
        kwargs["compression"] = template_ds.compression
        kwargs["compression_opts"] = template_ds.compression_opts
    if template_ds.shuffle:
        kwargs["shuffle"] = template_ds.shuffle
    if template_ds.fletcher32:
        kwargs["fletcher32"] = template_ds.fletcher32
    if template_ds.scaleoffset is not None:
        kwargs["scaleoffset"] = template_ds.scaleoffset
    if template_ds.fillvalue is not None:
        kwargs["fillvalue"] = template_ds.fillvalue
    if template_ds.maxshape is not None and tuple(template_ds.maxshape) != tuple(template_ds.shape):
        kwargs["maxshape"] = template_ds.maxshape
    return kwargs


def merge_csv_file(reeds_path: Path, canada_path: Path, out_path: Path) -> None:
    left = pd.read_csv(reeds_path)
    right = pd.read_csv(canada_path)
    if list(left.columns) != list(right.columns):
        raise ValueError(
            f"CSV columns mismatch for {reeds_path.name}: "
            f"ReEDS={list(left.columns)}, Canada={list(right.columns)}"
        )
    merged = pd.concat([left, right], ignore_index=True)
    merged.to_csv(out_path, index=False)


def merge_h5_file(
    reeds_path: Path,
    canada_path: Path,
    out_path: Path,
) -> None:
    with h5py.File(reeds_path, "r") as f_reeds, h5py.File(canada_path, "r") as f_canada, h5py.File(
        out_path, "w"
    ) as f_out:
        for k, v in f_reeds.attrs.items():
            f_out.attrs[k] = v

        if "data" not in f_reeds or "data" not in f_canada:
            raise ValueError(f"Expected group 'data' in both files: {reeds_path.name}")

        g_reeds = f_reeds["data"]
        g_canada = f_canada["data"]
        g_out = f_out.create_group("data")

        for k, v in g_reeds.attrs.items():
            g_out.attrs[k] = v

        for name in g_reeds.keys():
            if name not in g_canada:
                raise ValueError(f"Canada file missing dataset '{name}' in {canada_path.name}")

            ds_reeds = g_reeds[name]
            ds_canada = g_canada[name]

            reeds_values = ds_reeds[()]
            canada_values = ds_canada[()]

            if name == "columns":
                if not np.array_equal(reeds_values, canada_values):
                    raise ValueError(f"'columns' dataset mismatch in {reeds_path.name}")
                merged_values = reeds_values
            else:
                if ds_reeds.ndim == 0 or ds_canada.ndim == 0:
                    raise ValueError(f"Scalar dataset not supported for append merge: {name}")
                coerced_canada = _coerce_to_target_dtype(
                    canada_values, ds_reeds.dtype, name, reeds_values
                )
                merged_values = np.concatenate([reeds_values, coerced_canada], axis=0)

            out_ds = g_out.create_dataset(
                name,
                data=merged_values,
                dtype=ds_reeds.dtype,
                **_dataset_create_kwargs(ds_reeds),
            )
            for ak, av in ds_reeds.attrs.items():
                out_ds.attrs[ak] = av


def merge_all(reeds_dir: Path, canada_out_dir: Path, merged_dir: Path) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)

    for name in CSV_FILES:
        reeds_path = reeds_dir / name
        canada_path = canada_out_dir / name
        out_path = merged_dir / name
        if not reeds_path.exists() or not canada_path.exists():
            raise FileNotFoundError(f"Missing CSV input for merge: {reeds_path} | {canada_path}")
        merge_csv_file(reeds_path, canada_path, out_path)

    for name in H5_FILES:
        reeds_path = reeds_dir / name
        canada_path = canada_out_dir / name
        out_path = merged_dir / name
        if not reeds_path.exists() or not canada_path.exists():
            raise FileNotFoundError(f"Missing H5 input for merge: {reeds_path} | {canada_path}")
        merge_h5_file(reeds_path, canada_path, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reeds-dir",
        type=Path,
        default=Path("ReEDS_required_data"),
        help="Folder containing baseline ReEDS-required files.",
    )
    parser.add_argument(
        "--canada-output-dir",
        type=Path,
        default=Path("examples/canada/output"),
        help="Folder containing generated Canada output files.",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=Path("examples/canada/merged"),
        help="Output folder for merged files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    merge_all(ns.reeds_dir, ns.canada_output_dir, ns.merged_dir)
    print(f"Merged files written to: {ns.merged_dir}")
