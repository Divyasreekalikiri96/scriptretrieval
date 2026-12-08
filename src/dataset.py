"""Stage 2: IAM dataset preparation, XML writer mapping, and writer-independent splits."""

import json
import os
import sys
import tarfile
from typing import Dict, Optional, Tuple
import xml.etree.ElementTree as ET

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


def _safe_extract(archive: tarfile.TarFile, dest_dir: str) -> None:
    """Extract tar archive safely across Python versions (avoiding 3.14 warning)."""
    if sys.version_info >= (3, 12):
        archive.extractall(path=dest_dir, filter="data")
    else:
        archive.extractall(path=dest_dir)


def extract_archives_if_needed(
    words_tgz_path: str,
    xml_tar_path: str,
    images_dir: str,
    xml_dir: str,
    force: bool = False,
) -> Tuple[bool, bool]:
    """Extract IAM word PNGs and XML files to fast local storage if not already extracted.

    Uses marker files (`.extracted_ok`) so Colab runtime restarts only extract once per VM.
    Returns (extracted_images, extracted_xml).
    """
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(xml_dir, exist_ok=True)

    img_marker = os.path.join(images_dir, ".extracted_ok")
    xml_marker = os.path.join(xml_dir, ".extracted_ok")

    extracted_images = False
    extracted_xml = False

    if force or not os.path.isfile(img_marker):
        if not os.path.isfile(words_tgz_path):
            raise FileNotFoundError(f"IAM words archive not found: {words_tgz_path}")
        with tarfile.open(words_tgz_path, "r:gz") as archive:
            _safe_extract(archive, images_dir)
        with open(img_marker, "w", encoding="utf-8") as f:
            f.write("ok\n")
        extracted_images = True

    if force or not os.path.isfile(xml_marker):
        if not os.path.isfile(xml_tar_path):
            raise FileNotFoundError(f"IAM XML archive not found: {xml_tar_path}")
        with tarfile.open(xml_tar_path, "r:") as archive:
            _safe_extract(archive, xml_dir)
        with open(xml_marker, "w", encoding="utf-8") as f:
            f.write("ok\n")
        extracted_xml = True

    return extracted_images, extracted_xml


def parse_xml_writers(xml_dir: str) -> Dict[str, str]:
    """Build form_id -> writer_id mapping from extracted IAM XML files."""
    form_writer: Dict[str, str] = {}
    for root_dir, _, files in os.walk(xml_dir):
        for filename in files:
            if not filename.endswith(".xml"):
                continue
            xml_path = os.path.join(root_dir, filename)
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                form_id = root.attrib.get("id")
                writer_id = root.attrib.get("writer-id")
                if form_id and writer_id:
                    form_writer[form_id] = str(writer_id)
            except ET.ParseError:
                continue
    return form_writer


def parse_words_metadata(
    words_txt_path: str,
    images_dir: str,
    form_writer: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Parse IAM words.txt into a DataFrame with relative paths and true writer IDs."""
    if not os.path.isfile(words_txt_path):
        raise FileNotFoundError(f"words.txt not found: {words_txt_path}")

    records = []
    missing_images = 0

    with open(words_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=8)
            if len(parts) != 9:
                continue
            word_id, status, graylevel, x, y, width, height, tag, transcription = parts
            id_parts = word_id.split("-")
            if len(id_parts) < 2:
                continue

            first_folder = id_parts[0]
            second_folder = "-".join(id_parts[:2])
            rel_path = os.path.join(first_folder, second_folder, f"{word_id}.png")
            image_path = os.path.join(images_dir, rel_path)

            if not os.path.isfile(image_path):
                missing_images += 1
                continue

            form_id = second_folder
            writer_id = form_writer.get(form_id) if form_writer else None

            records.append(
                {
                    "word_id": word_id,
                    "form_id": form_id,
                    "writer_id": writer_id,
                    "status": status,
                    "tag": tag,
                    "transcription": transcription,
                    "rel_path": rel_path.replace("\\", "/"),
                    "image_path": image_path,
                }
            )

    df = pd.DataFrame(records)
    if missing_images > 0:
        df.attrs["missing_images"] = missing_images
    return df


def check_valid_image(
    path: str,
    min_short_side: int = 3,
    min_long_side: int = 10,
) -> Tuple[bool, int, int]:
    """Validate that an image opens cleanly and is not degenerate (e.g. 1x1)."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
        short_side = min(width, height)
        long_side = max(width, height)
        is_valid = short_side >= min_short_side and long_side >= min_long_side
        return is_valid, int(width), int(height)
    except Exception:
        return False, 0, 0


def filter_dataset(
    df: pd.DataFrame,
    min_short_side: int = 3,
    min_long_side: int = 10,
    require_ok_status: bool = True,
    require_writer_id: bool = True,
) -> pd.DataFrame:
    """Filter IAM records before splitting so saved CSVs stay aligned with features."""
    filtered = df.copy()
    if require_ok_status:
        filtered = filtered[filtered["status"] == "ok"]
    if require_writer_id:
        filtered = filtered[filtered["writer_id"].notna()]

    filtered["transcription"] = filtered["transcription"].astype(str)
    filtered = filtered[filtered["transcription"].str.strip() != ""].copy()

    validity = filtered["image_path"].apply(
        lambda p: check_valid_image(p, min_short_side=min_short_side, min_long_side=min_long_side)
    )
    filtered["is_valid_img"] = [v[0] for v in validity]
    filtered["orig_width"] = [v[1] for v in validity]
    filtered["orig_height"] = [v[2] for v in validity]

    filtered = filtered[filtered["is_valid_img"]].drop(columns=["is_valid_img"]).reset_index(drop=True)
    filtered["is_alnum"] = filtered["transcription"].apply(
        lambda w: any(ch.isalnum() for ch in str(w))
    )
    return filtered


def create_writer_independent_splits(
    df_clean: pd.DataFrame,
    splits_dir: str,
    val_size: float = 0.20,
    test_fraction_of_temp: float = 0.50,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Split cleaned IAM DataFrame into writer-disjoint train/val/test sets and persist CSVs."""
    if df_clean["writer_id"].isna().any():
        raise ValueError("Cannot create writer-independent splits with missing writer_id values.")

    split1 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, temp_idx = next(split1.split(df_clean, groups=df_clean["writer_id"]))
    train_df = df_clean.iloc[train_idx].reset_index(drop=True)
    temp_df = df_clean.iloc[temp_idx].reset_index(drop=True)

    split2 = GroupShuffleSplit(
        n_splits=1, test_size=test_fraction_of_temp, random_state=random_state
    )
    val_idx, test_idx = next(split2.split(temp_df, groups=temp_df["writer_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    train_writers = set(train_df["writer_id"].astype(str))
    val_writers = set(val_df["writer_id"].astype(str))
    test_writers = set(test_df["writer_id"].astype(str))

    assert len(train_writers & val_writers) == 0, "Writer overlap between train and validation!"
    assert len(train_writers & test_writers) == 0, "Writer overlap between train and test!"
    assert len(val_writers & test_writers) == 0, "Writer overlap between validation and test!"

    os.makedirs(splits_dir, exist_ok=True)
    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "validation.csv"), index=False)
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False)

    summary = {
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "test_images": int(len(test_df)),
        "train_writers": int(len(train_writers)),
        "val_writers": int(len(val_writers)),
        "test_writers": int(len(test_writers)),
        "overlap_train_val": 0,
        "overlap_train_test": 0,
        "overlap_val_test": 0,
        "random_state": random_state,
    }
    with open(os.path.join(splits_dir, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return train_df, val_df, test_df, summary


def load_splits(
    splits_dir: str,
    images_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted split CSVs and re-resolve image_path if images_dir is given."""
    dfs = []
    for fname in ("train.csv", "validation.csv", "test.csv"):
        csv_path = os.path.join(splits_dir, fname)
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Split CSV not found: {csv_path}")
        df = pd.read_csv(csv_path, dtype={"writer_id": str, "transcription": str})
        df["transcription"] = df["transcription"].fillna("").astype(str)
        if images_dir and "rel_path" in df.columns:
            df["image_path"] = df["rel_path"].apply(
                lambda r: os.path.join(images_dir, *str(r).split("/"))
            )
        dfs.append(df)
    return dfs[0], dfs[1], dfs[2]
