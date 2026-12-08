"""Central configuration and restart-safe path helpers for Colab and local runs."""

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Optional


@dataclass
class ProjectConfig:
    """Configuration for dataset paths, preprocessing, PHOC, features, and caching."""

    # Persistent storage root (Google Drive in Colab, or local folder when running offline)
    project_root: str = "/content/drive/MyDrive/English_Script_Retrieval"
    # Fast ephemeral workspace for extracted archives in Colab
    local_work_root: str = "/content/iam_work"

    # Dataset source archives / metadata inside dataset_dir
    words_tgz_name: str = "words.tgz"
    xml_tar_name: str = "xml.tar"
    words_txt_name: str = "words.txt"

    # Split parameters (writer-independent)
    val_size: float = 0.20  # First split: 80% train, 20% temp
    test_fraction_of_temp: float = 0.50  # Second split: 10% val, 10% test
    random_state: int = 42

    # Image validity filtering
    min_short_side: int = 3
    min_long_side: int = 10

    # Canonical normalized canvas dimensions (height x width)
    target_height: int = 48
    target_width: int = 160

    # PHOC parameters
    unigram_levels: tuple = (1, 2, 3, 4, 5)
    bigram_levels: tuple = (2,)
    num_bigrams: int = 50
    phoc_overlap_threshold: float = 0.5

    @property
    def dataset_dir(self) -> str:
        return os.path.join(self.project_root, "dataset")

    @property
    def splits_dir(self) -> str:
        return os.path.join(self.dataset_dir, "splits")

    @property
    def features_dir(self) -> str:
        return os.path.join(self.project_root, "features")

    @property
    def models_dir(self) -> str:
        return os.path.join(self.project_root, "models")

    @property
    def results_dir(self) -> str:
        return os.path.join(self.project_root, "results")

    @property
    def notebooks_dir(self) -> str:
        return os.path.join(self.project_root, "notebooks")

    @property
    def iam_images_dir(self) -> str:
        return os.path.join(self.local_work_root, "IAM_Dataset")

    @property
    def iam_xml_dir(self) -> str:
        return os.path.join(self.local_work_root, "IAM_XML")

    @property
    def words_tgz_path(self) -> str:
        return os.path.join(self.dataset_dir, self.words_tgz_name)

    @property
    def xml_tar_path(self) -> str:
        return os.path.join(self.dataset_dir, self.xml_tar_name)

    @property
    def words_txt_path(self) -> str:
        return os.path.join(self.dataset_dir, self.words_txt_name)

    def ensure_dirs(self) -> None:
        """Create all persistent and working directories if missing."""
        for path in (
            self.project_root,
            self.dataset_dir,
            self.splits_dir,
            self.features_dir,
            self.models_dir,
            self.results_dir,
            self.notebooks_dir,
            self.local_work_root,
            self.iam_images_dir,
            self.iam_xml_dir,
        ):
            os.makedirs(path, exist_ok=True)

    def save(self, path: Optional[str] = None) -> str:
        """Persist config to JSON for restart-safe Colab runs."""
        target = path or os.path.join(self.project_root, "project_config.json")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return target

    @classmethod
    def load(cls, path: str) -> "ProjectConfig":
        """Load config from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "unigram_levels" in data:
            data["unigram_levels"] = tuple(data["unigram_levels"])
        if "bigram_levels" in data:
            data["bigram_levels"] = tuple(data["bigram_levels"])
        return cls(**data)
