from pathlib import Path

from utils.model_selection import MODEL_NAMES


MODEL_LABELS = {name.lower() for name in MODEL_NAMES.values()}


def sequence_path(label, paths):
    label = label.lower()
    if label == "target":
        return Path(paths["test_path"])
    if label in MODEL_LABELS:
        return Path(paths["gen_path"])
    return Path(paths["data_path"]) / label
