"""
Check that the train and test folders of a split have no clip and no speaker in common.

Only file names are read; the files are not opened. The speaker comes from the file name
(corpus_speaker_id_label_type), not from metadata_detailed.csv: if a clip was found for the wrong
speaker, the CSV has the wrong speaker too.

A person with several speaker names (SAGA V9 and SAGAplus V9K2) is not recognised.

Usage:
    python train_test_split/check_split.py SPLIT_DIR [--extension .npz]

Exit code is 0 if nothing is in both sets, 1 otherwise.
"""

import argparse
import sys
from pathlib import Path


def find_overlap(split_dir: Path, extension: str = ".npz"):
    """Return the file names and the speakers (corpus_speaker) that are in both train and test."""
    names = {}
    for set_name in ("train", "test"):
        names[set_name] = {path.name for path in (split_dir / set_name).rglob(f"*{extension}")}
        if not names[set_name]:
            raise FileNotFoundError(f"No {extension} files found in {split_dir / set_name}")
    speakers = {
        set_name: {Path(name).stem.rsplit("_", 3)[0] for name in files} for set_name, files in names.items()
    }
    return names["train"] & names["test"], speakers["train"] & speakers["test"]


def main():
    parser = argparse.ArgumentParser(description="Check that train and test have no clip or speaker in common.")
    parser.add_argument("split_dir", type=Path, help="Folder that contains train/ and test/")
    parser.add_argument("--extension", default=".npz", help="Extension of the files (default: .npz)")
    args = parser.parse_args()

    files, speakers = find_overlap(args.split_dir, args.extension)
    for title, items in (("Files", files), ("Speakers", speakers)):
        print(f"{title} in both train and test: {len(items)}")
        for item in sorted(items)[:20]:
            print(f"  {item}")
    return 1 if files or speakers else 0


if __name__ == "__main__":
    sys.exit(main())
