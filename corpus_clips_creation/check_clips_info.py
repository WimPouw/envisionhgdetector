"""
Check that every clip in every clips info file has padded_start and padded_end.

For legacy files only: clips info files written before the pipeline saved the padded times lack
them, and are only updated when the pipeline runs with legacy_conversion: true and finds the
source video. Files the pipeline writes now always have both fields.

Usage:
    python corpus_clips_creation/check_clips_info.py CLIPS_INFO_DIR

Works on ClipsInfo/ and on ClipsInfo_stripped/. Uses only the standard library.
Exit code is 0 if every clip has both fields, 1 otherwise.
"""

import argparse
import json
import sys
from pathlib import Path

REQUIRED_FIELDS = ("padded_start", "padded_end")


def find_missing(clips_info_dir: Path):
    """Return {file name: number of clips without one of REQUIRED_FIELDS}, and the number of files and clips."""
    paths = sorted(clips_info_dir.glob("*_clips_info.json"))
    if not paths:
        raise FileNotFoundError(f"No *_clips_info.json files found in {clips_info_dir}")
    missing, n_clips = {}, 0
    for path in paths:
        clips = json.loads(path.read_text())
        n_clips += len(clips)
        n_missing = sum(any(field not in clip for field in REQUIRED_FIELDS) for clip in clips)
        if n_missing:
            missing[path.name] = (n_missing, len(clips))
    return missing, len(paths), n_clips


def main():
    parser = argparse.ArgumentParser(description="Check that every clip has padded_start and padded_end (legacy check).")
    parser.add_argument("clips_info_dir", type=Path, help="Folder with the *_clips_info.json files")
    args = parser.parse_args()

    missing, n_files, n_clips = find_missing(args.clips_info_dir)
    if not missing:
        print(f"OK: all {n_clips} clips in {n_files} files have {' and '.join(REQUIRED_FIELDS)}.")
        sys.exit(0)
    print(f"{len(missing)} of {n_files} files have clips without {' or '.join(REQUIRED_FIELDS)}:")
    for name, (n_missing, total) in missing.items():
        print(f"  {name}: {n_missing} of {total} clips")
    print(f"{sum(n for n, _ in missing.values())} of {n_clips} clips in total. "
          "Run the pipeline with legacy_conversion: true and the source videos in place to add them.")
    sys.exit(1)


if __name__ == "__main__":
    main()
