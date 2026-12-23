"""
Compare an old and a new version of a split dataset folder.

NOTE: This script does NOT open the files or check their content (poses).
It only compares folder structure, file counts, file names (and optionally
file sizes, read from filesystem metadata), to make sure the split is the
same as in the older version.

Checks, per folder level (walking both trees together):
    1. subfolder names
    2. file count
    3. file names
    4. extension changes (same stem, different extension)
    5. file sizes (only with --check-sizes)
Then, across the whole tree:
    - files that moved to a different folder (e.g. train/X -> test/X)
    - a per-folder count table (old vs new)
    - metadata_detailed.csv: per file, whether corpus / speaker / label / set changed,
      and which speakers changed set (the CSVs are read; the pose files are not)

Usage:
    python compare_splits.py OLD_DIR NEW_DIR [--check-sizes] [--max-show N]
                             [--csv-relpath csv/metadata_detailed.csv] [--skip-csv]

Exit code is 0 if everything matches, 1 otherwise.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def index_tree(root: Path):
    """Return {rel_dir: {"dirs": set, "files": {name: size}}} for every folder under root."""
    index = {}
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        rel = folder.relative_to(root).as_posix()
        rel = "." if rel == "" else rel
        dirs, files = set(), {}
        for child in folder.iterdir():
            if child.is_dir():
                dirs.add(child.name)
            elif child.is_file():
                files[child.name] = child.stat().st_size
        index[rel] = {"dirs": dirs, "files": files}
    return index


def join(rel_dir: str, name: str) -> str:
    return name if rel_dir == "." else f"{rel_dir}/{name}"


def show(items, max_show: int, indent: str = "      "):
    items = sorted(items)
    for item in items[:max_show]:
        print(f"{indent}{item}")
    if len(items) > max_show:
        print(f"{indent}... and {len(items) - max_show} more")


def find_moves(old_index, new_index):
    """Files missing at their old location but present elsewhere in the new tree."""
    new_locations = defaultdict(list)
    for rel_dir, info in new_index.items():
        for name in info["files"]:
            new_locations[name].append(rel_dir)

    moves = {}  # (old_rel_dir, name) -> [new_rel_dirs]
    for rel_dir, info in old_index.items():
        new_files = new_index.get(rel_dir, {}).get("files", {})
        for name in info["files"]:
            if name not in new_files and name in new_locations:
                moves[(rel_dir, name)] = new_locations[name]
    return moves


def compare_level(rel_dir, old_info, new_info, moves, moved_targets, args, counts):
    """Compare one folder that exists in both trees. Returns True if it matched."""
    problems = []

    # 1. subfolder names
    dirs_old_only = old_info["dirs"] - new_info["dirs"]
    dirs_new_only = new_info["dirs"] - old_info["dirs"]
    if dirs_old_only or dirs_new_only:
        counts["subfolder names"] += 1
        problems.append(("Subfolders only in OLD", dirs_old_only))
        problems.append(("Subfolders only in NEW", dirs_new_only))

    # 2. file count
    n_old, n_new = len(old_info["files"]), len(new_info["files"])
    count_line = None
    if n_old != n_new:
        counts["file count"] += 1
        count_line = f"    File count differs: old={n_old}, new={n_new} (diff {n_new - n_old:+d})"

    # 3. file names (+ 4. extension changes, + moved annotation)
    files_old_only = set(old_info["files"]) - set(new_info["files"])
    files_new_only = set(new_info["files"]) - set(old_info["files"])

    stems_old = defaultdict(list)
    for name in files_old_only:
        stems_old[Path(name).stem].append(name)
    ext_changes = []
    for name in sorted(files_new_only):
        stem = Path(name).stem
        if stems_old.get(stem):
            old_name = stems_old[stem].pop()
            ext_changes.append(f"{old_name} -> {name}")
            files_old_only.discard(old_name)
            files_new_only.discard(name)
    if ext_changes:
        counts["extension changes"] += len(ext_changes)
        problems.append(("Extension changed", ext_changes))

    missing = []
    for name in files_old_only:
        targets = moves.get((rel_dir, name))
        missing.append(f"{name}  (moved to {', '.join(targets)})" if targets else name)
    added = []
    for name in files_new_only:
        tag = "  (moved here)" if (rel_dir, name) in moved_targets else ""
        added.append(f"{name}{tag}")
    if missing or added:
        counts["file names"] += len(missing) + len(added)
        problems.append(("Files only in OLD", missing))
        problems.append(("Files only in NEW", added))

    # 5. sizes
    if args.check_sizes:
        size_diffs = [
            f"{name}: old={old_info['files'][name]} B, new={new_info['files'][name]} B"
            for name in set(old_info["files"]) & set(new_info["files"])
            if old_info["files"][name] != new_info["files"][name]
        ]
        if size_diffs:
            counts["file sizes"] += len(size_diffs)
            problems.append(("Size differs", size_diffs))

    problems = [(title, items) for title, items in problems if items]
    if not problems and count_line is None:
        return True

    print(f"\n[{rel_dir}]")
    if count_line:
        print(count_line)
    for title, items in problems:
        print(f"    {title} ({len(items)}):")
        show(items, args.max_show)
    return False


def print_count_table(old_index, new_index):
    """Side-by-side file counts for every folder that holds files (or is a leaf)."""
    rows = []
    for rel_dir in sorted(set(old_index) | set(new_index)):
        old_info = old_index.get(rel_dir)
        new_info = new_index.get(rel_dir)
        is_relevant = any(
            info and (info["files"] or not info["dirs"]) for info in (old_info, new_info)
        )
        if not is_relevant:
            continue
        n_old = len(old_info["files"]) if old_info else 0
        n_new = len(new_info["files"]) if new_info else 0
        rows.append((rel_dir, n_old, n_new))

    if not rows:
        return
    width = max(len("folder"), *(len(r[0]) for r in rows))
    print("\n=== File counts per folder ===")
    print(f"{'folder':<{width}}  {'old':>8}  {'new':>8}  {'diff':>8}")
    print("-" * (width + 30))
    for rel_dir, n_old, n_new in rows:
        diff = n_new - n_old
        flag = "" if diff == 0 else "  <--"
        print(f"{rel_dir:<{width}}  {n_old:>8}  {n_new:>8}  {diff:>+8d}{flag}")
    total_old = sum(r[1] for r in rows)
    total_new = sum(r[2] for r in rows)
    print("-" * (width + 30))
    print(f"{'TOTAL':<{width}}  {total_old:>8}  {total_new:>8}  {total_new - total_old:>+8d}")


CSV_FIELDS = ("corpus", "speaker", "label", "set")


def load_metadata_csv(csv_path: Path):
    """Return {file_stem: {corpus, speaker, label, set}} from a metadata_detailed.csv.

    Rows are keyed by file stem (not the full file_path) because the absolute paths
    differ between dataset versions, and the extension may differ too.
    """
    rows, duplicates = {}, set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing_cols = [c for c in (*CSV_FIELDS, "file_path") if c not in (reader.fieldnames or [])]
        if missing_cols:
            raise ValueError(f"{csv_path} is missing columns: {missing_cols}")
        for row in reader:
            stem = Path(row["file_path"].replace("\\", "/")).stem
            if stem in rows:
                duplicates.add(stem)
            rows[stem] = {field: row[field] for field in CSV_FIELDS}
    return rows, duplicates


def compare_metadata_csv(old_csv: Path, new_csv: Path, args, counts):
    """Compare the per-file split assignment recorded in metadata_detailed.csv."""
    print("\n=== metadata_detailed.csv comparison ===")
    missing = [p for p in (old_csv, new_csv) if not p.is_file()]
    if missing:
        for p in missing:
            print(f"  Not found, skipping CSV comparison: {p}")
        return

    old_rows, old_dups = load_metadata_csv(old_csv)
    new_rows, new_dups = load_metadata_csv(new_csv)
    print(f"  rows: old={len(old_rows)}, new={len(new_rows)}")
    for label, dups in (("OLD", old_dups), ("NEW", new_dups)):
        if dups:
            print(f"  WARNING: duplicate file names in {label} CSV ({len(dups)}), last row kept:")
            show(dups, args.max_show)

    only_old = set(old_rows) - set(new_rows)
    only_new = set(new_rows) - set(old_rows)
    if only_old:
        counts["csv: files only in OLD"] = len(only_old)
        print(f"  Files only in OLD CSV ({len(only_old)}):")
        show(only_old, args.max_show)
    if only_new:
        counts["csv: files only in NEW"] = len(only_new)
        print(f"  Files only in NEW CSV ({len(only_new)}):")
        show(only_new, args.max_show)

    # Per-file field changes (set / label / speaker / corpus)
    common = set(old_rows) & set(new_rows)
    for field in CSV_FIELDS:
        changes = [
            f"{stem}: {old_rows[stem][field]} -> {new_rows[stem][field]}"
            for stem in common
            if old_rows[stem][field] != new_rows[stem][field]
        ]
        if changes:
            counts[f"csv: '{field}' changed"] = len(changes)
            print(f"  '{field}' changed for {len(changes)} files:")
            show(changes, args.max_show)

    # Speaker-level: which set(s) each speaker is assigned to
    def speaker_sets(rows):
        out = defaultdict(set)
        for r in rows.values():
            out[(r["corpus"], r["speaker"])].add(r["set"])
        return out

    old_spk, new_spk = speaker_sets(old_rows), speaker_sets(new_rows)
    spk_changes = [
        f"{corpus}/{speaker}: {sorted(old_spk.get((corpus, speaker), [])) or '-'}"
        f" -> {sorted(new_spk.get((corpus, speaker), [])) or '-'}"
        for corpus, speaker in sorted(set(old_spk) | set(new_spk))
        if old_spk.get((corpus, speaker)) != new_spk.get((corpus, speaker))
    ]
    if spk_changes:
        counts["csv: speaker set assignment changed"] = len(spk_changes)
        print(f"  Speakers whose set assignment changed ({len(spk_changes)}):")
        show(spk_changes, args.max_show)

    if not (only_old or only_new or spk_changes) and not any(k.startswith("csv: '") for k in counts):
        print("  OK - every file has the same corpus, speaker, label and set.")


def main():
    parser = argparse.ArgumentParser(
        description="Compare old vs new split dataset folders (structure, counts, names only; files are NOT opened)."
    )
    parser.add_argument("old_dir", type=Path, help="Path to the OLD dataset folder")
    parser.add_argument("new_dir", type=Path, help="Path to the NEW dataset folder")
    parser.add_argument("--check-sizes", action="store_true",
                        help="Also flag files whose size on disk differs (uses file metadata, files are not opened)")
    parser.add_argument("--max-show", type=int, default=20,
                        help="Max names to print per mismatch list (default: 20)")
    parser.add_argument("--csv-relpath", default="csv/metadata_detailed.csv",
                        help="Path of the detailed metadata CSV inside each dataset folder "
                             "(default: csv/metadata_detailed.csv)")
    parser.add_argument("--skip-csv", action="store_true",
                        help="Skip the metadata_detailed.csv comparison")
    args = parser.parse_args()

    for p in (args.old_dir, args.new_dir):
        if not p.is_dir():
            parser.error(f"not a directory: {p}")

    print("NOTE: files are NOT opened; only structure, counts and names are compared.")
    print(f"OLD: {args.old_dir.resolve()}")
    print(f"NEW: {args.new_dir.resolve()}")

    old_index = index_tree(args.old_dir)
    new_index = index_tree(args.new_dir)

    moves = find_moves(old_index, new_index)
    moved_targets = {(t, name) for (_, name), targets in moves.items() for t in targets}

    counts = defaultdict(int)
    print("\n=== Per-folder comparison ===")
    all_ok = True
    for rel_dir in sorted(set(old_index) & set(new_index)):
        ok = compare_level(rel_dir, old_index[rel_dir], new_index[rel_dir],
                           moves, moved_targets, args, counts)
        all_ok = all_ok and ok
    if all_ok:
        print("  (no differences in folders present in both trees)")

    # Moved files across the whole tree (including inside folders that exist in only one tree)
    if moves:
        counts["moved files"] = len(moves)
        print(f"\n=== Moved files ({len(moves)}) ===")
        lines = [f"{join(old_dir, name)} -> {', '.join(join(t, name) for t in targets)}"
                 + ("  (name exists in several folders in NEW)" if len(targets) > 1 else "")
                 for (old_dir, name), targets in moves.items()]
        show(lines, args.max_show, indent="  ")

    print_count_table(old_index, new_index)

    if not args.skip_csv:
        compare_metadata_csv(args.old_dir / args.csv_relpath, args.new_dir / args.csv_relpath, args, counts)

    print("\n=== Summary ===")
    if not counts:
        print("OK - splits match.")
        return 0
    for category, n in counts.items():
        print(f"  {category}: {n}")
    print("MISMATCH - splits differ.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
