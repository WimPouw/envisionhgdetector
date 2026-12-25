"""Command line of the package.

    envisionhgdetector detect my_videos results     # find gestures in videos
    envisionhgdetector webcam                       # find gestures live
    envisionhgdetector postprocessing my_videos results  # cut, retrack and compare the gestures that detect found

Add --help for the options, e.g. envisionhgdetector detect --help. Without the installed command,
use python -m envisionhgdetector.use_cli in place of envisionhgdetector.
"""

import argparse
import math
import sys
from pathlib import Path

from envisionhgdetector import (
    CombinedGestureDetector,
    GestureDetector,
    PostProcessing,
    RealtimeGestureDetector,
    label_video,
    label_video_batch,
)
from envisionhgdetector.config_schema import Thresholds
from envisionhgdetector.state import VALID_MODEL_NAMES, Labels, PredictionColumns

COMBINED = "combined"


# ============================================================================
# ARGUMENTS
# ============================================================================

def _probability(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _seconds(text: str) -> float:
    value = float(text)
    if not (value >= 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {text}")
    return value


def _add_threshold_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("thresholds")
    group.add_argument("--gesture-threshold", type=_probability, default=0.2, metavar="0-1",
                       help="gesture probability from which a frame counts as a gesture (default: %(default)s)")
    group.add_argument("--min-gap", type=_seconds, default=0.2, metavar="SECONDS",
                       help="join gestures with a gap of at most this long (default: %(default)s)")
    group.add_argument("--min-length", type=_seconds, default=0.3, metavar="SECONDS",
                       help="remove gestures shorter than this (default: %(default)s)")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="envisionhgdetector", description="Find hand gestures in videos or live with a webcam.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    detect = commands.add_parser("detect", help="find gestures in one video or in all videos of a folder")
    detect.add_argument("input", type=Path, help="video, or folder with .mp4 videos (also in subfolders)")
    detect.add_argument("output", type=Path, nargs="?", default=Path("output_detection"),
                        help="folder for the results; earlier results in it are overwritten (default: %(default)s)")
    detect.add_argument("--model", choices=(*VALID_MODEL_NAMES, COMBINED), default=VALID_MODEL_NAMES[0],
                        help="combined uses the mean of both models (default: %(default)s)")
    detect.add_argument("--label-video", action="store_true", help="also make videos with the labels on screen")
    detect.add_argument("--elan-only", action="store_true", help="only save the ELAN file")
    detect.add_argument("--config", type=Path, help="your own config file (not for combined)")
    detect.add_argument("--weights", type=Path, help="your own model file (not for combined)")
    _add_threshold_arguments(detect)
    detect.set_defaults(run=run_detect, parser=detect)

    webcam = commands.add_parser("webcam", help="find gestures live with a webcam (LightGBM)")
    webcam.add_argument("--duration", type=float, metavar="SECONDS", help="stop after this time (default: until you press Q)")
    webcam.add_argument("--camera-index", type=int, default=0, help="which camera to use (default: %(default)s)")
    webcam.add_argument("--output-folder", type=Path, default=Path("output_realtime"),
                        help="folder for the sessions (default: %(default)s)")
    webcam.add_argument("--no-display", action="store_true", help="do not show the video on screen")
    webcam.add_argument("--no-save-video", action="store_true", help="do not save the video")
    webcam.add_argument("--no-create-gesture-segments", action="store_true", help="only save the result of every frame")
    webcam.add_argument("--test", action="store_true", help="only check if the detector loads, without a webcam")
    webcam.add_argument("--analyze", nargs="?", const="latest", metavar="SESSION_FOLDER",
                        help="show the results of a saved session (default: the newest one)")
    _add_threshold_arguments(webcam)
    webcam.set_defaults(run=run_webcam, parser=webcam)

    postprocessing = commands.add_parser(
        "postprocessing", help="cut, retrack and compare the gestures that detect found",
        description="Cut every gesture out of the videos, track the body, and calculate kinematics and similarity. Run detect first.",
    )
    postprocessing.add_argument("input", type=Path, help="the same video or folder as for detect")
    postprocessing.add_argument("output", type=Path, nargs="?", default=Path("output_detection"),
                         help="the same results folder as for detect (default: %(default)s)")
    postprocessing.set_defaults(run=run_postprocessing, parser=postprocessing)
    return parser


# ============================================================================
# COMMANDS
# ============================================================================

def run_detect(args: argparse.Namespace) -> int:
    if args.model == COMBINED and (args.config or args.weights):
        args.parser.error("--config and --weights are for one model. For combined, use CombinedGestureDetector in Python.")
    if args.elan_only and args.label_video:
        args.parser.error("--label-video needs the files that --elan-only leaves out.")
    if not args.input.exists():
        args.parser.error(f"{args.input} does not exist.")

    thresholds = Thresholds(gesture_threshold=args.gesture_threshold, min_gap_s=args.min_gap, min_length_s=args.min_length)
    if args.model == COMBINED:
        detector = CombinedGestureDetector(thresholds=thresholds)
    else:
        detector = GestureDetector(args.model, config_path=args.config, weights_path=args.weights, thresholds=thresholds)

    if args.input.is_dir():
        results = list(detector.process_folder(args.input, args.output, elan_only=args.elan_only).values())
        if args.label_video:
            results += label_video_batch(args.input, args.output, gesture_threshold=args.gesture_threshold).values()
        return 1 if not results or any(result["error"] for result in results) else 0

    detector.process_video(args.input, args.output, elan_only=args.elan_only)
    if args.label_video:
        label_video(args.input, args.output, gesture_threshold=args.gesture_threshold)
    return 0


def run_webcam(args: argparse.Namespace) -> int:
    detector = RealtimeGestureDetector(
        confidence_threshold=args.gesture_threshold, min_gap_s=args.min_gap, min_length_s=args.min_length
    )
    if args.test:
        print("The realtime detector works.")
        print(f"Model features: {detector.model.n_features}")
        print(f"Gesture labels: {detector.model.gesture_labels}")
    elif args.analyze is not None:
        analyze_session(detector, args.analyze, args.output_folder)
    else:
        detector.process_webcam(
            duration=args.duration,
            camera_index=args.camera_index,
            show_display=not args.no_display,
            save_video=not args.no_save_video,
            create_gesture_segments=not args.no_create_gesture_segments,
            output_folder=args.output_folder,
        )
    return 0


def analyze_session(detector: RealtimeGestureDetector, session: str, output_folder: Path) -> None:
    """Print a summary of a saved webcam session. session is a folder, or "latest" for the newest one."""
    if session == "latest":
        sessions = sorted(output_folder.glob("session_*"))  # the name is the start time
        if not sessions:
            raise FileNotFoundError(f"No sessions found in {output_folder}.")
        session = sessions[-1]
    if not Path(session).is_dir():
        raise FileNotFoundError(f"Session folder not found: {session}")
    frames, segments = detector.load_and_analyze_session(session)
    print(f"Session: {session}")
    print(f"Frames: {len(frames)}")
    if not frames.empty:
        n_gesture = (frames[PredictionColumns.PREDICTION] == Labels.GESTURE).sum()
        print(f"{Labels.GESTURE} frames: {n_gesture} ({n_gesture / len(frames) * 100:.1f}%)")
    print(f"Segments: {len(segments)}")


def run_postprocessing(args: argparse.Namespace) -> int:
    for path in (args.input, args.output):
        if not path.exists():
            args.parser.error(f"{path} does not exist.")
    post = PostProcessing(args.output)
    if args.input.is_dir():
        post.cut_by_segments_batch(videos_folder=args.input)
    else:
        post.cut_by_segments(args.input)
    post.extract_pose_from_videos_batch()
    _, gesture_names, _ = post.compute_gesture_kinematics_dtw()
    print(f"Compared {len(gesture_names)} gestures. Open {args.output} in the dashboard to explore them.")
    return 0


def main() -> int:
    """Run a command. Returns 1 if a video failed. Other errors are raised."""
    args = build_argument_parser().parse_args()
    try:
        return args.run(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
