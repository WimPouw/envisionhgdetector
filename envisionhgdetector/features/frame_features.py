"""Feature sets with one row of values per video frame: world, basic and extended.

Each function takes the MediaPipe Holistic results of one frame and the frame size in
pixels. It returns None if the needed landmarks were not found.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .landmarks import POSE_LANDMARKS, UPPER_BODY_INDICES

# Known problem of "basic" and "extended". They cannot be selected until this is fixed
# (see registry.py), and nothing may be trained on them. All three are in _extract_face_and_body:
# 1. Head rotation (rot_x, rot_y, rot_z): solvePnP needs the 3D points of a fixed face model, but
#    receives the image points themselves. The angles are close to zero, depend on the video size,
#    and rot_z does not follow the tilt of the head. The image centre in cam_matrix is also swapped:
#    it should be (w / 2, h / 2).
# 2. Eye-brow distances: landmark 133 belongs to brow 223 and 362 to brow 443, not the other way round.
# 3. Mouth width: the corner opposite to 308 is 78, not 87.
BASIC_EXTENDED_PROBLEM = (
    "the head rotation, eye-brow distance and mouth width features are computed incorrectly. "
    "See the comment at the top of envisionhgdetector/features/frame_features.py."
)

_FACE_AND_BODY_NAMES = [
    "rot_x",
    "rot_y",
    "rot_z",
    "nose_x",
    "nose_y",
    "nose_z",
    "norm_dist",
    "left_brow_left_eye_norm_dist",
    "right_brow_right_eye_norm_dist",
    "mouth_corners_norm_dist",
    "mouth_apperture_norm_dist",
    "left_right_wrist_norm_dist",
    "left_right_elbow_norm_dist",
    "left_elbow_midpoint_shoulder_norm_dist",
    "right_elbow_midpoint_shoulder_norm_dist",
    "left_wrist_midpoint_shoulder_norm_dist",
    "right_wrist_midpoint_shoulder_norm_dist",
    "left_shoulder_left_ear_norm_dist",
    "right_shoulder_right_ear_norm_dist",
    "left_thumb_left_index_norm_dist",
    "right_thumb_right_index_norm_dist",
    "left_thumb_left_pinky_norm_dist",
    "right_thumb_right_pinky_norm_dist",
    "x_left_wrist_x_left_elbow_norm_dist",
    "x_right_wrist_x_right_elbow_norm_dist",
    "y_left_wrist_y_left_elbow_norm_dist",
    "y_right_wrist_y_right_elbow_norm_dist",
    "left_index_finger_nose_norm_dist",
    "right_index_finger_nose_norm_dist",
]
_HAND_NAMES = [
    "left_wrist_thumb_tip_norm_dist",
    "left_wrist_index_tip_norm_dist",
    "left_wrist_middle_tip_norm_dist",
    "left_wrist_ring_tip_norm_dist",
    "left_wrist_pinky_tip_norm_dist",
    "left_thumb_index_angle",
    "left_index_middle_angle",
    "left_middle_ring_angle",
    "left_ring_pinky_angle",
    "left_hand_openness",
    "right_wrist_thumb_tip_norm_dist",
    "right_wrist_index_tip_norm_dist",
    "right_wrist_middle_tip_norm_dist",
    "right_wrist_ring_tip_norm_dist",
    "right_wrist_pinky_tip_norm_dist",
    "right_thumb_index_angle",
    "right_index_middle_angle",
    "right_middle_ring_angle",
    "right_ring_pinky_angle",
    "right_hand_openness",
]
_VISIBILITY_AND_POSITION_NAMES = [
    "left_wrist_visibility",
    "right_wrist_visibility",
    "left_elbow_visibility",
    "right_elbow_visibility",
    "left_hand_detected",
    "right_hand_detected",
    "min_hand_face_dist",
    "hand_face_contact",
    "min_hand_shoulder_y_diff",
    "left_wrist_above_shoulder",
    "right_wrist_above_shoulder",
    "hand_position_symmetry",
]

BASIC_FEATURE_NAMES = _FACE_AND_BODY_NAMES + _VISIBILITY_AND_POSITION_NAMES
EXTENDED_FEATURE_NAMES = _FACE_AND_BODY_NAMES + _HAND_NAMES + _VISIBILITY_AND_POSITION_NAMES


def extract_world(results, width: int, height: int) -> Optional[List[float]]:
    """Return 92 values: x, y, z (metres, relative to the hips) and visibility of 23 landmarks.

    The frame size is not used.
    """
    if not results.pose_world_landmarks:
        return None

    features = []
    for idx in UPPER_BODY_INDICES:
        if idx < len(results.pose_world_landmarks.landmark):
            lm = results.pose_world_landmarks.landmark[idx]
            features.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])

    return features


def extract_basic(results, width: int, height: int) -> Optional[List[float]]:
    """Return 41 values: face and body 29, visibility 6, hand position 6. Has a known problem."""
    return _extract_face_and_body(results, width, height, include_hands=False)


def extract_extended(results, width: int, height: int) -> Optional[List[float]]:
    """Return 61 values: the basic features plus 10 per hand. Has a known problem."""
    return _extract_face_and_body(results, width, height, include_hands=True)


def _extract_face_and_body(results, w: int, h: int, include_hands: bool) -> Optional[List[float]]:
    if not (results.face_landmarks and results.pose_landmarks):
        return None

    # Head rotation calculation
    face_2d, face_3d = [], []
    nose_2d, nose_3d = None, None

    for idx, lm in enumerate(results.face_landmarks.landmark):
        if idx in [33, 263, 1, 61, 291, 199]:
            if idx == 1:
                nose_2d = (lm.x * w, lm.y * h)
                nose_3d = (lm.x * w, lm.y * h, lm.z * 3000)
            x, y = int(lm.x * w), int(lm.y * h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    focal_length = 1 * w
    cam_matrix = np.array([
        [focal_length, 0, h / 2],
        [0, focal_length, w / 2],
        [0, 0, 1]
    ])

    dist_matrix = np.zeros((4, 1), dtype=np.float64)
    success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    xrot = angles[0] * w
    yrot = angles[1] * h
    zrot = angles[2] * 3000

    nose_x, nose_y, nose_z = nose_3d

    # Face landmarks
    chin, top_head = None, None
    left_inner_eye, left_brow = None, None
    right_inner_eye, right_brow = None, None
    left_mouth, right_mouth = None, None
    upper_lip, lower_lip = None, None

    for idx, lm in enumerate(results.face_landmarks.landmark):
        if idx == 152: chin = (lm.x * w, lm.y * h)
        elif idx == 10: top_head = (lm.x * w, lm.y * h)
        elif idx == 133: left_inner_eye = (lm.x * w, lm.y * h)
        elif idx == 443: left_brow = (lm.x * w, lm.y * h)
        elif idx == 223: right_brow = (lm.x * w, lm.y * h)
        elif idx == 362: right_inner_eye = (lm.x * w, lm.y * h)
        elif idx == 87: left_mouth = (lm.x * w, lm.y * h)
        elif idx == 308: right_mouth = (lm.x * w, lm.y * h)
        elif idx == 13: upper_lip = (lm.x * w, lm.y * h)
        elif idx == 14: lower_lip = (lm.x * w, lm.y * h)

    norm_dist = np.linalg.norm(np.array(chin) - np.array(top_head)) if chin and top_head else 1.0

    left_brow_left_eye_norm_dist = np.linalg.norm(np.array(left_inner_eye) - np.array(left_brow)) / norm_dist if left_inner_eye and left_brow else 0.0
    right_brow_right_eye_norm_dist = np.linalg.norm(np.array(right_inner_eye) - np.array(right_brow)) / norm_dist if right_inner_eye and right_brow else 0.0
    mouth_corners_norm_dist = np.linalg.norm(np.array(left_mouth) - np.array(right_mouth)) / norm_dist if left_mouth and right_mouth else 0.0
    mouth_apperture_norm_dist = np.linalg.norm(np.array(upper_lip) - np.array(lower_lip)) / norm_dist if upper_lip and lower_lip else 0.0

    # Body landmarks
    body = {}
    for idx, lm in enumerate(results.pose_landmarks.landmark):
        if idx < len(POSE_LANDMARKS):
            name = POSE_LANDMARKS[idx]
            if name in ['LEFT_INDEX', 'RIGHT_INDEX', 'LEFT_THUMB', 'RIGHT_THUMB',
                       'LEFT_PINKY', 'RIGHT_PINKY', 'LEFT_WRIST', 'RIGHT_WRIST',
                       'LEFT_ELBOW', 'RIGHT_ELBOW', 'LEFT_SHOULDER', 'RIGHT_SHOULDER',
                       'LEFT_EAR', 'RIGHT_EAR']:
                body[name] = (lm.x * w, lm.y * h)

    lw = body.get('LEFT_WRIST')
    rw = body.get('RIGHT_WRIST')
    le = body.get('LEFT_ELBOW')
    re = body.get('RIGHT_ELBOW')
    ls = body.get('LEFT_SHOULDER')
    rs = body.get('RIGHT_SHOULDER')
    lear = body.get('LEFT_EAR')
    rear = body.get('RIGHT_EAR')
    lt = body.get('LEFT_THUMB')
    li = body.get('LEFT_INDEX')
    lp = body.get('LEFT_PINKY')
    rt = body.get('RIGHT_THUMB')
    ri = body.get('RIGHT_INDEX')
    rp = body.get('RIGHT_PINKY')

    left_right_wrist_norm_dist = np.linalg.norm(np.array(lw) - np.array(rw)) / norm_dist if lw and rw else 0.0
    left_right_elbow_norm_dist = np.linalg.norm(np.array(le) - np.array(re)) / norm_dist if le and re else 0.0
    left_elbow_midpoint_shoulder_norm_dist = np.linalg.norm(np.array(le) - np.array(ls)) / norm_dist if le and ls else 0.0
    right_elbow_midpoint_shoulder_norm_dist = np.linalg.norm(np.array(re) - np.array(rs)) / norm_dist if re and rs else 0.0
    left_wrist_midpoint_shoulder_norm_dist = np.linalg.norm(np.array(lw) - np.array(ls)) / norm_dist if lw and ls else 0.0
    right_wrist_midpoint_shoulder_norm_dist = np.linalg.norm(np.array(rw) - np.array(rs)) / norm_dist if rw and rs else 0.0
    left_shoulder_left_ear_norm_dist = np.linalg.norm(np.array(ls) - np.array(lear)) / norm_dist if ls and lear else 0.0
    right_shoulder_right_ear_norm_dist = np.linalg.norm(np.array(rs) - np.array(rear)) / norm_dist if rs and rear else 0.0
    left_thumb_left_index_norm_dist = np.linalg.norm(np.array(lt) - np.array(li)) / norm_dist if lt and li else 0.0
    right_thumb_right_index_norm_dist = np.linalg.norm(np.array(rt) - np.array(ri)) / norm_dist if rt and ri else 0.0
    left_thumb_left_pinky_norm_dist = np.linalg.norm(np.array(lt) - np.array(lp)) / norm_dist if lt and lp else 0.0
    right_thumb_right_pinky_norm_dist = np.linalg.norm(np.array(rt) - np.array(rp)) / norm_dist if rt and rp else 0.0
    x_left_wrist_x_left_elbow_norm_dist = (lw[0] - le[0]) / norm_dist if lw and le else 0.0
    x_right_wrist_x_right_elbow_norm_dist = (rw[0] - re[0]) / norm_dist if rw and re else 0.0
    y_left_wrist_y_left_elbow_norm_dist = (lw[1] - le[1]) / norm_dist if lw and le else 0.0
    y_right_wrist_y_right_elbow_norm_dist = (rw[1] - re[1]) / norm_dist if rw and re else 0.0
    left_index_finger_nose_norm_dist = np.linalg.norm(np.array(li) - np.array(nose_2d)) / norm_dist if li and nose_2d else 0.0
    right_index_finger_nose_norm_dist = np.linalg.norm(np.array(ri) - np.array(nose_2d)) / norm_dist if ri and nose_2d else 0.0

    # 29 basic body features
    features = [
        xrot, yrot, zrot,
        nose_x, nose_y, nose_z,
        norm_dist,
        left_brow_left_eye_norm_dist,
        right_brow_right_eye_norm_dist,
        mouth_corners_norm_dist,
        mouth_apperture_norm_dist,
        left_right_wrist_norm_dist,
        left_right_elbow_norm_dist,
        left_elbow_midpoint_shoulder_norm_dist,
        right_elbow_midpoint_shoulder_norm_dist,
        left_wrist_midpoint_shoulder_norm_dist,
        right_wrist_midpoint_shoulder_norm_dist,
        left_shoulder_left_ear_norm_dist,
        right_shoulder_right_ear_norm_dist,
        left_thumb_left_index_norm_dist,
        right_thumb_right_index_norm_dist,
        left_thumb_left_pinky_norm_dist,
        right_thumb_right_pinky_norm_dist,
        x_left_wrist_x_left_elbow_norm_dist,
        x_right_wrist_x_right_elbow_norm_dist,
        y_left_wrist_y_left_elbow_norm_dist,
        y_right_wrist_y_right_elbow_norm_dist,
        left_index_finger_nose_norm_dist,
        right_index_finger_nose_norm_dist
    ]

    # Add hand features for extended mode
    if include_hands:
        left_hand_features = extract_hand_features(
            results.left_hand_landmarks, lw, norm_dist, w, h
        )
        right_hand_features = extract_hand_features(
            results.right_hand_landmarks, rw, norm_dist, w, h
        )
        features.extend(left_hand_features)
        features.extend(right_hand_features)

    # Add visibility features (6)
    visibility = extract_visibility_features(results)
    features.extend(visibility)

    # Add move-distinguishing features (6)
    move_features = extract_move_distinguishing_features(body, nose_2d, norm_dist)
    features.extend(move_features)

    return features


def calculate_angle(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
    """Calculate angle between three points (p1-p2-p3) in degrees."""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def extract_hand_features(hand_landmarks, wrist_pos: Tuple[float, float],
                         norm_dist: float, w: int, h: int) -> List[float]:
    """
    Extract 10 compact hand features from MediaPipe hand landmarks.
    """
    if hand_landmarks is None or norm_dist == 0:
        return [0.0] * 10

    lm = hand_landmarks.landmark

    wrist = (lm[0].x * w, lm[0].y * h)
    thumb_tip = (lm[4].x * w, lm[4].y * h)
    index_tip = (lm[8].x * w, lm[8].y * h)
    middle_tip = (lm[12].x * w, lm[12].y * h)
    ring_tip = (lm[16].x * w, lm[16].y * h)
    pinky_tip = (lm[20].x * w, lm[20].y * h)

    index_mcp = (lm[5].x * w, lm[5].y * h)
    middle_mcp = (lm[9].x * w, lm[9].y * h)
    ring_mcp = (lm[13].x * w, lm[13].y * h)
    pinky_mcp = (lm[17].x * w, lm[17].y * h)

    dists = [
        np.linalg.norm(np.array(wrist) - np.array(tip)) / norm_dist
        for tip in [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    ]

    angles = [
        calculate_angle(thumb_tip, wrist, index_tip) / 180.0,
        calculate_angle(index_tip, index_mcp, middle_tip) / 180.0,
        calculate_angle(middle_tip, middle_mcp, ring_tip) / 180.0,
        calculate_angle(ring_tip, ring_mcp, pinky_tip) / 180.0,
    ]

    extensions = []
    for tip, mcp in [(index_tip, index_mcp), (middle_tip, middle_mcp),
                     (ring_tip, ring_mcp), (pinky_tip, pinky_mcp)]:
        tip_dist = np.linalg.norm(np.array(wrist) - np.array(tip))
        mcp_dist = np.linalg.norm(np.array(wrist) - np.array(mcp))
        extensions.append(tip_dist / (mcp_dist + 1e-6))
    openness = np.mean(extensions)

    return dists + angles + [openness]


def extract_visibility_features(results) -> List[float]:
    """Extract 6 visibility/confidence features."""
    visibility = [0.0] * 6

    if results.pose_landmarks:
        pose_lm = results.pose_landmarks.landmark
        visibility[0] = pose_lm[15].visibility if len(pose_lm) > 15 else 0.0
        visibility[1] = pose_lm[16].visibility if len(pose_lm) > 16 else 0.0
        visibility[2] = pose_lm[13].visibility if len(pose_lm) > 13 else 0.0
        visibility[3] = pose_lm[14].visibility if len(pose_lm) > 14 else 0.0

    visibility[4] = 1.0 if results.left_hand_landmarks else 0.0
    visibility[5] = 1.0 if results.right_hand_landmarks else 0.0

    return visibility


def extract_move_distinguishing_features(body: dict, nose_2d: Tuple[float, float],
                                         norm_dist: float) -> List[float]:
    """Extract 6 move-distinguishing features."""
    features = [0.0] * 6

    lw = body.get('LEFT_WRIST')
    rw = body.get('RIGHT_WRIST')
    ls = body.get('LEFT_SHOULDER')
    rs = body.get('RIGHT_SHOULDER')
    li = body.get('LEFT_INDEX')
    ri = body.get('RIGHT_INDEX')

    l_dist = np.linalg.norm(np.array(li) - np.array(nose_2d)) / norm_dist if li else 99
    r_dist = np.linalg.norm(np.array(ri) - np.array(nose_2d)) / norm_dist if ri else 99
    min_dist = min(l_dist, r_dist)
    features[0] = min_dist if min_dist < 99 else 0.0
    features[1] = 1.0 if min_dist < 0.35 else 0.0

    if lw and ls and rw and rs:
        features[2] = min((lw[1]-ls[1])/norm_dist, (rw[1]-rs[1])/norm_dist)

    features[3] = 1.0 if (lw and ls and lw[1] < ls[1]) else 0.0
    features[4] = 1.0 if (rw and rs and rw[1] < rs[1]) else 0.0

    if lw and rw and ls and rs:
        center_x = (ls[0] + rs[0]) / 2
        symm = abs(abs(lw[0]-center_x) - abs(rw[0]-center_x)) / norm_dist
        features[5] = max(0, 1.0 - symm)

    return features
