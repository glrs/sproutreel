"""Finds how the camera moved between a reference photo and another photo.

Works on small grayscale copies. A transform is a 3x3 matrix that maps a pixel position in the
reference copy to the position of the same spot in the other copy. That is the direction
cv2.warpAffine expects together with WARP_INVERSE_MAP.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_MATCHES = 12
MAX_ROTATION = np.radians(10)
MAX_SHIFT = 0.15  # of the long side; more than this is a moved camera, not shake
MAX_REFINEMENT = 5.0  # pixels the fine step may move away from the rough result


@dataclass
class Features:
    points: np.ndarray
    descriptors: np.ndarray | None
    shape: tuple[int, int]


def find_features(gray: np.ndarray) -> Features:
    sift = cv2.SIFT_create(1500, contrastThreshold=0.01)
    stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    keypoints, descriptors = sift.detectAndCompute(stretched, None)
    return Features(np.float32([k.pt for k in keypoints]), descriptors, gray.shape[:2])


def corner_shift(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> float:
    """Largest distance between where two transforms put the corners of a photo."""
    h, w = shape
    corners = np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], float)
    d = ((a - b) @ corners)[:2]
    return float(np.hypot(*d).max())


def rough_align(reference: Features, other: Features) -> np.ndarray | None:
    """Shift and rotation from matching small details, or None if they do not agree."""
    if reference.descriptors is None or other.descriptors is None or len(other.points) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(reference.descriptors, other.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None
    src = reference.points[[m.queryIdx for m in good]]
    dst = other.points[[m.trainIdx for m in good]]
    similarity, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.5)
    if similarity is None or inliers.sum() < MIN_MATCHES:
        return None
    scale = np.hypot(similarity[0, 0], similarity[1, 0])
    angle = np.arctan2(similarity[1, 0], similarity[0, 0])
    if not 0.95 < scale < 1.05 or abs(angle) > MAX_ROTATION:
        return None
    # Drop the scale, keeping the matched area in place.
    keep = inliers.ravel().astype(bool)
    middle_src, middle_dst = src[keep].mean(0), dst[keep].mean(0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    result = np.eye(3)
    result[:2, :2] = rotation
    result[:2, 2] = middle_dst - rotation @ middle_src
    if corner_shift(result, np.eye(3), reference.shape) > MAX_SHIFT * max(reference.shape):
        return None
    return result


def refine(
    reference: np.ndarray, other: np.ndarray, start: np.ndarray, static: np.ndarray
) -> np.ndarray:
    """Improve a rough transform using only the area where nothing grows.

    `static` is a mask on the reference. If the fine step finds nothing better than the rough
    result, the rough result is returned: it is already a real alignment.
    """
    h, w = other.shape
    mask = cv2.warpAffine(static, start[:2], (w, h), flags=cv2.INTER_NEAREST)
    warp = start[:2].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        _, warp = cv2.findTransformECC(
            templateImage=reference,
            inputImage=other,
            warpMatrix=warp,
            motionType=cv2.MOTION_EUCLIDEAN,
            criteria=criteria,
            inputMask=mask,
            gaussFiltSize=5,
        )
    except cv2.error as e:
        if e.code != cv2.Error.StsNoConv:
            raise
        return start
    fine = np.vstack([warp, [0, 0, 1]]).astype(float)
    if not np.isfinite(fine).all() or corner_shift(fine, start, other.shape) > MAX_REFINEMENT:
        return start
    return fine


def warp_to_reference(image: np.ndarray, transform: np.ndarray, shape: tuple) -> np.ndarray:
    return cv2.warpAffine(
        image,
        transform[:2],
        (shape[1], shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def static_area(reference: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    """Mask (255 = still) of what does not change over time in a stack of aligned photos."""
    base = max(float(np.median(reference)), 1)
    stack = np.stack(
        [
            cv2.GaussianBlur(a, (0, 0), 2).astype(np.float32) * (base / max(np.median(a), 1))
            for a in aligned
        ]
    )
    change = stack.std(0) / (stack.mean(0) + 10)
    grow = np.ones((21, 21), np.uint8)
    # Usually 0.12 separates the plant well. If that leaves too little, keep the calmest part.
    for limit in (0.12, float(np.quantile(change, 0.5)), float(np.quantile(change, 0.75))):
        moving = (change > limit).astype(np.uint8)
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        static = (1 - cv2.dilate(moving, grow)) * np.uint8(255)
        if (static > 0).mean() >= 0.2:
            return static
    return np.full(reference.shape, 255, np.uint8)
