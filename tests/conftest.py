import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SPROUTREEL_CACHE", str(tmp_path / "cache"))


def decode(path):
    """Every frame of a video as BGR, decoded by ffmpeg without adding or dropping any."""
    size = cv2.VideoCapture(str(path))
    w, h = int(size.get(cv2.CAP_PROP_FRAME_WIDTH)), int(size.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size.release()
    raw = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(path)]
        + ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def numbered_photo(path, number, size=(320, 240), mtime=None):
    """A photo that carries its number as eight black or white blocks."""
    w, h = size
    image = np.full((h, w, 3), 90, np.uint8)
    for bit in range(8):
        x = bit * w // 8
        image[h // 4 : h // 2, x : x + w // 8] = 255 if number >> bit & 1 else 0
    assert cv2.imwrite(str(path), image)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def read_number(frame):
    h, w = frame.shape[:2]
    return sum(
        int(frame[h * 3 // 8, bit * w // 8 + w // 16].mean() > 128) << bit for bit in range(8)
    )


class Plant:
    """Draws a growing plant in a pot in front of black cloth, 1200 x 800."""

    size = (1200, 800)

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        w, h = self.size

        def noise(sigma):
            field = cv2.GaussianBlur(
                self.rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma
            )
            return field / field.std()

        self.cloth = np.clip(18 + 5 * noise(30) + 1.5 * noise(2), 0, 255).astype(np.uint8)
        self.soil = self.rng.random((250, 3))

    def draw(self, growth):
        image = cv2.merge([self.cloth] * 3)
        cv2.rectangle(image, (500, 620), (700, 780), (50, 80, 150), -1)
        cv2.line(image, (500, 650), (700, 650), (90, 120, 190), 4)
        for a, b, c in self.soil:
            spot = (int(506 + a * 188), int(623 + b * 22))
            cv2.circle(image, spot, 2, (30, 40, int(50 + 80 * c)), -1)
        height = 25 + 450 * growth
        sway = 35 * np.sin(growth * 25) * growth
        for i in range(1 + int(14 * growth)):
            part = (i + 1) / 15
            x, y = int(600 + sway * part), int(620 - height * part)
            leaf = 12 + 80 * growth
            side = 1 if i % 2 else -1
            cv2.line(image, (600, 620), (x, y), (40, 120, 60), 5, cv2.LINE_AA)
            cv2.ellipse(
                image,
                (int(x + side * leaf * 0.6), y),
                (int(leaf * 0.6), int(leaf * 0.25)),
                side * 20 * np.sin(growth * 40 + i),
                0,
                360,
                (40, 150 + 5 * i, 70),
                -1,
                cv2.LINE_AA,
            )
        return image

    def shake(self, image, dx, dy, degrees, gain=1.0):
        """The photo a camera would take after moving. Returns it with the true transform."""
        w, h = self.size
        true = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1), [0, 0, 1]])
        true[0, 2] += dx
        true[1, 2] += dy
        moved = cv2.warpAffine(
            image, true[:2], (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
        )
        noisy = moved * gain ** (1 / 2.2) + self.rng.normal(0, 2, moved.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), true

    def shoot(self, folder, count, gain=lambda i: 1.0, shake=3.0):
        """Save a shaky timelapse. Returns the true transforms."""
        folder.mkdir(parents=True, exist_ok=True)
        truths = []
        for i in range(count):
            move = (
                (0, 0, 0) if i == 0 else (*self.rng.normal(0, shake, 2), self.rng.normal(0, 0.15))
            )
            photo, true = self.shake(self.draw(i / count), *move, gain(i))
            cv2.imwrite(str(folder / f"p{i:03d}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            os.utime(folder / f"p{i:03d}.jpg", (1000 + i, 1000 + i))
            truths.append(true)
        return truths
