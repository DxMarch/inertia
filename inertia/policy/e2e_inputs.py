"""Input transforms shared by the imitation trainer and driver."""

import numpy as np

IMAGE_HEIGHT = 120
IMAGE_WIDTH = 160
SKY_ROWS = 40
STATE_SIZE = 3
STEERING_SCALE = 0.4
SPEED_SCALE = 7.0
WEIGHTS_FILE = "e2e-imitation.pt"


def camera_input(frames: np.ndarray) -> np.ndarray:
    """Convert RGB frames (optionally batched) to cropped, channel-first uint8."""
    height, width, channels = frames.shape[-3:]
    if channels != 3:
        raise ValueError("expected RGB frames")
    if (height, width) == (2 * IMAGE_HEIGHT, 2 * IMAGE_WIDTH):
        cropped = frames[..., 2 * SKY_ROWS :, :, :]
        summed = cropped[..., ::2, ::2, :].astype(np.uint16)
        summed += cropped[..., 1::2, ::2, :]
        summed += cropped[..., ::2, 1::2, :]
        summed += cropped[..., 1::2, 1::2, :]
        return np.ascontiguousarray(np.moveaxis(((summed + 2) // 4).astype(np.uint8), -1, -3))
    elif (height, width) != (IMAGE_HEIGHT, IMAGE_WIDTH):
        # The preflight worker can send a different shape.
        rows = np.arange(IMAGE_HEIGHT) * height // IMAGE_HEIGHT
        cols = np.arange(IMAGE_WIDTH) * width // IMAGE_WIDTH
        frames = frames[..., rows[:, None], cols, :]
    return np.ascontiguousarray(np.moveaxis(frames[..., SKY_ROWS:, :, :], -1, -3))


def state_input(speed: np.ndarray, wear: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            np.clip(speed / SPEED_SCALE, 0, 2),
            np.clip(np.nan_to_num(wear, nan=0.0), 0, 1),
            np.clip(ahead / 4.0, 0, 1),
        ),
        axis=-1,
    ).astype(np.float32)
