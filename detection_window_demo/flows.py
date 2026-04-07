from __future__ import annotations

import numpy as np

from retriever.flow import Flow

from detection_window_demo.types import CameraData, DetectionCount, WindowMeanCount


class SyntheticCameraSource(Flow[None, CameraData]):
    """Deterministic camera source that generates simple red/blue blobs.

    Varies the number of blobs over time so the window mean changes.
    """

    def init(self) -> None:
        self._frame_id = 0

    def run(self, _):  # type: ignore[override]
        self._frame_id += 1
        height, width = 240, 320
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        x = int((self._frame_id * 7) % max(1, (width - 60)))
        frame[40:100, x : x + 60, 0] = 255

        if self._frame_id % 2 == 0:
            y = int((self._frame_id * 5) % max(1, (height - 60)))
            frame[y : y + 60, 180:240, 2] = 255

        return CameraData(frame=frame, frame_id=self._frame_id)


class ColorBlobDetector(Flow[CameraData, DetectionCount]):
    """Count the presence of red/blue blobs in the frame."""

    MIN_PIXELS = 50

    def run(self, input: CameraData) -> DetectionCount:
        frame = input.frame

        red_mask = (frame[:, :, 0] > 180) & (frame[:, :, 1] < 120) & (frame[:, :, 2] < 120)
        blue_mask = (frame[:, :, 2] > 180) & (frame[:, :, 0] < 120) & (frame[:, :, 1] < 120)

        count = 0
        if int(red_mask.sum()) >= self.MIN_PIXELS:
            count += 1
        if int(blue_mask.sum()) >= self.MIN_PIXELS:
            count += 1

        return DetectionCount(count=float(count))


class PrintWindowMean(Flow[WindowMeanCount, None]):
    def init(self) -> None:
        self._step = 0

    def run(self, input: WindowMeanCount) -> None:
        self._step += 1
        print(f"[mean] step={self._step} mean_detections={input.mean_count:.2f}")
        return None
