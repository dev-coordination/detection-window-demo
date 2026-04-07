from dataclasses import dataclass

import numpy as np

from retriever.flow import io


@io
@dataclass
class CameraData:
    frame: np.ndarray
    frame_id: int


@io
@dataclass
class DetectionCount:
    count: float


@io
@dataclass
class WindowMeanCount:
    mean_count: float
