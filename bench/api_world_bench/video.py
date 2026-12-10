from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import av
import cv2
import numpy as np

from .specs import SETTINGS


class InvalidVideo(ValueError):
    pass


@dataclass
class Video:
    path: Path
    frames: list[np.ndarray]
    times: np.ndarray
    pts: list[int]
    time_bases: list[str]
    duration_s: float
    original_size: tuple[int, int]


def decode(path: Path) -> Video:
    if not path.is_file():
        raise InvalidVideo("Video missing")
    frames = []; pts = []; times = []; bases = []; durations = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise InvalidVideo("No video stream")
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise InvalidVideo("Frame has no PTS")
                frames.append(frame.to_ndarray(format="rgb24"))
                pts.append(int(frame.pts)); bases.append(str(frame.time_base))
                times.append(float(frame.pts*frame.time_base))
                durations.append(float(frame.duration*frame.time_base) if frame.duration else 0)
            nominal = float(1/stream.average_rate) if stream.average_rate else 0
    except (av.FFmpegError, OSError) as e:
        raise InvalidVideo(f"Cannot decode video: {type(e).__name__}") from e
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise InvalidVideo("Insufficient frames or nonmonotonic PTS")
    if len({x.shape for x in frames}) != 1:
        raise InvalidVideo("Frame dimensions change inside video")
    times = np.asarray(times); times -= times[0]
    duration = float(times[-1]+(durations[-1] or nominal or np.median(np.diff(times))))
    return Video(path, frames, times, pts, bases, duration, (frames[0].shape[1], frames[0].shape[0]))


def normalize(frame: np.ndarray) -> np.ndarray:
    # Canonical coordinates simplify detector tolerances; x and y scale explicitly.
    if frame.shape[:2] == (480,832):
        return frame
    return cv2.resize(frame, (832, 480), interpolation=cv2.INTER_AREA)


def frame_record(video: Video):
    return [{"frame_id": i, "pts": pts, "time_base": base, "time_s": float(t)}
            for i, (pts, base, t) in enumerate(zip(video.pts, video.time_bases, video.times))]
