"""Live images from a camera. SLAM is slower than the camera, so it always gets the newest image."""

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import cv2
import numpy as np

from monocarta.sources import Frame, shrink

MAX_FAILED_READS = 30  # in a row; a camera may skip an image, but not this many


class WebcamSource:
    """Reads a camera in a second thread and keeps only the newest image.

    Images that arrive while the previous one is being processed are dropped and counted.
    Frame.index counts the processed images, because the motion model expects it to go up by
    one. Timestamps are the seconds since the first image, taken when an image arrives.
    A live camera cannot start again, so it can be iterated only once.
    """

    def __init__(
        self,
        device: int | str = 0,
        width: int | None = None,
        capture_size: tuple[int, int] | None = None,
        open_capture: Callable[[int | str], Any] = cv2.VideoCapture,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Open the camera. `width` shrinks the images; `capture_size` asks the camera for a size,
        which it may ignore."""
        self.device = device
        self.width = width
        self.dropped = 0
        self.failure: str | None = None  # why the images ended, if nobody asked for it
        self._clock = clock
        self._ready = threading.Condition()
        self._newest: tuple[np.ndarray, float] | None = None
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture = open_capture(device)
        try:
            if not self._capture.isOpened():
                raise ValueError(f"cannot open camera {device!r}: is it connected, and not in use?")
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # not all drivers support this
            if capture_size is not None:
                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
            image = self._read_first()
        except BaseException:
            self._capture.release()
            raise
        self.capture_size = image.shape[1], image.shape[0]  # what the camera really delivers

    def __iter__(self) -> Iterator[Frame]:
        if self._thread is not None or self._stopped.is_set():
            raise RuntimeError("a live camera can be read only once")
        self._thread = threading.Thread(target=self._read_all, name="webcam", daemon=True)
        self._thread.start()
        start = None
        previous = -1.0
        index = 0
        try:
            while True:
                item = self._take_newest()
                if item is None:
                    return
                image, arrived = item
                start = arrived if start is None else start
                timestamp = max(arrived - start, previous + 1e-6)  # must increase
                yield Frame(index, timestamp, shrink(image, self.width))
                previous = timestamp
                index += 1
        finally:
            self.stop()
            self._thread.join(timeout=5)

    def stop(self) -> None:
        """End the iteration after the current frame. May be called from anywhere, repeatedly."""
        self._stopped.set()
        if self._thread is None:
            self._capture.release()  # otherwise the reading thread does this when it ends
        # No lock here: this may run in a signal handler that has interrupted the owner of it.

    def _take_newest(self) -> tuple[np.ndarray, float] | None:
        """Wait for an image that was not used yet. None when the camera has ended."""
        with self._ready:
            while self._newest is None and not self._stopped.is_set():
                self._ready.wait(timeout=0.1)
            if self._stopped.is_set() and (self._newest is None or self.failure is None):
                return None
            item, self._newest = self._newest, None
            return item

    def _read_first(self) -> np.ndarray:
        for _ in range(MAX_FAILED_READS):
            ok, image = self._capture.read()
            if ok and image is not None:
                return image
            time.sleep(0.03)
        raise ValueError(f"camera {self.device!r} is open but delivers no images")

    def _read_all(self) -> None:
        """The second thread: only this one touches the capture while it runs."""
        failed = 0
        try:
            while not self._stopped.is_set():
                ok, image = self._capture.read()
                if not ok or image is None:
                    failed += 1
                    if failed >= MAX_FAILED_READS:
                        self.failure = "the camera stopped delivering images"
                        break
                    time.sleep(0.01)
                    continue
                failed = 0
                with self._ready:
                    self.dropped += self._newest is not None
                    self._newest = image, self._clock()
                    self._ready.notify()
        except cv2.error as error:
            self.failure = f"the camera failed: {error}"
        finally:
            self._capture.release()
            self._stopped.set()
