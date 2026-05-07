import threading
import cv2


class WebcamStream:
    def __init__(self, index: int = 0):
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {index}")

        grabbed, frame = self._cap.read()
        if not grabbed:
            raise RuntimeError("Failed to read initial frame from camera")

        self._frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._lock = threading.Lock()
        self._stopped = False

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while True:
            with self._lock:
                if self._stopped:
                    break

            grabbed, frame = self._cap.read()
            if not grabbed:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            with self._lock:
                self._frame = rgb_frame

    def read(self):
        with self._lock:
            return self._frame.copy()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True

        self._thread.join()
        self._cap.release()
