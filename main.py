import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

from datetime import datetime

from renderer_3d import PointCloudVisualizer
from camera_stream import WebcamStream
from depth_engine import predict_depth
from point_cloud import PointCloudAccumulator, project_to_3d


def _save_filename() -> str:
    return datetime.now().strftime("scan_%Y%m%d_%H%M%S.ply")


def main() -> None:
    stream = WebcamStream(index=0)
    visualizer = PointCloudVisualizer()
    accumulator = PointCloudAccumulator()

    print("Press 's' to save point cloud, 'r' to reset, 'q' to quit")

    status = ""
    status_until = 0.0
    frame_idx = 0

    try:
        while True:
            rgb_frame = stream.read()
            depth_map = predict_depth(rgb_frame)

            # Add every 3rd frame to the cloud — keeps inference responsive
            # and avoids piling up redundant points from a static scene.
            frame_idx += 1
            if frame_idx % 3 == 0:
                points, colors = project_to_3d(rgb_frame, depth_map)
                accumulator.add(points, colors)

            now = datetime.now().timestamp()
            visible_status = status if now < status_until else ""

            alive, key = visualizer.update(
                rgb_frame, depth_map,
                point_count=accumulator.count(),
                status=visible_status,
            )
            if not alive:
                break

            if key == ord("s"):
                filename = _save_filename()
                n = accumulator.save_ply(filename)
                status = f"Saved {n:,} pts -> {filename}"
                status_until = now + 3.0
                print(status)
            elif key == ord("r"):
                accumulator.reset()
                status = "Cleared point cloud"
                status_until = now + 2.0
                print(status)
    except KeyboardInterrupt:
        pass
    finally:
        if accumulator.count() > 0:
            filename = _save_filename()
            n = accumulator.save_ply(filename)
            print(f"Auto-saved {n:,} points to {filename}")
        stream.stop()
        visualizer.close()


if __name__ == "__main__":
    main()
