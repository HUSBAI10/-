"""D405 self-check: RGB, depth map, and clicked 3D camera coordinates."""

import cv2
import numpy as np

from camera.realsense_d405 import CameraFrame, RealSenseD405


latest: CameraFrame | None = None


def on_mouse(event: int, u: int, v: int, _flags: int, _param: object) -> None:
    if event != cv2.EVENT_LBUTTONDOWN or latest is None:
        return
    point = RealSenseD405.deproject_pixel(latest, u, v)
    if point is None:
        print(f"pixel=({u}, {v}): no valid depth")
        return
    x, y, z = point
    print(f"pixel=({u}, {v})  camera_xyz=({x:.4f}, {y:.4f}, {z:.4f}) m")


def main() -> None:
    global latest
    camera = RealSenseD405()
    try:
        camera.start()
    except RuntimeError as exc:
        if "No device connected" in str(exc):
            print(
                "未检测到 RealSense 相机。请连接 D405 到 USB 3.0 数据接口，"
                "确认线缆支持数据传输，然后重新运行程序。"
            )
            return
        raise
    cv2.namedWindow("D405 color")
    cv2.setMouseCallback("D405 color", on_mouse)
    print("D405 started. Click an object to print its camera-frame XYZ; press q to quit.")
    try:
        while True:
            latest = camera.get_frame()
            if latest is None:
                continue
            depth_colored = cv2.applyColorMap(
                cv2.convertScaleAbs(latest.depth, alpha=0.03), cv2.COLORMAP_JET
            )
            cv2.imshow("D405 color", latest.color)
            cv2.imshow("D405 depth", depth_colored)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
