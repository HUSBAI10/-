"""
detect_tetris_v3.py
第三代俄罗斯方块识别 - HSV 颜色键控 + 轮廓模板匹配。

启动时从 templates/ 目录加载 6 类积木的参考轮廓，
然后进入实时检测循环。按 Q 退出，按 T 开关 HSV 调参窗口。
"""

import argparse
import cv2

from camera.realsense_d405 import RealSenseD405
from vision.hsv_detector import HsvDetector
from vision.block_pose import BlockPose

COLOURS = {
    "BI": (0, 140, 255),   # orange
    "J":  (0, 255, 255),   # yellow
    "M":  (255, 0, 0),     # blue
    "O":  (255, 0, 255),   # purple
    "T":  (180, 105, 255), # pink
    "Z":  (0, 255, 0),     # green
}


def main() -> None:
    parser = argparse.ArgumentParser(description="HSV Template Tetris Detector V3")
    parser.add_argument("--tune", action="store_true", help="Show HSV tuning trackbars")
    parser.add_argument("--min-area", type=int, default=800, help="Min contour area")
    parser.add_argument("--match-thresh", type=float, default=0.25,
                        help="Max matchShapes score")
    args = parser.parse_args()

    camera = RealSenseD405()
    try:
        camera.start()
    except RuntimeError as exc:
        if "No device connected" in str(exc):
            print("未检测到 RealSense 相机。请连接 D405 后重试。")
            return
        raise

    print("=" * 50)
    print("俄罗斯方块识别系统 V3")
    print("HSV 颜色键控 + 轮廓模板匹配")
    print("=" * 50)

    detector = HsvDetector(
        template_dir="templates",
        min_area=args.min_area,
        match_threshold=args.match_thresh,
        tuning=args.tune,
    )
    print(f"已加载 {len(detector.templates)} 个模板: {list(detector.templates.keys())}")
    print("\n按 Q 退出 | 按 T 切换调参窗口")
    if args.tune:
        print("调参窗口已打开，调节 trackbar 后结果实时生效")

    cv2.namedWindow("Tetris Detection V3")
    tuning_on = args.tune

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            bgr = frame.color
            results = detector.detect(
                bgr,
                depth_frame=frame.depth_frame,
                intrinsics=frame.intrinsics,
            )

            # Draw results
            display = bgr.copy()
            for r in results:
                shape = r["shape"]
                color = COLOURS.get(shape, (255, 255, 255))
                cx, cy = r["center_xy"]

                # Bounding box
                rect = cv2.minAreaRect(r["contour"])
                box = cv2.boxPoints(rect).astype(int)
                cv2.drawContours(display, [box], 0, color, 2)

                # Center dot
                cv2.circle(display, (cx, cy), 4, color, -1)

                # Label
                label = f"{shape} {r['match_score']:.3f}"
                cv2.putText(display, label, (cx - 35, cy - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                # Print to console
                xyz = r["center_xyz"]
                xyz_str = f"({xyz[0]:.4f},{xyz[1]:.4f},{xyz[2]:.4f})" if xyz else "N/A"
                print(
                    f"[{shape}] pixel=({cx},{cy}) xyz={xyz_str}m "
                    f"angle={r['angle']:.1f}° score={r['match_score']:.4f}"
                )

            cv2.imshow("Tetris Detection V3", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                tuning_on = not tuning_on
                if tuning_on:
                    detector._setup_trackbars()
                    print("调参窗口已打开")
                else:
                    for win in list(getattr(detector, "_trackbar_windows", {}).values()):
                        cv2.destroyWindow(win)
                    detector._trackbar_windows = {}
                    print("调参窗口已关闭")

    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
