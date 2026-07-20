"""
detect_tetris.py
第一代俄罗斯方块识别 Demo（带详细注释）
"""

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from camera.realsense_d405 import RealSenseD405, CameraFrame


# ==========================
# 保存单个方块检测结果
# ==========================
@dataclass
class BlockPose:
    type: str                              # 方块类型：I、O、T、L...
    center_pixel: tuple[int, int]          # 图像像素坐标(u,v)
    center_xyz: tuple[float, float, float] # 相机坐标系XYZ(m)
    angle: float                           # 方块朝向角(°)


class BlockDetector:

    def __init__(self, template_dir="templates"):
        """读取templates中的所有模板并提取轮廓"""
        self.templates = {}
        print(Path(template_dir).absolute())
        for f in Path(template_dir).glob("*.*"):

            img = cv2.imread(str(f))
            if img is None:
                continue

            # 2. 转换到HSV颜色空间
            # ============================
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            # ============================
            # 3. 根据颜色进行阈值分割
            # ============================
            # 这里先给一个示例范围，需要根据你的方块颜色调整

            lower = np.array([0, 40, 40])
            upper = np.array([180, 255, 255])

            mask = cv2.inRange(hsv, lower, upper)

            # ============================
            # 4. 形态学去噪
            # ============================
            kernel = np.ones((3, 3), np.uint8)

            # 开运算：去除小噪声
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # 闭运算：填补小孔洞
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cv2.imwrite(f"mask/mask_{f.stem}.png", mask)
            # ============================
            # 5. 提取轮廓
            # ============================
            contours, hierarchy = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                # 保存最大轮廓作为模板
                self.templates[f.stem.upper()] = max(contours, key=cv2.contourArea)

    def classify(self, contour):
        """利用matchShapes寻找最相似模板"""

        best_name = "UNKNOWN"
        best_score = 1e9

        for name, temp in self.templates.items():

            score = cv2.matchShapes(
                contour,
                temp,
                cv2.CONTOURS_MATCH_I1,
                0
            )

            if score < best_score:
                best_score = score
                best_name = name

        return best_name

    def detect(self, frame: CameraFrame):
        """检测当前图像中的所有方块"""

        image = frame.color.copy()

        # 灰度
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 40, 40])
        upper = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        # ============================
        # 4. 形态学去噪
        # ============================
        kernel = np.ones((3, 3), np.uint8)

        # 开运算：去除小噪声
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 闭运算：填补小孔洞
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # ============================
        # 5. 提取轮廓
        # ============================
        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )


        poses = []

        for contour in contours:

            # 去除小噪声区域
            if cv2.contourArea(contour) < 1500:
                continue

            # 图像矩计算中心点
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # 像素坐标→相机坐标
            xyz = RealSenseD405.deproject_pixel(frame, cx, cy)
            if xyz is None:
                continue

            # 最小外接矩形，得到姿态角
            rect = cv2.minAreaRect(contour)

            (w, h) = rect[1]
            angle = rect[2]

            # 统一角度定义
            if w < h:
                angle += 90

            # 模板匹配分类
            block_type = self.classify(contour)

            # 绘制矩形框
            box = cv2.boxPoints(rect).astype(int)
            cv2.drawContours(image, [box], 0, (0, 255, 0), 2)

            # 绘制中心
            cv2.circle(image, (cx, cy), 4, (0, 0, 255), -1)

            # 显示类别和角度
            cv2.putText(
                image,
                f"{block_type} {angle:.1f}",
                (cx - 40, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            x, y, z = xyz

            poses.append(
                BlockPose(
                    block_type,
                    (cx, cy),
                    (x, y, z),
                    angle
                )
            )

        return image, poses


def main():

    detector = BlockDetector("templates")
    #for i in detector.templates:
        #cv2.imshow(i, cv2.drawContours(np.zeros((200, 200), np.uint8), [detector.templates[i]], -1, 255, 2))
        #cv2.waitKey()  
    camera = RealSenseD405()
    camera.start()
    
    try:

        while True:

            frame = camera.get_frame()

            if frame is None:
                continue

            image, poses = detector.detect(frame)

            # 打印所有识别结果
            for pose in poses:
                print(pose)

            cv2.imshow("Tetris Detection", image)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
