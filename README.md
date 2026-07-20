# D405 本地 Python 视觉与机械臂控制

本项目不使用 ROS：Windows 本机的 VS Code 运行 Python，D405 提供 RGB-D 图像与相机坐标；机械臂则通过其厂家 SDK 或 TCP/IP 指令控制。

## 已配置的环境

- Python 3.10 虚拟环境：`.venv`
- VS Code 已固定使用该解释器
- `main.py`：显示彩色图与深度伪彩图；点击彩色图上的像素会输出相机坐标系下的 `(X, Y, Z)`（米）

## 下一次操作

1. 用 USB 3.0 数据线连接 D405，并在 Intel RealSense Viewer 中确认彩色与深度流正常。
2. 在 VS Code 的终端中执行：

   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python main.py
   ```

3. 点击目标物体中央，终端会显示其坐标。该坐标是**相机坐标系**，不能直接拿来驱动机械臂；接入机械臂前必须做“相机坐标系 → 机器人基座坐标系”的手眼标定。

## 后续模块

- `vision/`：颜色/轮廓检测，输出积木中心、角度与尺寸。
- `robot/`：按大然机械臂的实际型号、SDK 或通信协议实现安全的连接、回零、夹爪和运动控制。

请勿在未设置急停、限速、工作空间和碰撞检查前发送真实机械臂运动指令。
