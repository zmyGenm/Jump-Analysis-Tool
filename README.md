# Jump-Analysis-Tool
基于OpenCV及Mediapipe的垂直弹跳高度分析工具，支持CMJ摆臂增益、EUR、RSI的计算。
A vertical jump height analysis tool based on OpenCV and Mediapipe, supporting calculations of CMJ arm swing gain, EUR, and RSI.

## ✨ 功能特点
- **自动识别**：无需人工打点，自动识别髋部与踝关节轨迹。
- **核心指标计算**：
  - 🚀 腾空高度 (Jump Height)
  - ⏱️ 腾空时间 (Flight Time)
  - ⚡ RSI (反应力量指数)
  - 📊 EUR (离心利用率)
  - 💪 摆臂增益 (Arm Swing Gain)
- **可视化输出**：自动生成带有辅助线和数据标注的分析视频。

## 🛠️ 安装使用
1. 克隆仓库
   ```bash
   git clone [https://github.com/你的用户名/Jump-Analysis-Tool.git](https://github.com/你的用户名/Jump-Analysis-Tool.git)
2. 安装依赖
   ```bash
   pip install -r requirements.txt
3. 运行代码 修改 Jumping_AS_EUR_RSI.py 中的视频路径，然后运行：
   ```bash
   python Jumping_AS_EUR_RSI.py

## 🔍 使用方法
- 1.拍摄视频：在**固定机位**下拍摄视频，测试者从**站立**姿势开始，原地进行若干次**半蹲静止跳SJ**、**背手反向跳CMJ**或**摆臂反向跳CMJ-AS**
- 2.运行代码：将拍摄好的视频存放至某个文件夹下，修改Jumping_AS_EUR_RSI.py 中的视频路径，然后运行：
   ```bash
   python Jumping_AS_EUR_RSI.py
- 3.输入类型：运行代码后，根据**命令行提示**输入每次跳跃所属类型
- 4.查看结果：程序自动根据各次跳跃类型分析核心运动指标，并输出分析视频

## 依赖库
- opencv-python
- mediapipe
- numpy
