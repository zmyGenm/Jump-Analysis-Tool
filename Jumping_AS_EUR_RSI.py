import cv2
import mediapipe as mp
import numpy as np
import os
from collections import deque


class JumpMetrics:
    @staticmethod
    def calculate_arm_swing_gain(cmj_height, cmj_as_height):
        """
        计算摆臂增益 (Arm Swing Gain)
        :param cmj_height: 无摆臂跳高度
        :param cmj_as_height: 摆臂跳高度
        :return: 增益百分比, 绝对差值
        """
        if cmj_height == 0: return 0, 0
        diff = cmj_as_height - cmj_height
        gain_pct = (diff / cmj_height) * 100
        return gain_pct, diff

    @staticmethod
    def calculate_eur(sj_height, cmj_height):
        """
        计算离心利用率 (Eccentric Utilization Ratio - EUR)
        :param sj_height: 半蹲跳(SJ)高度 - 纯向心收缩
        :param cmj_height: 下蹲反向跳(CMJ)高度 - 包含离心收缩
        :return: EUR值 (通常在 1.1 左右)
        """
        if sj_height == 0: return 0
        return cmj_height / sj_height

    @staticmethod
    def calculate_rsi_mod(height_m, time_to_takeoff_s):
        """
        计算修正反应力量指数 (RSImod) - 适用于CMJ
        如果是Drop Jump，分母应为触地时间(GCT)
        :param height_m: 跳跃高度 (米)
        :param time_to_takeoff_s: 推蹬时间/触地时间 (秒)
        :return: RSI值
        """
        if time_to_takeoff_s == 0: return 0
        return height_m / time_to_takeoff_s


def analyze_video_jumps(video_path):
    # --- 1. 初始化 ---
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)
    mp_drawing = mp.solutions.drawing_utils

    if not os.path.exists(video_path):
        print(f"错误：文件不存在 {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 视频输出设置
    output_path = 'jump_analysis_advanced.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"开始分析... FPS: {fps}")

    # --- 2. 状态变量 ---
    is_jumping = False

    # 关键时间点
    start_time_s = 0  # 起跳瞬间 (离地)
    end_time_s = 0  # 落地瞬间

    jumps_data = []

    # 数据缓冲区 (用于回溯寻找下蹲最低点)
    # 存储格式: (frame_idx, hip_y_value)
    hip_y_history = deque(maxlen=int(fps * 2))  # 保存最近2秒的数据

    baseline_ankle_y = 0
    calibration_cnt = 0
    calibration_target = 30

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        display_frame = frame.copy()
        current_time = frame_idx / fps

        # 显示时间码
        cv2.putText(display_frame, f"T: {current_time:.3f}s", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(display_frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark

            # 获取关键点
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

            if left_ankle.visibility > 0.5 and right_ankle.visibility > 0.5:
                # 计算平均Y坐标 (MediaPipe: 0顶, 1底)
                avg_ankle_y = (left_ankle.y + right_ankle.y) / 2
                avg_hip_y = (left_hip.y + right_hip.y) / 2

                # 存入历史记录 (用于计算推蹬时间)
                hip_y_history.append((frame_idx, avg_hip_y))

                # --- 阶段A: 地面校准 ---
                if frame_idx < calibration_target:
                    baseline_ankle_y = (baseline_ankle_y * calibration_cnt + avg_ankle_y) / (calibration_cnt + 1)
                    calibration_cnt += 1
                    cv2.putText(display_frame, "Calibrating...", (30, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # --- 阶段B: 跳跃监测 ---
                else:
                    # 阈值设定
                    # print(baseline_ankle_y)
                    takeoff_threshold = baseline_ankle_y - 0.03

                    # 绘制基准线
                    base_px = int(baseline_ankle_y * height)
                    thresh_px = int(takeoff_threshold * height)
                    cv2.line(display_frame, (0, base_px), (width, base_px), (0, 255, 0), 2)
                    cv2.line(display_frame, (0, thresh_px), (width, thresh_px), (0, 0, 255), 1)

                    # 1. 检测到起跳 (离地)
                    if avg_ankle_y < takeoff_threshold and not is_jumping:
                        is_jumping = True
                        start_time_s = current_time

                        # === 核心算法：回溯寻找推蹬时间 (Concentric Time) ===
                        # 逻辑：起跳前，髋部最低的那个时刻，就是推蹬开始的时刻
                        # 在历史数据中寻找最大Y值 (画面最低点)
                        if len(hip_y_history) > 5:
                            # 寻找当前帧之前 1.5秒内的最低点
                            # history item: (frame_idx, y_val)
                            # 找到 y_val 最大的那个点 (Y向下为正)
                            lowest_point = max(hip_y_history, key=lambda x: x[1])
                            lowest_frame_idx = lowest_point[0]
                            lowest_time_s = lowest_frame_idx / fps

                            # 计算推蹬时间 (最低点 -> 离地)
                            push_time_s = start_time_s - lowest_time_s
                        else:
                            push_time_s = 0.3  # 默认值防止报错

                        # 暂存这个跳跃的推蹬时间
                        current_jump_props = {'push_time': push_time_s}

                        cv2.putText(display_frame, "TAKEOFF!", (width // 2 - 100, height // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                        print(f" >> 起跳监测: {start_time_s:.3f}s | 推蹬时长(GCT proxy): {push_time_s:.3f}s")

                    # 2. 检测到落地
                    elif avg_ankle_y >= takeoff_threshold and is_jumping:
                        is_jumping = False
                        end_time_s = current_time

                        flight_time = end_time_s - start_time_s

                        if flight_time > 0.25:  # 过滤噪点
                            # 计算高度 (H = 1/8 * g * t^2)
                            height_m = 1.226 * (flight_time ** 2)
                            height_cm = height_m * 100

                            # 计算 RSI
                            # 如果是CMJ，这里计算的是 RSImod
                            rsi = JumpMetrics.calculate_rsi_mod(height_m, current_jump_props['push_time'])

                            jumps_data.append({
                                'id': len(jumps_data) + 1,
                                'flight_time': flight_time,
                                'height_cm': height_cm,
                                'push_time': current_jump_props['push_time'],
                                'rsi': rsi
                            })

                            cv2.putText(display_frame, "LANDING", (width // 2 - 100, height // 2),
                                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                            print(f" >> 落地监测: 高度 {height_cm:.1f}cm | RSI {rsi:.2f}")

        # 状态显示
        if is_jumping:
            cv2.putText(display_frame, "AIRBORNE", (width - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(display_frame, "GROUND", (width - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        out.write(display_frame)
        frame_idx += 1

    cap.release()
    out.release()
    pose.close()

    generate_report(jumps_data)

def generate_report(jumps):
    print("\n" + "=" * 60)
    print("【综合弹跳能力分析报告】")
    print("=" * 60)

    if len(jumps) == 0:
        print("未检测到有效跳跃。")
        return

    # --- 第一步：交互式标注 (让用户告诉程序每次跳的是什么) ---
    labeled_jumps = interactive_label_jumps(jumps)

    print("\n" + "-" * 60)
    print("【详细数据分析】")

    # --- 第二步：基础数据展示 ---
    for j in jumps:
        # 获取用户刚才打的标签名称
        type_name = j.get('type_name', '未知类型')
        print(f"跳跃 #{j['id']} [{type_name}]:")
        print(f"  - 腾空时间: {j['flight_time']:.3f} s")
        print(f"  - 推蹬时间: {j['push_time']:.3f} s")
        print(f"  - 弹跳高度: {j['height_cm']:.2f} cm")
        print(f"  - RSI (爆发效率): {j['rsi']:.2f}")
        print("-" * 30)

    # --- 第三步：智能计算指标 ---

    # 1. 提取各类跳跃中的最佳成绩 (如果用户跳了多次，取最高的一次作为代表)
    best_sj = get_best_jump(jumps, 'SJ')
    best_cmj = get_best_jump(jumps, 'CMJ')
    best_cmj_as = get_best_jump(jumps, 'CMJ-AS')

    # 2. 计算 EUR (需要 SJ 和 CMJ)
    #
    if best_sj and best_cmj:
        print("\n[对比分析 1: EUR 离心利用率]")
        print(f"  - 使用 SJ (跳跃#{best_sj['id']}): {best_sj['height_cm']:.2f} cm")
        print(f"  - 使用 CMJ (跳跃#{best_cmj['id']}): {best_cmj['height_cm']:.2f} cm")

        eur = JumpMetrics.calculate_eur(best_sj['height_cm'], best_cmj['height_cm'])
        print(f"  >>> EUR = {eur:.2f}")

        if eur < 1.0:
            print("  * 异常警告: CMJ 比 SJ 低。可能原因：")
            print("    1. 动作技术问题（下蹲反向跳时制动不足）。")
            print("    2. 神经协调性极差，无法利用拉长-缩短周期。")
        elif eur < 1.1:
            print("  * 诊断: 弹性较差 (<1.1)。你的肌肉力量不错，但肌腱像松了的皮筋。")
            print("  * 建议: 增加快速伸缩复合训练 (Plyometrics)，如跳深、连续跳栏架。")
        else:
            print("  * 评价: 优秀的弹性机制利用率 (>1.1)。")
    else:
        print("\n[对比分析 1: EUR] -> 跳过 (缺少 SJ 或 CMJ 数据)")

    # 3. 计算 摆臂增益 (需要 CMJ 和 CMJ-AS)
    #
    if best_cmj and best_cmj_as:
        print("\n[对比分析 2: 摆臂增益]")
        print(f"  - 使用 CMJ (跳跃#{best_cmj['id']}): {best_cmj['height_cm']:.2f} cm")
        print(f"  - 使用 CMJ-AS (跳跃#{best_cmj_as['id']}): {best_cmj_as['height_cm']:.2f} cm")

        gain_pct, gain_abs = JumpMetrics.calculate_arm_swing_gain(best_cmj['height_cm'], best_cmj_as['height_cm'])
        print(f"  >>> 增益 = {gain_pct:.1f}% (+{gain_abs:.1f} cm)")

        if gain_pct < 10:
            print("  * 诊断: 上肢协调性不足 (<10%)。手臂没有帮助身体获得向上的动量。")
            print("  * 建议: 练习坐姿摆臂跳，体会手臂带动躯干的感觉。")
        elif gain_pct > 25:
            print("  * 诊断: 下肢基础力量偏弱。你过于依赖摆臂技巧，但“引擎”马力不足。")
        else:
            print("  * 评价: 协调性良好 (10%-25%)。")
    else:
        print("\n[对比分析 2: 摆臂增益] -> 跳过 (缺少 CMJ 或 CMJ-AS 数据)")

    print("\n" + "=" * 60)


# --- 辅助函数 ---

def interactive_label_jumps(jumps):
    """
    交互式函数：询问用户每一次跳跃的类型
    """
    print("\n>>> 请协助标记动作类型，以便计算专业指标 <<<")
    print("请输入对应的数字代号:")
    print("  1: SJ (半蹲跳 - 静止起跳)")
    print("  2: CMJ (下蹲反向跳 - 双手叉腰)")
    print("  3: CMJ-AS (摆臂跳)")
    print("  4: 其他/热身 (不参与计算)")

    type_map = {
        '1': 'SJ',
        '2': 'CMJ',
        '3': 'CMJ-AS',
        '4': 'OTHER'
    }

    for j in jumps:
        print(f"\n跳跃 #{j['id']} | 高度: {j['height_cm']:.2f} cm | 腾空: {j['flight_time']:.3f}s")
        while True:
            # 获取用户输入
            choice = input(f"请输入跳跃 #{j['id']} 的类型 (1-4): ").strip()
            if choice in type_map:
                j['type_code'] = type_map[choice]
                j['type_name'] = get_type_description(type_map[choice])
                break
            else:
                print("输入无效，请输入 1, 2, 3 或 4")
    return jumps


def get_best_jump(jumps, type_code):
    """
    从所有跳跃中，找到指定类型中高度最高的那一次
    """
    candidates = [j for j in jumps if j.get('type_code') == type_code]
    if not candidates:
        return None
    # 返回高度最高的那个字典
    return max(candidates, key=lambda x: x['height_cm'])

def get_type_description(code):
    if code == 'SJ': return "半蹲跳 (SJ)"
    if code == 'CMJ': return "反向跳 (CMJ)"
    if code == 'CMJ-AS': return "摆臂跳 (CMJ-AS)"
    return "其他"

# --- 执行 ---
video_file = r'E:\个人\jump (1).mp4'
analyze_video_jumps(video_file)
