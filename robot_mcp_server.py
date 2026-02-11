"""
基于MCP的智能机械臂控制系统
支持模拟模式和真实硬件模式
"""

from mcp.server.fastmcp import FastMCP
from robot_servo_control import ServoControllerStandalone
from typing import Dict, List, Union, Optional
import time
import numpy as np
import os
import json
from scipy.interpolate import interp1d
from robot_servo_control import (forward_kinematics, inverse_kinematics,
                                 load_lookup_table, LOOKUP_TABLE_PATH)

# 创建MCP服务器实例
mcp = FastMCP()

# 模拟模式标志（默认使用模拟模式进行本地测试）
SIMULATION_MODE = os.getenv("SIMULATION_MODE", "true").lower() == "true"

# 舵机控制器实例
servo_controller = None

# 模拟舵机角度状态
simulated_servo_angles = {1: 90.0, 2: 90.0, 3: 90.0, 4: 90.0, 5: 90.0, 6: 90.0}

# 动作保存目录
motion_dir = os.path.join(os.path.dirname(__file__), "motions")

# 确保动作保存目录存在
if not os.path.exists(motion_dir):
    os.makedirs(motion_dir)

# 尝试初始化真实硬件
if not SIMULATION_MODE:
    try:
        servo_controller = ServoControllerStandalone(port_name="COM12", baudrate=1000000, debug=False)
        print("真实硬件模式: 已连接舵机控制器")
    except Exception as e:
        print(f"警告: 无法连接真实硬件，切换到模拟模式: {str(e)}")
        SIMULATION_MODE = True
else:
    print("模拟模式: 使用虚拟舵机")

# 确保查表已加载
try:
    load_lookup_table()
except Exception as e:
    print(f"加载查表失败: {str(e)}")

# 示教录制相关变量
recording = False
recorded_frames = []
recording_interval = 0.1  # 录制间隔，单位秒


def _get_servo_angle(servo_id: int) -> Optional[float]:
    """获取舵机角度（支持模拟和真实模式）"""
    if SIMULATION_MODE:
        return simulated_servo_angles.get(servo_id, 90.0)
    elif servo_controller:
        return servo_controller.get_servo_angle(servo_id)
    return None


def _set_servo_angle(servo_id: int, angle: float) -> bool:
    """设置舵机角度（支持模拟和真实模式）"""
    if SIMULATION_MODE:
        simulated_servo_angles[servo_id] = angle
        return True
    elif servo_controller:
        return servo_controller.set_servo_angle(servo_id, angle)
    return False


def _get_multiple_servo_angles(servo_ids: List[int]) -> Dict[int, Optional[float]]:
    """获取多个舵机角度"""
    result = {}
    for servo_id in servo_ids:
        result[servo_id] = _get_servo_angle(servo_id)
    return result


def _set_multiple_servo_angles(angles: Dict[int, float]) -> bool:
    """设置多个舵机角度"""
    for servo_id, angle in angles.items():
        if not _set_servo_angle(servo_id, angle):
            return False
    return True


#### 机械臂控制工具函数 ####

@mcp.tool()
def arm_turn_left(degrees: float) -> bool:
    """机械臂左转指定角度

    通过控制底座舵机(1号)向左旋转指定角度

    Args:
        degrees: 左转角度，单位为度，范围0-180
                例如：45表示左转45度

    Returns:
        bool: 是否成功执行

    示例:
        arm_turn_left(30)  # 机械臂左转30度
    """
    try:
        current_angle = _get_servo_angle(1)
        if current_angle is None:
            print("错误: 无法获取底座舵机当前角度")
            return False

        target_angle = current_angle - degrees

        if target_angle < 0:
            target_angle = 0
            print(f"警告: 目标角度超出范围，已限制为最小值0度")

        result = _set_servo_angle(1, target_angle)
        if result:
            print(f"机械臂左转 {degrees} 度，当前角度: {target_angle}")
        return result
    except Exception as e:
        print(f"左转失败: {str(e)}")
        return False


@mcp.tool()
def arm_turn_right(degrees: float) -> bool:
    """机械臂右转指定角度

    通过控制底座舵机(1号)向右旋转指定角度

    Args:
        degrees: 右转角度，单位为度，范围0-180
                例如：45表示右转45度

    Returns:
        bool: 是否成功执行

    示例:
        arm_turn_right(30)  # 机械臂右转30度
    """
    try:
        current_angle = _get_servo_angle(1)
        if current_angle is None:
            print("错误: 无法获取底座舵机当前角度")
            return False

        target_angle = current_angle + degrees

        if target_angle > 180:
            target_angle = 180
            print(f"警告: 目标角度超出范围，已限制为最大值180度")

        result = _set_servo_angle(1, target_angle)
        if result:
            print(f"机械臂右转 {degrees} 度，当前角度: {target_angle}")
        return result
    except Exception as e:
        print(f"右转失败: {str(e)}")
        return False


@mcp.tool()
def arm_move_forward(distance_cm: float) -> bool:
    """机械臂向前移动指定距离

    通过逆运动学计算，控制机械臂末端向前移动指定距离

    Args:
        distance_cm: 向前移动的距离，单位为厘米
                    例如：5表示向前移动5厘米

    Returns:
        bool: 是否成功执行

    示例:
        arm_move_forward(3)  # 机械臂向前移动3厘米
    """
    try:
        angles_dict = _get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False

        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]

        target_x = current_x - distance_cm
        target_y = current_y

        th2, th3, th4 = inverse_kinematics(target_x, target_y)

        _set_servo_angle(2, th2)
        _set_servo_angle(3, th3)
        _set_servo_angle(4, th4)

        time.sleep(1.0)
        print(f"机械臂向前移动 {distance_cm} 厘米")
        return True
    except Exception as e:
        print(f"向前移动失败: {str(e)}")
        return False


@mcp.tool()
def arm_move_backward(distance_cm: float) -> bool:
    """机械臂向后移动指定距离

    通过逆运动学计算，控制机械臂末端向后移动指定距离

    Args:
        distance_cm: 向后移动的距离，单位为厘米
                    例如：5表示向后移动5厘米

    Returns:
        bool: 是否成功执行

    示例:
        arm_move_backward(3)  # 机械臂向后移动3厘米
    """
    try:
        angles_dict = _get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False

        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]

        target_x = current_x + distance_cm
        target_y = current_y

        th2, th3, th4 = inverse_kinematics(target_x, target_y)

        _set_servo_angle(2, th2)
        _set_servo_angle(3, th3)
        _set_servo_angle(4, th4)

        time.sleep(1.0)
        print(f"机械臂向后移动 {distance_cm} 厘米")
        return True
    except Exception as e:
        print(f"向后移动失败: {str(e)}")
        return False


@mcp.tool()
def arm_lift_up(distance_cm: float) -> bool:
    """机械臂提起指定距离

    通过逆运动学计算，控制机械臂末端向上移动指定距离

    Args:
        distance_cm: 向上移动的距离，单位为厘米
                    例如：5表示向上移动5厘米

    Returns:
        bool: 是否成功执行

    示例:
        arm_lift_up(3)  # 机械臂向上提起3厘米
    """
    try:
        angles_dict = _get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False

        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]

        target_x = current_x
        target_y = current_y + distance_cm

        th2, th3, th4 = inverse_kinematics(target_x, target_y)

        _set_servo_angle(2, th2)
        _set_servo_angle(3, th3)
        _set_servo_angle(4, th4)

        time.sleep(1.0)
        print(f"机械臂向上提起 {distance_cm} 厘米")
        return True
    except Exception as e:
        print(f"提起失败: {str(e)}")
        return False


@mcp.tool()
def arm_put_down(distance_cm: float) -> bool:
    """机械臂放下指定距离

    通过逆运动学计算，控制机械臂末端向下移动指定距离

    Args:
        distance_cm: 向下移动的距离，单位为厘米
                    例如：5表示向下移动5厘米

    Returns:
        bool: 是否成功执行

    示例:
        arm_put_down(3)  # 机械臂向下放下3厘米
    """
    try:
        angles_dict = _get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False

        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]

        target_x = current_x
        target_y = current_y - distance_cm

        th2, th3, th4 = inverse_kinematics(target_x, target_y)

        _set_servo_angle(2, th2)
        _set_servo_angle(3, th3)
        _set_servo_angle(4, th4)

        time.sleep(1.0)
        print(f"机械臂向下放下 {distance_cm} 厘米")
        return True
    except Exception as e:
        print(f"放下失败: {str(e)}")
        return False


@mcp.tool()
def arm_go_home() -> bool:
    """机械臂回到初始位置

    将所有舵机移动到预设的初始位置

    Returns:
        bool: 是否成功执行

    示例:
        arm_go_home()  # 机械臂回到初始位置
    """
    try:
        for servo_id in range(1, 7):
            _set_servo_angle(servo_id, 90.0)
        time.sleep(2.0)
        print("机械臂已回到初始位置")
        return True
    except Exception as e:
        print(f"回到初始位置失败: {str(e)}")
        return False


@mcp.tool()
def arm_relax() -> bool:
    """机械臂放松(禁用扭矩)

    禁用所有舵机的扭矩，使机械臂可以被手动移动

    Returns:
        bool: 是否成功执行

    示例:
        arm_relax()  # 机械臂放松，可以手动移动
    """
    try:
        if SIMULATION_MODE:
            print("模拟模式: 机械臂已放松")
            return True
        elif servo_controller:
            return servo_controller.sync_disable_torque([1, 2, 3, 4, 5, 6])
        return False
    except Exception as e:
        print(f"放松失败: {str(e)}")
        return False


@mcp.tool()
def arm_tighten() -> bool:
    """机械臂使劲(启用扭矩)

    启用所有舵机的扭矩，使机械臂保持当前位置

    Returns:
        bool: 是否成功执行

    示例:
        arm_tighten()  # 机械臂使劲，保持当前位置
    """
    try:
        if SIMULATION_MODE:
            print("模拟模式: 机械臂已使劲")
            return True
        elif servo_controller:
            return servo_controller.sync_enable_torque([1, 2, 3, 4, 5, 6])
        return False
    except Exception as e:
        print(f"使劲失败: {str(e)}")
        return False


@mcp.tool()
def arm_start_teaching(motion_name: str) -> bool:
    """开始示教录制

    禁用舵机扭矩，允许用户手动拖动机械臂，并开始录制动作

    Args:
        motion_name: 动作名称，用于保存录制的动作
                    例如："pick_and_place"

    Returns:
        bool: 是否成功开始录制

    示例:
        arm_start_teaching("pick_and_place")  # 开始录制名为"pick_and_place"的动作
    """
    global recording, recorded_frames

    try:
        if recording:
            print("已经在录制中，请先停止当前录制")
            return False

        if not motion_name or not motion_name.strip():
            print("错误: 动作名称不能为空")
            return False

        if SIMULATION_MODE:
            print("模拟模式: 开始录制动作（模拟）")
        elif servo_controller:
            if not servo_controller.sync_disable_torque([1, 2, 3, 4, 5, 6]):
                print("错误: 无法禁用舵机扭矩")
                return False

        recorded_frames = []

        import threading
        recording = True
        threading.Thread(target=_recording_thread, args=(motion_name,), daemon=True).start()

        print(f"示教录制已开始，动作名称: {motion_name}")
        print("请手动拖动机械臂完成动作示教")
        return True
    except Exception as e:
        print(f"开始示教录制失败: {str(e)}")
        recording = False
        return False


def _recording_thread(motion_name):
    """录制线程函数"""
    global recording, recorded_frames

    try:
        print("录制线程已启动")
        start_time = time.time()

        while recording:
            angles = _get_multiple_servo_angles([1, 2, 3, 4, 5, 6])

            if all(angle is not None for angle in angles.values()):
                frame = {
                    "timestamp": float(time.time() - start_time),
                    "angles": angles
                }
                recorded_frames.append(frame)

                if len(recorded_frames) % 10 == 0:
                    print(f"已录制 {len(recorded_frames)} 帧")
            else:
                print("警告: 无法读取所有舵机角度")

            time.sleep(recording_interval)
    except Exception as e:
        print(f"录制线程异常: {str(e)}")
    finally:
        if recording:
            _stop_recording(motion_name)


@mcp.tool()
def arm_stop_teaching(motion_name: str) -> bool:
    """停止示教录制

    停止录制，启用舵机扭矩，并保存录制的动作

    Args:
        motion_name: 动作名称，用于保存录制的动作
                    例如："pick_and_place"

    Returns:
        bool: 是否成功停止录制并保存动作

    示例:
        arm_stop_teaching("pick_and_place")  # 停止录制并保存名为"pick_and_place"的动作
    """
    global recording

    try:
        if not recording:
            print("当前没有录制在进行")
            return False

        return _stop_recording(motion_name)
    except Exception as e:
        print(f"停止示教录制失败: {str(e)}")
        recording = False
        return False


def _stop_recording(motion_name):
    """停止录制并保存动作"""
    global recording, recorded_frames

    try:
        recording = False

        if SIMULATION_MODE:
            print("模拟模式: 动作录制停止")
        elif servo_controller:
            servo_controller.sync_enable_torque([1, 2, 3, 4, 5, 6])

        if not recorded_frames:
            print("没有录制到任何动作帧")
            return False

        interpolated_frames = _interpolate_motion(recorded_frames)

        motion_file = os.path.join(motion_dir, f"{motion_name}.json")
        with open(motion_file, 'w') as f:
            json.dump({
                "name": motion_name,
                "frames": interpolated_frames,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }, f, indent=2)

        print(f"动作已保存: {motion_file}")
        print(f"原始帧数: {len(recorded_frames)}, 插补后帧数: {len(interpolated_frames)}")

        recorded_frames = []
        return True
    except Exception as e:
        print(f"保存动作失败: {str(e)}")
        return False


def _interpolate_motion(frames, target_fps=30):
    """对录制的动作进行插补处理，使动作更平滑"""
    if not frames:
        return []

    timestamps = [frame["timestamp"] for frame in frames]

    servo_angles = {}
    for servo_id in frames[0]["angles"].keys():
        angles = [frame["angles"][servo_id] for frame in frames]
        servo_angles[servo_id] = interp1d(
            timestamps,
            angles,
            kind='cubic',
            bounds_error=False,
            fill_value=(angles[0], angles[-1])
        )

    start_time = timestamps[0]
    end_time = timestamps[-1]
    duration = end_time - start_time
    num_frames = int(duration * target_fps) + 1
    new_timestamps = np.linspace(start_time, end_time, num_frames)

    interpolated_frames = []
    for ts in new_timestamps:
        frame = {
            "timestamp": ts,
            "angles": {servo_id: float(interp(ts)) for servo_id, interp in servo_angles.items()}
        }
        interpolated_frames.append(frame)

    return interpolated_frames


@mcp.tool()
def arm_playback_motion(motion_name: str, speed_factor: float = 1.0) -> bool:
    """回放录制的动作

    加载并回放之前录制的动作

    Args:
        motion_name: 动作名称
                    例如："pick_and_place"
        speed_factor: 回放速度因子，大于1加速，小于1减速
                    例如：2.0表示以2倍速回放

    Returns:
        bool: 是否成功回放动作

    示例:
        arm_playback_motion("pick_and_place")  # 回放名为"pick_and_place"的动作
        arm_playback_motion("pick_and_place", 0.5)  # 以0.5倍速回放动作
    """
    try:
        motion_file = os.path.join(motion_dir, f"{motion_name}.json")
        if not os.path.exists(motion_file):
            print(f"错误: 动作文件不存在: {motion_file}")
            return False

        with open(motion_file, 'r') as f:
            motion_data = json.load(f)

        frames = motion_data.get("frames", [])
        if not frames:
            print("错误: 动作文件中没有帧数据")
            return False

        if speed_factor <= 0:
            print("警告: 速度因子必须大于0，已设为默认值1.0")
            speed_factor = 1.0

        print(f"开始回放动作: {motion_name}, 帧数: {len(frames)}, 速度因子: {speed_factor}")

        start_time = time.time()

        for i, frame in enumerate(frames):
            frame_time = float(frame["timestamp"]) / speed_factor
            current_time = time.time() - start_time
            wait_time = frame_time - current_time

            if wait_time > 0:
                time.sleep(wait_time)

            angles = {}
            for servo_id, angle in frame["angles"].items():
                angles[int(servo_id)] = float(angle)

            _set_multiple_servo_angles(angles)

            if i % 10 == 0:
                print(f"回放进度: {i+1}/{len(frames)}")

        print(f"动作回放完成: {motion_name}")
        return True
    except Exception as e:
        print(f"回放动作失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


@mcp.tool()
def arm_list_motions() -> List[str]:
    """列出所有已保存的动作

    Returns:
        List[str]: 动作名称列表

    示例:
        arm_list_motions()  # 列出所有已保存的动作
    """
    try:
        motion_files = [f for f in os.listdir(motion_dir) if f.endswith('.json')]
        motion_names = [os.path.splitext(f)[0] for f in motion_files]

        if not motion_names:
            print("没有找到已保存的动作")
        else:
            print(f"找到 {len(motion_names)} 个已保存的动作:")
            for name in motion_names:
                print(f"- {name}")

        return motion_names
    except Exception as e:
        print(f"列出动作失败: {str(e)}")
        return []


def main():
    """主入口函数"""
    print("机械臂控制服务器已启动...")
    print(f"运行模式: {'模拟模式' if SIMULATION_MODE else '真实硬件模式'}")
    # 支持stdio和sse两种传输协议
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()