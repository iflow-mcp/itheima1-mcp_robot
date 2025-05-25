from mcp.server.fastmcp import FastMCP
from servo_control_standalone import ServoControllerStandalone
from typing import Dict, List, Union, Optional
import time
import numpy as np
import os
import json
from scipy.interpolate import interp1d
from servo_control_standalone import (forward_kinematics, inverse_kinematics, 
                                     load_lookup_table, LOOKUP_TABLE_PATH)

# 创建MCP服务器实例
mcp = FastMCP()

# 创建舵机控制器实例
servo_controller = ServoControllerStandalone(port_name="COM12", baudrate=1000000, debug=False)

# 确保查表已加载
try:
    load_lookup_table()
except Exception as e:
    print(f"加载查表失败: {str(e)}")

# 示教录制相关变量
recording = False
recorded_frames = []
recording_interval = 0.1  # 录制间隔，单位秒
motion_dir = "e:\\tools\\mcparm2\\motions"  # 动作文件保存目录

# 确保动作保存目录存在
if not os.path.exists(motion_dir):
    os.makedirs(motion_dir)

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
        # 获取当前底座舵机角度
        current_angle = servo_controller.get_servo_angle(1)
        if current_angle is None:
            print("错误: 无法获取底座舵机当前角度")
            return False
        
        # 计算目标角度 (左转减少角度) - 修正方向
        target_angle = current_angle - degrees
        
        # 确保角度在有效范围内
        if target_angle < 0:
            target_angle = 0
            print(f"警告: 目标角度超出范围，已限制为最小值0度")
        
        # 设置舵机角度
        return servo_controller.set_servo_angle(1, target_angle)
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
        # 获取当前底座舵机角度
        current_angle = servo_controller.get_servo_angle(1)
        if current_angle is None:
            print("错误: 无法获取底座舵机当前角度")
            return False
        
        # 计算目标角度 (右转增加角度) - 修正方向
        target_angle = current_angle + degrees
        
        # 确保角度在有效范围内
        if target_angle > 180:
            target_angle = 180
            print(f"警告: 目标角度超出范围，已限制为最大值180度")
        
        # 设置舵机角度
        return servo_controller.set_servo_angle(1, target_angle)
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
        # 获取当前舵机角度
        angles_dict = servo_controller.get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False
        
        # 使用正向运动学计算当前末端位置
        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]
        
        # 计算目标位置 (向前是X轴负方向)
        target_x = current_x - distance_cm
        target_y = current_y
        
        # 使用逆运动学计算目标角度
        th2, th3, th4 = inverse_kinematics(target_x, target_y)
        
        # 设置舵机角度
        servo_controller.set_servo_angle(2, th2)
        servo_controller.set_servo_angle(3, th3)
        servo_controller.set_servo_angle(4, th4)
        
        # 等待移动完成
        time.sleep(1.0)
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
        # 获取当前舵机角度
        angles_dict = servo_controller.get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False
        
        # 使用正向运动学计算当前末端位置
        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]
        
        # 计算目标位置 (向后是X轴正方向)
        target_x = current_x + distance_cm
        target_y = current_y
        
        # 使用逆运动学计算目标角度
        th2, th3, th4 = inverse_kinematics(target_x, target_y)
        
        # 设置舵机角度
        servo_controller.set_servo_angle(2, th2)
        servo_controller.set_servo_angle(3, th3)
        servo_controller.set_servo_angle(4, th4)
        
        # 等待移动完成
        time.sleep(1.0)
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
        arm_lift_up(3)  # 机械臂向上移动3厘米
    """
    try:
        # 获取当前舵机角度
        angles_dict = servo_controller.get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False
        
        # 使用正向运动学计算当前末端位置
        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]
        
        # 计算目标位置 (向上是Y轴正方向)
        target_x = current_x
        target_y = current_y + distance_cm
        
        # 使用逆运动学计算目标角度
        th2, th3, th4 = inverse_kinematics(target_x, target_y)
        
        # 设置舵机角度
        servo_controller.set_servo_angle(2, th2)
        servo_controller.set_servo_angle(3, th3)
        servo_controller.set_servo_angle(4, th4)
        
        # 等待移动完成
        time.sleep(1.0)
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
        arm_put_down(3)  # 机械臂向下移动3厘米
    """
    try:
        # 获取当前舵机角度
        angles_dict = servo_controller.get_multiple_servo_angles([2, 3, 4])
        if not all(angle is not None for angle in angles_dict.values()):
            print("错误: 无法获取舵机当前角度")
            return False
        
        # 使用正向运动学计算当前末端位置
        joints = forward_kinematics(angles_dict[2], angles_dict[3], angles_dict[4])
        current_x, current_y = joints[3]
        
        # 计算目标位置 (向下是Y轴负方向)
        target_x = current_x
        target_y = current_y - distance_cm
        
        # 使用逆运动学计算目标角度
        th2, th3, th4 = inverse_kinematics(target_x, target_y)
        
        # 设置舵机角度
        servo_controller.set_servo_angle(2, th2)
        servo_controller.set_servo_angle(3, th3)
        servo_controller.set_servo_angle(4, th4)
        
        # 等待移动完成
        time.sleep(1.0)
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
        result = servo_controller.go_home()
        time.sleep(2.0)  # 等待移动完成
        return result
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
        # 禁用所有舵机扭矩
        return servo_controller.sync_disable_torque([1, 2, 3, 4, 5, 6])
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
        # 启用所有舵机扭矩
        return servo_controller.sync_enable_torque([1, 2, 3, 4, 5, 6])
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
        # 检查是否已经在录制
        if recording:
            print("已经在录制中，请先停止当前录制")
            return False
        
        # 检查动作名称是否有效
        if not motion_name or not motion_name.strip():
            print("错误: 动作名称不能为空")
            return False
        
        # 禁用所有舵机扭矩，使机械臂可以被手动移动
        if not servo_controller.sync_disable_torque([1, 2, 3, 4, 5, 6]):
            print("错误: 无法禁用舵机扭矩")
            return False
        
        # 重置录制帧列表
        recorded_frames = []
        
        # 启动录制线程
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
            # 读取当前所有舵机角度
            angles = servo_controller.get_multiple_servo_angles([1, 2, 3, 4, 5, 6])
            
            # 检查是否成功读取所有角度
            if all(angle is not None for angle in angles.values()):
                # 记录当前时间和角度
                frame = {
                    "timestamp": float(time.time() - start_time),
                    "angles": angles
                }
                recorded_frames.append(frame)
                
                if len(recorded_frames) % 10 == 0:
                    print(f"已录制 {len(recorded_frames)} 帧")
            else:
                print("警告: 无法读取所有舵机角度")
            
            # 等待下一个录制间隔
            time.sleep(recording_interval)
    except Exception as e:
        print(f"录制线程异常: {str(e)}")
    finally:
        if recording:
            # 如果因为异常退出，确保停止录制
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
        # 检查是否正在录制
        if not recording:
            print("当前没有录制在进行")
            return False
        
        # 停止录制并保存动作
        return _stop_recording(motion_name)
    except Exception as e:
        print(f"停止示教录制失败: {str(e)}")
        recording = False
        return False

def _stop_recording(motion_name):
    """停止录制并保存动作"""
    global recording, recorded_frames
    
    try:
        # 标记录制结束
        recording = False
        
        # 启用所有舵机扭矩
        servo_controller.sync_enable_torque([1, 2, 3, 4, 5, 6])
        
        # 检查是否有录制的帧
        if not recorded_frames:
            print("没有录制到任何动作帧")
            return False
        
        # 对动作进行插补处理
        interpolated_frames = _interpolate_motion(recorded_frames)
        
        # 保存动作到文件
        motion_file = os.path.join(motion_dir, f"{motion_name}.json")
        with open(motion_file, 'w') as f:
            json.dump({
                "name": motion_name,
                "frames": interpolated_frames,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }, f, indent=2)
        
        print(f"动作已保存: {motion_file}")
        print(f"原始帧数: {len(recorded_frames)}, 插补后帧数: {len(interpolated_frames)}")
        
        # 清空录制帧
        recorded_frames = []
        return True
    except Exception as e:
        print(f"保存动作失败: {str(e)}")
        return False

def _interpolate_motion(frames, target_fps=30):
    """对录制的动作进行插补处理，使动作更平滑
    
    Args:
        frames: 原始录制帧列表
        target_fps: 目标帧率，默认30fps
        
    Returns:
        插补后的帧列表
    """
    if not frames:
        return []
    
    # 提取时间戳和各舵机角度
    timestamps = [frame["timestamp"] for frame in frames]
    
    # 为每个舵机创建插值函数
    servo_angles = {}
    for servo_id in frames[0]["angles"].keys():
        angles = [frame["angles"][servo_id] for frame in frames]
        # 创建三次样条插值函数
        servo_angles[servo_id] = interp1d(
            timestamps, 
            angles, 
            kind='cubic', 
            bounds_error=False, 
            fill_value=(angles[0], angles[-1])
        )
    
    # 创建新的时间戳序列
    start_time = timestamps[0]
    end_time = timestamps[-1]
    duration = end_time - start_time
    
    # 计算需要的帧数
    num_frames = int(duration * target_fps) + 1
    
    # 生成均匀分布的时间戳
    new_timestamps = np.linspace(start_time, end_time, num_frames)
    
    # 生成插补后的帧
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
        # 检查动作文件是否存在
        motion_file = os.path.join(motion_dir, f"{motion_name}.json")
        if not os.path.exists(motion_file):
            print(f"错误: 动作文件不存在: {motion_file}")
            return False
        
        # 加载动作文件
        with open(motion_file, 'r') as f:
            motion_data = json.load(f)
        
        frames = motion_data.get("frames", [])
        if not frames:
            print("错误: 动作文件中没有帧数据")
            return False
        
        # 确保速度因子有效
        if speed_factor <= 0:
            print("警告: 速度因子必须大于0，已设为默认值1.0")
            speed_factor = 1.0
        
        print(f"开始回放动作: {motion_name}, 帧数: {len(frames)}, 速度因子: {speed_factor}")
        
        # 启用所有舵机扭矩
        servo_controller.sync_enable_torque([1, 2, 3, 4, 5, 6])
        
        # 回放动作
        start_time = time.time()
        last_frame_time = 0
        
        for i, frame in enumerate(frames):
            # 计算当前帧应该在什么时间点播放
            frame_time = float(frame["timestamp"]) / speed_factor
            
            # 计算需要等待的时间
            current_time = time.time() - start_time
            wait_time = frame_time - current_time
            
            # 如果需要等待，则等待
            if wait_time > 0:
                time.sleep(wait_time)
            
            # 设置舵机角度 - 确保所有角度都是浮点数
            angles = {}
            for servo_id, angle in frame["angles"].items():
                # 将字符串键转换为整数，将角度值转换为浮点数
                angles[int(servo_id)] = float(angle)
            
            # 设置舵机角度
            servo_controller.set_multiple_servo_angles(angles)
            
            # 每10帧打印一次进度
            if i % 10 == 0:
                print(f"回放进度: {i+1}/{len(frames)}")
            
            last_frame_time = frame_time
        
        print(f"动作回放完成: {motion_name}")
        return True
    except Exception as e:
        print(f"回放动作失败: {str(e)}")
        import traceback
        traceback.print_exc()  # 打印详细错误堆栈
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
        # 获取动作目录中的所有JSON文件
        motion_files = [f for f in os.listdir(motion_dir) if f.endswith('.json')]
        
        # 提取动作名称（去掉.json后缀）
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

if __name__ == "__main__":
    # 初始化并运行服务器
    print("机械臂控制服务器已启动...")
    mcp.run(transport='sse')