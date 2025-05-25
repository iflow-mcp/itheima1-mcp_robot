#!/usr/bin/env python
# -*- coding: utf-8 -*-
# pylint: disable=no-member,possibly-unused-variable,attribute-defined-outside-init
import serial
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import pickle
import os
# 连杆长度
L1 = 11.7
L2 = 11.7
L3 = 17.2

# 查表文件路径
LOOKUP_TABLE_PATH = "e:\\tools\\mcparm2\\ik_lookup_table.pkl"

# 创建查表插值器
ik_interpolator = None

def forward_kinematics(theta1, theta2, theta3):
    """
    正向运动学计算
    theta1: L1与x轴负方向的夹角(0-180度)
    theta2: L2与L1的夹角(0-180度)
    theta3: L3与L2的夹角(0-180度)
    返回: (x0,y0), (x1,y1), (x2,y2), (x3,y3) 各关节坐标
    """
    # 转换为弧度
    theta1_rad = np.radians(theta1)
    theta2_rad = np.radians(theta2 - 90)  # 调整为90度时与L1同向
    theta3_rad = np.radians(theta3 - 90)  # 调整为90度时与L2同向
    
    # 计算各关节坐标
    x0, y0 = 0, 0
    x1 = L1 * np.cos(theta1_rad)
    y1 = L1 * np.sin(theta1_rad)
    x2 = x1 + L2 * np.cos(theta1_rad + theta2_rad)
    y2 = y1 + L2 * np.sin(theta1_rad + theta2_rad)
    x3 = x2 + L3 * np.cos(theta1_rad + theta2_rad + theta3_rad)
    y3 = y2 + L3 * np.sin(theta1_rad + theta2_rad + theta3_rad)
    
    # 打印末端坐标
    print(f"末端执行器坐标: x={x3:.2f}, y={y3:.2f}")
    
    return (x0, y0), (x1, y1), (x2, y2), (x3, y3)

# 添加查表相关函数
def generate_lookup_table(resolution=30, save=True):
    """
    生成逆运动学查表
    
    参数:
        resolution: 每个维度的采样点数
        save: 是否保存到文件
    
    返回:
        interpolator: 插值器对象
    """
    print("正在生成逆运动学查表...")
    
    # 计算工作空间范围
    max_reach = L1 + L2 + L3
    
    # 存储有效点的坐标和对应的角度
    valid_points = []
    valid_angles = []
    
    # 遍历角度空间 - 增加分辨率
    theta1_samples = np.linspace(0, 180, resolution)
    theta2_samples = np.linspace(0, 180, resolution)
    theta3_samples = np.linspace(0, 180, resolution)
    
    total = len(theta1_samples) * len(theta2_samples) * len(theta3_samples)
    count = 0
    
    for theta1 in theta1_samples:
        for theta2 in theta2_samples:
            for theta3 in theta3_samples:
                # 计算末端位置
                joints = forward_kinematics(theta1, theta2, theta3)
                end_x, end_y = joints[3]
                
                # 存储点和对应的角度
                valid_points.append([end_x, end_y])
                valid_angles.append([theta1, theta2, theta3])
                
                count += 1
                if count % 5000 == 0:
                    print(f"进度: {count}/{total} ({count/total*100:.1f}%)")
    
    # 转换为numpy数组
    valid_points = np.array(valid_points)
    valid_angles = np.array(valid_angles)
    
    # 创建插值器 - 使用更适合的插值方法
    from scipy.interpolate import NearestNDInterpolator
    interpolator = NearestNDInterpolator(valid_points, valid_angles)
    
    # 保存到文件
    if save:
        data = {
            'points': valid_points,
            'angles': valid_angles
        }
        with open(LOOKUP_TABLE_PATH, 'wb') as f:
            pickle.dump(data, f)
        print(f"查表已保存到 {LOOKUP_TABLE_PATH}")
    
    print("查表生成完成！")
    return interpolator

def load_lookup_table():
    """
    加载逆运动学查表
    
    返回:
        interpolator: 插值器对象
    """
    global ik_interpolator
    
    if ik_interpolator is not None:
        return ik_interpolator
    
    if os.path.exists(LOOKUP_TABLE_PATH):
        print("正在加载逆运动学查表...")
        try:
            with open(LOOKUP_TABLE_PATH, 'rb') as f:
                data = pickle.load(f)
            
            # 创建插值器 - 使用最近邻插值
            from scipy.interpolate import NearestNDInterpolator
            ik_interpolator = NearestNDInterpolator(data['points'], data['angles'])
            print("查表加载完成！")
        except Exception as e:
            print(f"加载查表失败: {e}，将重新生成")
            os.remove(LOOKUP_TABLE_PATH)  # 删除可能损坏的文件
            ik_interpolator = generate_lookup_table()
    else:
        print("查表文件不存在，正在生成...")
        ik_interpolator = generate_lookup_table()
    
    return ik_interpolator


def inverse_kinematics_lookup(x, y):
    """
    使用查表法进行逆运动学计算
    
    参数:
        x, y: 末端执行器坐标
    
    返回:
        theta1, theta2, theta3: 各连杆角度(0-180度)
    """
    # 加载或生成查表
    interpolator = load_lookup_table()
    
    # 使用插值器计算角度
    result = interpolator(x, y)
    
    # 检查结果是否有效
    if np.any(np.isnan(result)):
        # 如果插值失败，尝试使用原始解析解
        return inverse_kinematics_original(x, y)
    
    return result[0], result[1], result[2]

# 重命名原始的逆运动学函数
def inverse_kinematics_original(x, y):
    """
    原始逆向运动学计算
    参数:
        x, y: 末端执行器坐标
    返回:
        theta1, theta2, theta3: 各连杆角度(0-180度)
    """
    # 计算到原点的距离
    d = np.hypot(x, y)
    
    # 检查是否可达
    max_reach = L1 + L2 + L3
    min_reach = max(0, L1 - L2 - L3, L2 - L1 - L3, L3 - L1 - L2)
    if d > max_reach or d < min_reach:
        raise ValueError(f"目标点({x:.2f}, {y:.2f})不可达，距离={d:.2f}")
    
    # 计算theta1 (基础角度)
    theta1 = np.degrees(np.arctan2(y, x))
    if theta1 < 0:
        theta1 += 360
    
    # 尝试不同的theta1值，找到能够到达目标点的解
    best_error = float('inf')
    best_angles = (theta1, 90, 90)  # 默认值
    
    for test_theta1 in [theta1, (theta1 + 180) % 360]:
        if 0 <= test_theta1 <= 180:  # 只考虑有效范围内的theta1
            for test_theta2 in range(0, 181, 5):  # 以5度为步长搜索theta2
                for test_theta3 in range(0, 181, 5):  # 以5度为步长搜索theta3
                    # 计算末端位置
                    joints = forward_kinematics(test_theta1, test_theta2, test_theta3)
                    end_x, end_y = joints[3]
                    
                    # 计算误差
                    error = np.hypot(end_x - x, end_y - y)
                    
                    # 更新最佳解
                    if error < best_error:
                        best_error = error
                        best_angles = (test_theta1, test_theta2, test_theta3)
                    
                    # 如果误差足够小，提前结束
                    if error < 0.1:
                        return best_angles
    
    # 如果找到了合理的解，进行精细搜索
    if best_error < 5.0:
        theta1, theta2, theta3 = best_angles
        # 在最佳解附近进行精细搜索
        for dt1 in range(-5, 6):
            for dt2 in range(-5, 6):
                for dt3 in range(-5, 6):
                    t1 = min(180, max(0, theta1 + dt1))
                    t2 = min(180, max(0, theta2 + dt2))
                    t3 = min(180, max(0, theta3 + dt3))
                    
                    joints = forward_kinematics(t1, t2, t3)
                    end_x, end_y = joints[3]
                    
                    error = np.hypot(end_x - x, end_y - y)
                    
                    if error < best_error:
                        best_error = error
                        best_angles = (t1, t2, t3)
    
    print(f"逆解误差: {best_error:.4f}")
    return best_angles

# 修改主逆运动学函数使用查表法
def inverse_kinematics(x, y):
    """
    逆向运动学计算（使用查表法优化）
    参数:
        x, y: 末端执行器坐标
    返回:
        theta1, theta2, theta3: 各连杆角度(0-180度)
    """
    try:
        # 尝试使用查表法
        return inverse_kinematics_lookup(x, y)
    except Exception as e:
        print(f"查表法失败: {e}，回退到原始算法")
        # 如果查表法失败，回退到原始算法
        return inverse_kinematics_original(x, y)


# 通信结果常量
COMM_SUCCESS = 0
COMM_PORT_BUSY = -1
COMM_TX_FAIL = -2
COMM_RX_FAIL = -3
COMM_TX_ERROR = -4
COMM_RX_WAITING = -5
COMM_RX_TIMEOUT = -6
COMM_RX_CORRUPT = -7
COMM_NOT_AVAILABLE = -9

# 指令常量
INST_PING = 1
INST_READ = 2
INST_WRITE = 3
INST_REG_WRITE = 4
INST_ACTION = 5
INST_SYNC_WRITE = 131  # 0x83
INST_SYNC_READ = 130   # 0x82

# 广播ID
BROADCAST_ID = 0xFE

# 舵机内存地址常量
ADDR_GOAL_POSITION = 42  # 目标位置地址
ADDR_MOVING_SPEED = 46   # 运行速度地址
ADDR_PRESENT_POSITION = 56  # 当前位置地址
ADDR_TORQUE_ENABLE = 40  # 扭矩使能地址

class ServoControllerStandalone:
    def __init__(self, port_name="COM4", baudrate=1000000, timeout=0.1, debug=False):
        """
        初始化舵机控制器
        
        Args:
            port_name: 串口名称，默认为COM4
            baudrate: 波特率，默认为1000000
            timeout: 超时时间，默认为0.1秒
            debug: 是否打印调试信息，默认为False
        """
        self.port_name = port_name
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_port = None
        self.is_open = False
        self.debug = debug
        
        # 打开串口
        try:
            self.serial_port = serial.Serial(
                port=port_name,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=timeout
            )
            self.is_open = True
            if self.debug:
                print("串口打开成功")
        except Exception as e:
            print(f"串口打开失败: {e}")
            self.is_open = False
    
    def __del__(self):
        """析构函数，确保关闭串口"""
        self.close()
    
    def close(self):
        """关闭串口"""
        if self.serial_port and self.is_open:
            self.serial_port.close()
            self.is_open = False
            if self.debug:
                print("串口已关闭")
    
    def _calculate_checksum(self, data):
        """
        计算校验和
        
        Args:
            data: 数据包字节列表
            
        Returns:
            checksum: 校验和
        """
        return (~sum(data)) & 0xFF
    
    def _send_packet(self, servo_id, instruction, parameters=None):
        """
        发送数据包
        
        Args:
            servo_id: 舵机ID
            instruction: 指令
            parameters: 参数列表
            
        Returns:
            result: 发送结果
        """
        if not self.is_open:
            return COMM_PORT_BUSY
        
        if parameters is None:
            parameters = []
        
        # 发送前清空接收缓冲区
        self.serial_port.reset_input_buffer()
        
        # 构建数据包
        packet = [0xFF, 0xFF, servo_id, len(parameters) + 2, instruction]
        packet.extend(parameters)
        
        # 计算校验和
        checksum = self._calculate_checksum(packet[2:])
        packet.append(checksum)
        
        # 发送数据包
        try:
            self.serial_port.write(bytes(packet))
            # 确保数据完全发送出去
            self.serial_port.flush()
            return COMM_SUCCESS
        except Exception as e:
            if self.debug:
                print(f"发送数据包失败: {e}")
            return COMM_TX_FAIL
    
    def _read_packet(self, servo_id, expected_length=None):
        """
        读取数据包
        
        Args:
            servo_id: 舵机ID
            expected_length: 预期数据长度
            
        Returns:
            result: 读取结果
            error: 错误码
            data: 读取的数据
        """
        if not self.is_open:
            return COMM_PORT_BUSY, 0, []
        
        # 不要在这里清空接收缓冲区，可能会丢失响应
        # self.serial_port.reset_input_buffer()
        
        # 等待数据
        start_time = time.time()
        packet = []
        packet_start_found = 0
        
        # 增加一个小延迟，确保舵机有足够时间响应
        time.sleep(0.01)
        
        while (time.time() - start_time) < self.timeout:
            if self.serial_port.in_waiting > 0:
                data = self.serial_port.read(1)
                
                # 寻找包头 (0xFF 0xFF)
                if packet_start_found < 2:
                    if data[0] == 0xFF:
                        packet.append(0xFF)
                        packet_start_found += 1
                    else:
                        packet = []
                        packet_start_found = 0
                else:
                    packet.append(data[0])
                    
                    # 如果已经读取到长度字段，检查是否接收到完整的数据包
                    if len(packet) >= 4 and len(packet) == packet[3] + 4:
                        # 验证ID
                        if packet[2] != servo_id:
                            if self.debug:
                                print(f"ID不匹配: 期望{servo_id}, 收到{packet[2]}")
                            return COMM_RX_CORRUPT, 0, []
                        
                        # 验证校验和
                        calculated_checksum = self._calculate_checksum(packet[2:-1])
                        if calculated_checksum != packet[-1]:
                            if self.debug:
                                print(f"校验和错误: 计算{calculated_checksum}, 收到{packet[-1]}")
                            return COMM_RX_CORRUPT, 0, []
                        
                        # 提取错误码和数据
                        error = packet[4]
                        data = packet[5:-1]
                        
                        if self.debug:
                            print(f"完整数据包: {[hex(b) for b in packet]}")
                        
                        return COMM_SUCCESS, error, data
        
        if self.debug:
            print("读取超时")
        return COMM_RX_TIMEOUT, 0, []
    def set_servo_angle(self, servo_id, angle, speed=0):
        """
        设置指定ID舵机的角度（以角度为单位）
        
        Args:
            servo_id: 舵机ID
            angle: 目标角度(0-180度)
            speed: 运行速度(0-32767)，0表示最高速度
            
        Returns:
            bool: 设置是否成功
        """
        # 将角度(0-180)转换为舵机位置值(1024-3072)
        position = int(1024 + angle * 2048 / 180)
        # 确保位置值在有效范围内
        position = max(1024, min(3072, position))
        
        # 调用set_position方法设置位置
        return self.set_position(servo_id, position, speed)
    
    def set_multiple_servo_angles(self, angles, speed=0):
        """
        批量设置多个舵机的角度（以角度为单位）
        
        Args:
            angles: 舵机角度字典 {id: angle}，角度范围为0-180度
            speed: 运行速度(0-32767)，0表示最高速度
            
        Returns:
            bool: 是否全部设置成功
        """
        # 将角度字典转换为位置值字典
        positions = {}
        for servo_id, angle in angles.items():
            # 将角度(0-180)转换为舵机位置值(1024-3072)
            position = int(1024 + angle * 2048 / 180)
            # 确保位置值在有效范围内
            position = max(1024, min(3072, position))
            positions[servo_id] = position
        
        # 调用sync_set_positions方法设置位置
        return self.sync_set_positions(positions, speed)
    
    def get_servo_angle(self, servo_id):
        """
        读取指定ID舵机的当前角度（以角度为单位）
        
        Args:
            servo_id: 舵机ID
            
        Returns:
            angle: 舵机角度(0-180度)，如果读取失败则返回None
        """
        # 读取舵机位置值
        position = self.read_position(servo_id)
        
        if position is None:
            return None
        
        # 将位置值(1024-3072)转换为角度(0-180)
        angle = (position - 1024) * 180 / 2048
        return angle
    
    def get_multiple_servo_angles(self, servo_ids):
        """
        批量读取多个舵机的当前角度（以角度为单位）
        
        Args:
            servo_ids: 舵机ID列表
            
        Returns:
            angles: 舵机角度字典 {id: angle}，读取失败的ID对应的值为None
        """
        # 读取舵机位置值
        positions = self.sync_read_positions(servo_ids)
        
        # 将位置值转换为角度
        angles = {}
        for servo_id, position in positions.items():
            if position is None:
                angles[servo_id] = None
            else:
                # 将位置值(1024-3072)转换为角度(0-180)
                angles[servo_id] = (position - 1024) * 180 / 2048
        
        return angles
    
    def read_positions(self, servo_ids):
        """
        逐个读取多个舵机的当前位置
        
        Args:
            servo_ids: 舵机ID列表
            
        Returns:
            positions: 舵机位置字典 {id: position}，读取失败的ID对应的值为None
        """
        positions = {}
        for servo_id in servo_ids:
            positions[servo_id] = self.read_position(servo_id)
        return positions    
    def read_position(self, servo_id):
        """
        读取指定ID舵机的当前角度
        
        Args:
            servo_id: 舵机ID
            
        Returns:
            position: 舵机角度(0-4095)，如果读取失败则返回None
        """
        position_length = 2
        
        # 发送读取指令
        parameters = [ADDR_PRESENT_POSITION, position_length]
        result = self._send_packet(servo_id, INST_READ, parameters)
        
        if result != COMM_SUCCESS:
            if self.debug:
                print(f"发送读取指令失败，错误码: {result}")
            return None
        
        # 读取返回数据
        result, error, data = self._read_packet(servo_id)
        
        if result != COMM_SUCCESS:
            if self.debug:
                print(f"读取舵机角度失败，错误码: {result}")
            return None
            
        if error != 0:
            if self.debug:
                print(f"舵机返回错误，错误码: {error}")
            return None
        
        # 解析位置数据 (小端序)
        if len(data) >= 2:
            position = data[0] | (data[1] << 8)
            return position
        
        return None
    
    def set_position(self, servo_id, position, speed=0):
        """
        设置指定ID舵机的角度
        
        Args:
            servo_id: 舵机ID
            position: 目标角度(0-4095)
            speed: 运行速度(0-32767)，0表示最高速度
            
        Returns:
            bool: 设置是否成功
        """
        # 确保位置值在有效范围内
        position = max(0, min(4095, position))
        
        # 无论速度是否为0，都设置速度
        # 速度为0表示最高速度，这是舵机的特性
        speed = max(0, min(32767, speed))
        speed_result = self._write_register(servo_id, ADDR_MOVING_SPEED, speed, 2)
        if not speed_result:
            return False
        
        # 添加一个小延迟，确保速度设置生效
        time.sleep(0.02)
        
        # 写入位置
        return self._write_register(servo_id, ADDR_GOAL_POSITION, position, 2)
    
    def _write_register(self, servo_id, address, value, size):
        """
        写入寄存器值
        
        Args:
            servo_id: 舵机ID
            address: 寄存器地址
            value: 要写入的值
            size: 数据大小(字节数)
            
        Returns:
            bool: 写入是否成功
        """
        parameters = [address]
        
        # 按小端序添加数据
        for i in range(size):
            parameters.append((value >> (8 * i)) & 0xFF)
        
        # 发送写入指令
        result = self._send_packet(servo_id, INST_WRITE, parameters)
        
        if result != COMM_SUCCESS:
            if self.debug:
                print(f"发送写入指令失败，错误码: {result}")
            return False
        
        # 读取返回数据
        result, error, _ = self._read_packet(servo_id)
        
        if result != COMM_SUCCESS:
            if self.debug:
                print(f"写入寄存器失败，错误码: {result}")
            return False
            
        if error != 0:
            if self.debug:
                print(f"舵机返回错误，错误码: {error}")
            return False
            
        return True
    
    def sync_read_positions(self, servo_ids):
        """
        使用同步读取指令批量读取多个舵机的当前角度
        
        Args:
            servo_ids: 舵机ID列表
            
        Returns:
            positions: 舵机角度字典 {id: position}，读取失败的ID对应的值为None
        """
        if not servo_ids:
            return {}
            
        # 检查是否支持同步读取指令
        try:
            # 构建同步读取参数
            parameters = [ADDR_PRESENT_POSITION, 2]  # 地址和长度
            parameters.extend(servo_ids)  # 添加所有舵机ID
            
            # 发送同步读取指令
            result = self._send_packet(BROADCAST_ID, INST_SYNC_READ, parameters)
            
            if result != COMM_SUCCESS:
                if self.debug:
                    print(f"发送同步读取指令失败，错误码: {result}")
                # 如果同步读取失败，回退到逐个读取
                return self.read_positions(servo_ids)
                
            # 读取每个舵机的返回数据
            positions = {}
            for servo_id in servo_ids:
                result, error, data = self._read_packet(servo_id)
                
                if result == COMM_SUCCESS and error == 0 and len(data) >= 2:
                    positions[servo_id] = data[0] | (data[1] << 8)
                else:
                    positions[servo_id] = None
                    if self.debug:
                        print(f"读取舵机 {servo_id} 角度失败")
                        
            return positions
        except Exception as e:
            if self.debug:
                print(f"同步读取异常: {e}")
            # 如果出现异常，回退到逐个读取
            return self.read_positions(servo_ids)
    
    def sync_set_positions(self, positions, speed=0):
        """
        使用同步写入指令批量设置多个舵机的角度
        
        Args:
            positions: 舵机角度字典 {id: position}
            speed: 运行速度(0-32767)，0表示最高速度
            
        Returns:
            bool: 是否全部设置成功
        """
        if not positions:
            return True
            
        # 确保速度值在有效范围内
        speed = max(0, min(32767, speed))
        
        # 先设置所有舵机的速度
        if speed >= 0:
            try:
                # 构建同步写入速度的参数
                parameters = [ADDR_MOVING_SPEED, 2]  # 地址和每个ID的数据长度
                
                for servo_id in positions.keys():
                    parameters.append(servo_id)  # 舵机ID
                    parameters.append(speed & 0xFF)  # 速度低字节
                    parameters.append((speed >> 8) & 0xFF)  # 速度高字节
                
                # 发送同步写入速度指令
                result = self._send_packet(BROADCAST_ID, INST_SYNC_WRITE, parameters)
                
                if result != COMM_SUCCESS:
                    if self.debug:
                        print(f"发送同步写入速度指令失败，错误码: {result}")
                    # 如果同步写入速度失败，回退到逐个设置
                    return all(self.set_positions(positions, speed).values())
                
                # 等待速度设置生效
                time.sleep(0.02)
            except Exception as e:
                if self.debug:
                    print(f"同步写入速度异常: {e}")
                # 如果出现异常，回退到逐个设置
                return all(self.set_positions(positions, speed).values())
        
        # 设置所有舵机的位置
        try:
            # 构建同步写入位置的参数
            parameters = [ADDR_GOAL_POSITION, 2]  # 地址和每个ID的数据长度
            
            for servo_id, position in positions.items():
                # 确保位置值在有效范围内
                position = max(0, min(4095, position))
                
                parameters.append(servo_id)  # 舵机ID
                parameters.append(position & 0xFF)  # 位置低字节
                parameters.append((position >> 8) & 0xFF)  # 位置高字节
            
            # 发送同步写入位置指令
            result = self._send_packet(BROADCAST_ID, INST_SYNC_WRITE, parameters)
            
            if result != COMM_SUCCESS:
                if self.debug:
                    print(f"发送同步写入位置指令失败，错误码: {result}")
                # 如果同步写入位置失败，回退到逐个设置
                return all(self.set_positions(positions, speed).values())
                
            return True
        except Exception as e:
            if self.debug:
                print(f"同步写入位置异常: {e}")
            # 如果出现异常，回退到逐个设置
            return all(self.set_positions(positions, speed).values())
    
    def set_positions(self, positions, speed=0):
        """
        批量设置多个舵机的角度
        
        Args:
            positions: 舵机角度字典 {id: position}
            speed: 运行速度(0-32767)，0表示最快速度
            
        Returns:
            results: 设置结果字典 {id: success}
        """
        results = {}
        for servo_id, position in positions.items():
            results[servo_id] = self.set_position(servo_id, position, speed)
        return results
    def enable_torque(self, servo_id):
        """
        启用指定舵机的扭矩
        
        Args:
            servo_id: 舵机ID
            
        Returns:
            bool: 是否成功启用扭矩
        """
        return self._write_register(servo_id, ADDR_TORQUE_ENABLE, 1, 1)
    
    def disable_torque(self, servo_id):
        """
        禁用指定舵机的扭矩
        
        Args:
            servo_id: 舵机ID
            
        Returns:
            bool: 是否成功禁用扭矩
        """
        return self._write_register(servo_id, ADDR_TORQUE_ENABLE, 0, 1)
    
    def sync_enable_torque(self, servo_ids):
        """
        批量启用多个舵机的扭矩
        
        Args:
            servo_ids: 舵机ID列表
            
        Returns:
            bool: 是否全部成功启用扭矩
        """
        if not servo_ids:
            return True
            
        try:
            # 构建同步写入扭矩使能的参数
            parameters = [ADDR_TORQUE_ENABLE, 1]  # 地址和每个ID的数据长度
            
            for servo_id in servo_ids:
                parameters.append(servo_id)  # 舵机ID
                parameters.append(1)  # 启用扭矩
            
            # 发送同步写入扭矩使能指令
            result = self._send_packet(BROADCAST_ID, INST_SYNC_WRITE, parameters)
            
            if result != COMM_SUCCESS:
                if self.debug:
                    print(f"发送同步启用扭矩指令失败，错误码: {result}")
                # 如果同步写入失败，回退到逐个设置
                return all(self.enable_torque(servo_id) for servo_id in servo_ids)
                
            return True
        except Exception as e:
            if self.debug:
                print(f"同步启用扭矩异常: {e}")
            # 如果出现异常，回退到逐个设置
            return all(self.enable_torque(servo_id) for servo_id in servo_ids)
    
    def sync_disable_torque(self, servo_ids):
        """
        批量禁用多个舵机的扭矩
        
        Args:
            servo_ids: 舵机ID列表
            
        Returns:
            bool: 是否全部成功禁用扭矩
        """
        if not servo_ids:
            return True
            
        try:
            # 构建同步写入扭矩禁用的参数
            parameters = [ADDR_TORQUE_ENABLE, 1]  # 地址和每个ID的数据长度
            
            for servo_id in servo_ids:
                parameters.append(servo_id)  # 舵机ID
                parameters.append(0)  # 禁用扭矩
            
            # 发送同步写入扭矩禁用指令
            result = self._send_packet(BROADCAST_ID, INST_SYNC_WRITE, parameters)
            
            if result != COMM_SUCCESS:
                if self.debug:
                    print(f"发送同步禁用扭矩指令失败，错误码: {result}")
                # 如果同步写入失败，回退到逐个设置
                return all(self.disable_torque(servo_id) for servo_id in servo_ids)
                
            return True
        except Exception as e:
            if self.debug:
                print(f"同步禁用扭矩异常: {e}")
            # 如果出现异常，回退到逐个设置
            return all(self.disable_torque(servo_id) for servo_id in servo_ids)

    def go_home(self, speed=0):
        """
        将所有舵机移动到home位置
        
        Home位置定义:
        - 舵机1: 90度
        - 舵机2: 0度
        - 舵机3: 180度
        - 舵机4: 0度
        - 舵机5: 90度
        - 舵机6: 90度
        面向舵机，顺时针为正方向，最左边是0度，最右边是180度
        
        Args:
            speed: 运行速度(0-32767)，0表示最高速度
            
        Returns:
            bool: 是否成功移动到home位置
        """
        # 定义home位置的角度
        home_angles = {
            1: 90,   # 舵机1: 90度
            2: 0,    # 舵机2: 0度
            3: 180,  # 舵机3: 180度
            4: 180,    # 舵机4: 0度
            5: 90,   # 舵机5: 90度
            6: 90    # 舵机6: 90度
        }
        
        # 将角度转换为舵机位置值
        home_positions = {}
        for servo_id, angle in home_angles.items():
            # 将角度(0-180)转换为舵机位置值(0-4095)
            position = int(1024 + angle * 2048 / 180)
            home_positions[servo_id] = position
        
        # 使用同步设置位置方法移动所有舵机
        result = self.sync_set_positions(home_positions, speed)
        
        if self.debug:
            if result:
                print("所有舵机已移动到home位置")
            else:
                print("移动到home位置失败")
        #self.sync_disable_torque([1,2,3,4,5,6])
        return result
   

      


# 使用示例
if __name__ == "__main__":
    # 创建舵机控制器实例
    controller = ServoControllerStandalone(port_name="COM4", baudrate=1000000, debug=False)
    
    try:
        # 读取ID为1的舵机角度
        # print("尝试读取舵机角度...")
        # position = controller.read_position(1)
        # if position is not None:
        #     print(f"舵机当前角度: {position}")
        # else:
        #     print("读取舵机角度失败")
        
        # # 设置ID为1的舵机角度为2048
        # print("尝试设置舵机角度为2048...")
        # if controller.set_position(1, 2048, speed=0):
        #     print("舵机角度设置成功")
        # else:
        #     print("舵机角度设置失败")
        
        # # 再次读取角度确认是否设置成功
        # time.sleep(0.5)  # 等待舵机移动到位
        # print("再次读取舵机角度...")
        # position = controller.read_position(1)
        # if position is not None:
        #     print(f"设置后舵机角度: {position}")
            
        # 测试批量读取功能
        # print("\n测试批量读取功能...")
        # servo_ids = [1]  # 假设有3个舵机
        # positions = controller.sync_read_positions(servo_ids)
        # for servo_id, pos in positions.items():
        #     if pos is not None:
        #         print(f"舵机 {servo_id} 当前角度: {pos}")
        #     else:
        #         print(f"读取舵机 {servo_id} 角度失败")
                
        # # 测试批量设置功能
        # print("\n测试批量设置功能...")
        # target_positions = {1: 1024}
        # if controller.sync_set_positions(target_positions, speed=0):
        #     print("批量设置舵机角度成功")
        # else:
        #     print("批量设置舵机角度失败")
            
        # # 等待舵机移动到位
        # time.sleep(1.0)
        
        # # 再次批量读取确认设置是否成功
        # print("\n确认批量设置结果...")
        # positions = controller.sync_read_positions(list(target_positions.keys()))
        # for servo_id, pos in positions.items():
        #     if pos is not None:
        #         print(f"舵机 {servo_id} 当前角度: {pos}")
        #     else:
        #         print(f"读取舵机 {servo_id} 角度失败")
        controller.go_home()
        time.sleep(2.0)
        # try:
        #         # 释放所有舵机的扭矩
        #         for servo_id in range(1, 7):
        #             controller.disable_torque(servo_id)
        #         print("所有舵机扭矩已释放")
        # except Exception as e:
        #         print(f"释放舵机扭矩时发生错误: {str(e)}")
        print("将机械臂移动到初始位置...")
        controller.go_home()
        time.sleep(2.0)
        
       
    except Exception as e:
        print(f"发生异常: {e}")
    finally:
        # 关闭控制器
        controller.close()
        print("程序结束，控制器已关闭")