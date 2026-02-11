#!/usr/bin/env python
# -*- coding: utf-8 -*-
# pylint: disable=no-member,possibly-unused-variable,attribute-defined-outside-init
import serial
import time
import numpy as np
import pickle
import os

# 连杆长度
L1 = 11.7
L2 = 11.7
L3 = 17.2

# 查表文件路径
LOOKUP_TABLE_PATH = os.path.join(os.path.dirname(__file__), "ik_lookup_table.pkl")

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
def load_lookup_table():
    """
    加载逆运动学查表

    Returns:
        bool: 是否成功加载
    """
    global ik_interpolator

    try:
        with open(LOOKUP_TABLE_PATH, 'rb') as f:
            ik_interpolator = pickle.load(f)
        print(f"查表加载成功: {LOOKUP_TABLE_PATH}")
        return True
    except FileNotFoundError:
        print(f"查表文件不存在，将使用解析法: {LOOKUP_TABLE_PATH}")
        return False
    except Exception as e:
        print(f"查表加载失败，将使用解析法: {str(e)}")
        return False


def inverse_kinematics(x, y):
    """
    逆运动学计算（带查表支持）

    Args:
        x: 目标x坐标
        y: 目标y坐标

    Returns:
        theta1, theta2, theta3: 三个关节的角度（度）
    """
    global ik_interpolator

    # 尝试使用查表
    if ik_interpolator is not None:
        try:
            from scipy.interpolate import RegularGridInterpolator

            if isinstance(ik_interpolator, dict):
                # 使用查表插值
                interp1 = RegularGridInterpolator(
                    (ik_interpolator['Y'][:, 0], ik_interpolator['X'][0, :]),
                    ik_interpolator['theta1'],
                    bounds_error=False,
                    fill_value=None
                )
                interp2 = RegularGridInterpolator(
                    (ik_interpolator['Y'][:, 0], ik_interpolator['X'][0, :]),
                    ik_interpolator['theta2'],
                    bounds_error=False,
                    fill_value=None
                )
                interp3 = RegularGridInterpolator(
                    (ik_interpolator['Y'][:, 0], ik_interpolator['X'][0, :]),
                    ik_interpolator['theta3'],
                    bounds_error=False,
                    fill_value=None
                )

                theta1 = float(interp1((y, x)))
                theta2 = float(interp2((y, x)))
                theta3 = float(interp3((y, x)))

                return theta1, theta2, theta3
        except Exception as e:
            print(f"查表插值失败，使用解析法: {str(e)}")

    # 使用解析法（余弦定理）
    r = np.sqrt(x**2 + y**2)

    # 检查是否在工作空间内
    max_reach = L1 + L2 + L3
    if r > max_reach:
        # 限制在最大工作空间内
        scale = max_reach / r
        x *= scale
        y *= scale
        r = max_reach

    # 计算第一个关节角度
    theta1 = np.degrees(np.arctan2(y, x))
    if theta1 < 0:
        theta1 += 360

    # 计算第二个关节角度（余弦定理）
    cos_theta2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    cos_theta2 = np.clip(cos_theta2, -1, 1)
    theta2 = np.degrees(np.arccos(cos_theta2))

    # 计算第三个关节角度
    # 末端执行器到第一个关节的距离
    r1 = r
    cos_theta3 = (r1**2 - L1**2 - L2**2) / (2 * L1 * L2)
    cos_theta3 = np.clip(cos_theta3, -1, 1)
    theta3 = np.degrees(np.arccos(cos_theta3))

    # 调整角度范围到[0, 180]
    theta2 = np.clip(theta2, 0, 180)
    theta3 = np.clip(theta3, 0, 180)

    return theta1, theta2, theta3


# SCServo通信协议相关常量
SCS_SERVO_ID1 = 1
SCS_SERVO_ID2 = 2
SCS_SERVO_ID3 = 3
SCS_SERVO_ID4 = 4
SCS_SERVO_ID5 = 5
SCS_SERVO_ID6 = 6

# 协议相关常量
SCS_HEADER = 0xFD
SCS_CMD_WRITE = 0x03
SCS_CMD_READ = 0x02

# 寄存器地址
ADDR_TORQUE_ENABLE = 40  # 扭矩使能地址
ADDR_GOAL_POSITION = 42  # 目标位置地址
ADDR_PRESENT_POSITION = 58  # 当前位置地址
ADDR_MOVING_SPEED = 44  # 运动速度地址
ADDR_TORQUE_LIMIT = 46  # 扭矩限制地址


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
            data: 数据列表（不包括校验和）

        Returns:
            校验和
        """
        checksum = 0
        for byte in data:
            checksum ^= byte
        return checksum

    def _read_response(self, length):
        """
        读取响应数据

        Args:
            length: 读取长度

        Returns:
            响应数据列表，失败返回None
        """
        try:
            response = self.serial_port.read(length)
            if len(response) != length:
                return None
            return list(response)
        except Exception as e:
            if self.debug:
                print(f"读取响应失败: {e}")
            return None

    def write_byte(self, servo_id, address, value):
        """
        写入单字节数据

        Args:
            servo_id: 舵机ID
            address: 寄存器地址
            value: 数据值

        Returns:
            bool: 是否成功
        """
        if not self.is_open:
            return False

        data = [SCS_HEADER, SCS_HEADER, servo_id, 0x04, SCS_CMD_WRITE, address, value]
        checksum = self._calculate_checksum(data[2:])
        data.append(checksum)

        try:
            self.serial_port.write(bytes(data))
            return True
        except Exception as e:
            if self.debug:
                print(f"写入数据失败: {e}")
            return False

    def read_byte(self, servo_id, address):
        """
        读取单字节数据

        Args:
            servo_id: 舵机ID
            address: 寄存器地址

        Returns:
            数据值，失败返回None
        """
        if not self.is_open:
            return None

        data = [SCS_HEADER, SCS_HEADER, servo_id, 0x04, SCS_CMD_READ, address, 0x01]
        checksum = self._calculate_checksum(data[2:])
        data.append(checksum)

        try:
            self.serial_port.write(bytes(data))
            response = self._read_response(6)
            if response and response[0] == 0xFD and response[1] == 0xFD:
                return response[5]
            return None
        except Exception as e:
            if self.debug:
                print(f"读取数据失败: {e}")
            return None

    def enable_torque(self, servo_id):
        """
        启用舵机扭矩

        Args:
            servo_id: 舵机ID

        Returns:
            bool: 是否成功
        """
        return self.write_byte(servo_id, ADDR_TORQUE_ENABLE, 1)

    def disable_torque(self, servo_id):
        """
        禁用舵机扭矩

        Args:
            servo_id: 舵机ID

        Returns:
            bool: 是否成功
        """
        return self.write_byte(servo_id, ADDR_TORQUE_ENABLE, 0)

    def set_servo_angle(self, servo_id, angle):
        """
        设置舵机角度

        Args:
            servo_id: 舵机ID
            angle: 角度（0-180度）

        Returns:
            bool: 是否成功
        """
        if not self.is_open:
            return False

        # 限制角度范围
        angle = max(0, min(180, angle))

        # 转换为舵机位置值（0-1000对应0-180度）
        position = int(angle * 1000 / 180)

        # 分高低字节
        pos_low = position & 0xFF
        pos_high = (position >> 8) & 0xFF

        data = [SCS_HEADER, SCS_HEADER, servo_id, 0x05, SCS_CMD_WRITE,
                ADDR_GOAL_POSITION, pos_low, pos_high]
        checksum = self._calculate_checksum(data[2:])
        data.append(checksum)

        try:
            self.serial_port.write(bytes(data))
            if self.debug:
                print(f"舵机 {servo_id} 角度设置为 {angle} 度")
            return True
        except Exception as e:
            if self.debug:
                print(f"设置角度失败: {e}")
            return False

    def get_servo_angle(self, servo_id):
        """
        获取舵机当前角度

        Args:
            servo_id: 舵机ID

        Returns:
            角度值，失败返回None
        """
        if not self.is_open:
            return None

        # 读取位置低字节
        pos_low = self.read_byte(servo_id, ADDR_PRESENT_POSITION)
        if pos_low is None:
            return None

        # 读取位置高字节
        pos_high = self.read_byte(servo_id, ADDR_PRESENT_POSITION + 1)
        if pos_high is None:
            return None

        # 组合位置值
        position = pos_low | (pos_high << 8)

        # 转换为角度
        angle = position * 180 / 1000

        return angle

    def sync_enable_torque(self, servo_ids):
        """
        同步启用多个舵机的扭矩

        Args:
            servo_ids: 舵机ID列表

        Returns:
            bool: 是否全部成功
        """
        success = True
        for servo_id in servo_ids:
            if not self.enable_torque(servo_id):
                success = False
        return success

    def sync_disable_torque(self, servo_ids):
        """
        同步禁用多个舵机的扭矩

        Args:
            servo_ids: 舵机ID列表

        Returns:
            bool: 是否全部成功
        """
        success = True
        for servo_id in servo_ids:
            if not self.disable_torque(servo_id):
                success = False
        return success

    def sync_set_multiple_servo_angles(self, angles):
        """
        同步设置多个舵机的角度

        Args:
            angles: 舵机ID到角度的映射 {servo_id: angle}

        Returns:
            bool: 是否全部成功
        """
        success = True
        for servo_id, angle in angles.items():
            if not self.set_servo_angle(servo_id, angle):
                success = False
        return success

    def sync_get_multiple_servo_angles(self, servo_ids):
        """
        同步获取多个舵机的角度

        Args:
            servo_ids: 舵机ID列表

        Returns:
            舵机ID到角度的映射 {servo_id: angle}
        """
        angles = {}
        for servo_id in servo_ids:
            angle = self.get_servo_angle(servo_id)
            angles[servo_id] = angle
        return angles

    def go_home(self):
        """
        所有舵机回到初始位置（90度）

        Returns:
            bool: 是否成功
        """
        for servo_id in range(1, 7):
            if not self.set_servo_angle(servo_id, 90):
                return False
        return True

    def set_multiple_servo_angles(self, angles):
        """
        设置多个舵机的角度

        Args:
            angles: 舵机ID到角度的映射 {servo_id: angle}

        Returns:
            bool: 是否全部成功
        """
        return self.sync_set_multiple_servo_angles(angles)

    def get_multiple_servo_angles(self, servo_ids):
        """
        获取多个舵机的角度

        Args:
            servo_ids: 舵机ID列表

        Returns:
            舵机ID到角度的映射 {servo_id: angle}
        """
        return self.sync_get_multiple_servo_angles(servo_ids)


if __name__ == "__main__":
    # 测试代码
    print("舵机控制器测试")
    print("注意: 需要连接真实硬件才能运行此测试")

    # 测试正向运动学
    print("\n测试正向运动学:")
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = forward_kinematics(90, 90, 90)
    print(f"关节坐标: ({x0}, {y0}), ({x1}, {y1}), ({x2}, {y2}), ({x3}, {y3})")

    # 测试逆运动学
    print("\n测试逆运动学:")
    theta1, theta2, theta3 = inverse_kinematics(15, 10)
    print(f"目标位置 (15, 10) 的关节角度: {theta1:.2f}°, {theta2:.2f}°, {theta3:.2f}°")