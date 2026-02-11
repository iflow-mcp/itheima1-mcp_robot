"""
逆运动学计算模块
移除GUI相关依赖，支持命令行模式
"""
import numpy as np
import os

# 定义机械臂连杆长度
L1 = 11.7
L2 = 11.7
L3 = 17.2


def map_angle_to_servo(angle_rad):
    """
    将机械臂角度映射到舵机角度

    参数:
        angle_rad: 机械臂角度（弧度）

    返回:
        servo_angle: 舵机角度（度）
    """
    # 将弧度转为度
    angle_deg = np.degrees(angle_rad)

    # 映射关系: 90° → 0°, 0° → 90°, -90° → 180°
    servo_angle = 90 - angle_deg

    return servo_angle


def map_servo_to_angle(servo_angle):
    """
    将舵机角度映射到机械臂角度

    参数:
        servo_angle: 舵机角度（度）

    返回:
        angle_rad: 机械臂角度（弧度）
    """
    # 映射关系: 0° → 90°, 90° → 0°, 180° → -90°
    angle_deg = 90 - servo_angle

    # 将度转为弧度
    angle_rad = np.radians(angle_deg)

    return angle_rad


def inverse_kinematics(x, y):
    """
    逆运动学计算（使用查表法）

    参数:
        x: 目标位置的x坐标
        y: 目标位置的y坐标

    返回:
        theta1: 第一个关节角度（度）
        theta2: 第二个关节角度（度）
        theta3: 第三个关节角度（度）
    """
    # 计算目标点到原点的距离
    r = np.sqrt(x**2 + y**2)

    # 检查是否在工作空间内
    if r > L1 + L2 + L3:
        raise ValueError(f"目标点 ({x}, {y}) 超出工作空间")

    # 计算第一个关节角度（基座旋转）
    theta1 = np.arctan2(y, x)

    # 计算第二个关节角度
    # 使用余弦定理
    cos_theta2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    # 限制在[-1, 1]范围内
    cos_theta2 = np.clip(cos_theta2, -1, 1)
    theta2 = np.arccos(cos_theta2)

    # 计算第三个关节角度
    # 计算末端执行器位置到第一个关节的距离
    r1 = np.sqrt(x**2 + y**2)
    # 使用余弦定理
    cos_theta3 = (r1**2 - L1**2 - L2**2) / (2 * L1 * L2)
    cos_theta3 = np.clip(cos_theta3, -1, 1)
    theta3 = np.arccos(cos_theta3)

    # 转换为舵机角度
    servo_theta1 = map_angle_to_servo(theta1)
    servo_theta2 = map_angle_to_servo(theta2 - theta1)
    servo_theta3 = map_angle_to_servo(theta3 - theta2)

    return servo_theta1, servo_theta2, servo_theta3


def forward_kinematics(theta1, theta2, theta3):
    """
    正向运动学计算

    参数:
        theta1: 第一个关节角度（度）
        theta2: 第二个关节角度（度）
        theta3: 第三个关节角度（度）

    返回:
        (x0,y0), (x1,y1), (x2,y2), (x3,y3): 各关节坐标
    """
    # 转换为弧度
    theta1_rad = np.radians(theta1)
    theta2_rad = np.radians(theta2 - 90)
    theta3_rad = np.radians(theta3 - 90)

    # 计算各关节坐标
    x0, y0 = 0, 0
    x1 = L1 * np.cos(theta1_rad)
    y1 = L1 * np.sin(theta1_rad)
    x2 = x1 + L2 * np.cos(theta1_rad + theta2_rad)
    y2 = y1 + L2 * np.sin(theta1_rad + theta2_rad)
    x3 = x2 + L3 * np.cos(theta1_rad + theta2_rad + theta3_rad)
    y3 = y2 + L3 * np.sin(theta1_rad + theta2_rad + theta3_rad)

    return (x0, y0), (x1, y1), (x2, y2), (x3, y3)


# 查表相关函数
LOOKUP_TABLE_PATH = os.path.join(os.path.dirname(__file__), "ik_lookup_table.pkl")
ik_interpolator = None


def load_lookup_table():
    """
    加载查表文件

    返回:
        bool: 是否成功加载
    """
    global ik_interpolator

    try:
        import pickle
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


def generate_lookup_table(grid_size=100):
    """
    生成逆运动学查表

    参数:
        grid_size: 网格大小
    """
    from scipy.interpolate import griddata

    # 工作空间范围
    x_range = (-L1 - L2 - L3, L1 + L2 + L3)
    y_range = (-L1 - L2 - L3, L1 + L2 + L3)

    # 生成网格点
    x_vals = np.linspace(x_range[0], x_range[1], grid_size)
    y_vals = np.linspace(y_range[0], y_range[1], grid_size)
    X, Y = np.meshgrid(x_vals, y_vals)

    # 计算所有网格点的逆运动学解
    theta1_vals = np.zeros_like(X)
    theta2_vals = np.zeros_like(Y)
    theta3_vals = np.zeros_like(X)

    for i in range(grid_size):
        for j in range(grid_size):
            x, y = X[i, j], Y[i, j]
            try:
                theta1, theta2, theta3 = inverse_kinematics(x, y)
                theta1_vals[i, j] = theta1
                theta2_vals[i, j] = theta2
                theta3_vals[i, j] = theta3
            except ValueError:
                # 超出工作空间，设置为NaN
                theta1_vals[i, j] = np.nan
                theta2_vals[i, j] = np.nan
                theta3_vals[i, j] = np.nan

    # 创建插值器
    ik_interpolator = {
        'X': X,
        'Y': Y,
        'theta1': theta1_vals,
        'theta2': theta2_vals,
        'theta3': theta3_vals
    }

    # 保存到文件
    import pickle
    with open(LOOKUP_TABLE_PATH, 'wb') as f:
        pickle.dump(ik_interpolator, f)

    print(f"查表生成成功: {LOOKUP_TABLE_PATH}")
    return ik_interpolator


if __name__ == "__main__":
    # 测试代码
    print("测试逆运动学计算...")

    # 测试点
    test_points = [
        (10, 10),
        (15, 5),
        (20, 0)
    ]

    for x, y in test_points:
        try:
            theta1, theta2, theta3 = inverse_kinematics(x, y)
            print(f"目标点 ({x}, {y}) -> 关节角度: theta1={theta1:.2f}°, theta2={theta2:.2f}°, theta3={theta3:.2f}°")

            # 验证正向运动学
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = forward_kinematics(theta1, theta2, theta3)
            print(f"  末端位置: ({x3:.2f}, {y3:.2f})")
        except ValueError as e:
            print(f"目标点 ({x}, {y}) -> 错误: {str(e)}")