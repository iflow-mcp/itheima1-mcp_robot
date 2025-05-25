import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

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
    将舵机角度映射回机械臂角度
    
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

def update_target(x, y):
    """更新目标位置并重新绘制机械臂"""
    global target_x, target_y, theta1_text, theta2_text, theta3_text, end_pos_text
    
    # 清除之前的文本
    for text in [theta1_text, theta2_text, theta3_text]:
        if text is not None and text in ax.texts:
            text.remove()
    
    # 清除末端坐标文本
    if end_pos_text is not None and end_pos_text in ax.texts:
        end_pos_text.remove()
    
    # 先尝试计算新位置
    try:
        theta1, theta2, theta3 = inverse_kinematics(x, y)
            
        # 如果可达，更新目标位置
        target_x, target_y = x, y
        xs, ys = forward_kinematics(theta1, theta2, theta3)
        line.set_data(xs, ys)
        
        # 计算舵机角度（只映射theta2和theta3）
        servo2_angle = map_angle_to_servo(theta2)
        servo3_angle = map_angle_to_servo(theta3)
        
        # 在关节位置添加角度文本
        theta1_text = ax.text(xs[1]/2, ys[1]/2, f"θ1: {np.degrees(theta1):.1f}°", 
                            ha='center', va='center', color='blue')
        theta2_text = ax.text((xs[1]+xs[2])/2, (ys[1]+ys[2])/2, 
                            f"θ2: {np.degrees(theta2):.1f}° (舵机: {servo2_angle:.1f}°)", 
                            ha='center', va='center', color='green')
        theta3_text = ax.text((xs[2]+xs[3])/2, (ys[2]+ys[3])/2, 
                            f"θ3: {np.degrees(theta3):.1f}° (舵机: {servo3_angle:.1f}°)", 
                            ha='center', va='center', color='red')
        
        # 添加末端坐标文本
        end_x, end_y = get_end_position(theta1, theta2, theta3)
        end_pos_text = ax.text(xs[3], ys[3] + 0.3, f"末端: ({end_x:.2f}, {end_y:.2f})", 
                             ha='center', va='center', color='black', 
                             bbox=dict(facecolor='white', alpha=0.7))
        
        ax.set_title(f"目标位置: ({target_x:.2f}, {target_y:.2f})")
        fig.canvas.draw()
    except ValueError as e:
        # 不可达时，保持当前位置，只更新标题
        ax.set_title(f"目标位置不可达: ({x:.2f}, {y:.2f})\n当前保持在: ({target_x:.2f}, {target_y:.2f})\n原因: {str(e)}")
        fig.canvas.draw()

def forward_kinematics(theta1, theta2, theta3):
    """
    根据关节角计算每个连杆末端位置，用于绘图
    """
    # 第一个关节末端坐标
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)
    # 第二个关节末端坐标
    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)
    # 末端执行器位置
    x3 = x2 + L3 * np.cos(theta1 + theta2 + theta3)
    y3 = y2 + L3 * np.sin(theta1 + theta2 + theta3)
    
    return (0, x1, x2, x3), (0, y1, y2, y3)

# 新增函数：计算末端坐标
def get_end_position(theta1, theta2, theta3):
    """
    根据关节角计算末端执行器的位置
    
    参数:
        theta1, theta2, theta3: 各连杆与水平的角度（弧度）
        
    返回:
        (x, y): 末端执行器的坐标
    """
    # 第一个关节末端坐标
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)
    # 第二个关节末端坐标
    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)
    # 末端执行器位置
    x3 = x2 + L3 * np.cos(theta1 + theta2 + theta3)
    y3 = y2 + L3 * np.sin(theta1 + theta2 + theta3)
    
    return x3, y3
def inverse_kinematics(x, y):
    """
    输入：
      x, y: 末端位置
    输出：
      theta1, theta2, theta3: 各连杆角度（弧度）
    """
    # 计算到末端的距离 d
    d = np.hypot(x, y)
    
    # 判断是否可达（考虑所有连杆长度）
    if d > (L1 + L2 + L3) or d < max(0, abs(L1 - L2) - L3):
        raise ValueError("目标点不可达")
    
    # 计算theta2（考虑所有连杆）
    cos_theta2 = (x**2 + y**2 - L1**2 - L2**2 - L3**2 - 2*L1*L3) / (2 * L1 * L2)
    theta2 = np.arccos(np.clip(cos_theta2, -1.0, 1.0))
    
    # 计算theta1
    theta1 = np.arctan2(y, x) - np.arctan2(L2*np.sin(theta2), 
                                         L1 + L2*np.cos(theta2))
    
    # 自动计算theta3使末端到达目标位置
    theta3 = np.arctan2(y - L1*np.sin(theta1) - L2*np.sin(theta1+theta2),
                       x - L1*np.cos(theta1) - L2*np.cos(theta1+theta2)) - (theta1 + theta2)
    
    # 将角度限制在指定范围内
    min_theta1 = 0
    max_theta1 = np.pi  # 180度
    min_theta2 = -np.pi/2  # -90度
    max_theta2 = np.pi/2   # 90度
    min_theta3 = -np.pi/2  # -90度
    max_theta3 = np.pi/2   # 90度
    
    # 检查角度是否在范围内
    if not (min_theta1 <= theta1 <= max_theta1 and 
            min_theta2 <= theta2 <= max_theta2 and 
            min_theta3 <= theta3 <= max_theta3):
        raise ValueError(f"关节角度超出限制范围: θ1={np.degrees(theta1):.1f}°, θ2={np.degrees(theta2):.1f}°, θ3={np.degrees(theta3):.1f}°")
    
    return theta1, theta2, theta3

# 创建图形窗口
# 修改图形窗口范围和可达空间显示
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.set_xlim(-50, 50)  # 从-5,5改为-50,50
ax.set_ylim(-50, 50)  # 从-5,5改为-50,50
ax.grid(True)

# 修改初始目标位置为适合新尺寸的值
target_x, target_y = 20.0, 30.0  # 从2.0,3.0改为20.0,30.0

# 修改按钮步长
def x_plus(event):
    update_target(target_x + 1.0, target_y)  # 从0.1改为1.0

def x_minus(event):
    update_target(target_x - 1.0, target_y)  # 从0.1改为1.0

def y_plus(event):
    update_target(target_x, target_y + 1.0)  # 从0.1改为1.0

def y_minus(event):
    update_target(target_x, target_y - 1.0)  # 从0.1改为1.0

# 绘制可达空间
def draw_workspace():
    """绘制机械臂可达空间"""
    theta = np.linspace(0, 2*np.pi, 100)
    # 最大可达半径
    r_max = L1 + L2 + L3
    # 最小可达半径
    r_min = max(0, abs(L1 - L2) - L3)
    ax.plot(r_max * np.cos(theta), r_max * np.sin(theta), 'r--', alpha=0.3)
    ax.plot(r_min * np.cos(theta), r_min * np.sin(theta), 'r--', alpha=0.3)

draw_workspace()

# 绘制机械臂的初始状态
line, = ax.plot([], [], 'o-', lw=4, markersize=8)

# 目标位置初始值
# 在文件开头添加中文显示支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


# 修改初始目标位置为可达且满足角度约束的位置
target_x, target_y = get_end_position(np.deg2rad(35.1),
map_servo_to_angle(26.9),
map_servo_to_angle(121.6))  # 更靠近基座的位置，确保角度在-90°到90°之间
phi_fixed = 0

# 创建按钮
ax_x_plus = plt.axes([0.7, 0.05, 0.1, 0.075])
ax_x_minus = plt.axes([0.5, 0.05, 0.1, 0.075])
ax_y_plus = plt.axes([0.7, 0.15, 0.1, 0.075])
ax_y_minus = plt.axes([0.5, 0.15, 0.1, 0.075])

btn_x_plus = Button(ax_x_plus, 'X+')
btn_x_minus = Button(ax_x_minus, 'X-')
btn_y_plus = Button(ax_y_plus, 'Y+')
btn_y_minus = Button(ax_y_minus, 'Y-')


def update_target(x, y):
    """更新目标位置并重新绘制机械臂"""
    global target_x, target_y, theta1_text, theta2_text, theta3_text, end_pos_text
    
    # 清除之前的文本
    for text in [theta1_text, theta2_text, theta3_text]:
        if text is not None and text in ax.texts:
            text.remove()
    
    # 清除末端坐标文本
    if end_pos_text is not None and end_pos_text in ax.texts:
        end_pos_text.remove()
    
    # 先尝试计算新位置
    try:
        theta1, theta2, theta3 = inverse_kinematics(x, y)
            
        # 如果可达，更新目标位置
        target_x, target_y = x, y
        xs, ys = forward_kinematics(theta1, theta2, theta3)
        line.set_data(xs, ys)
        
        # 计算舵机角度（只映射theta2和theta3）
        servo2_angle = map_angle_to_servo(theta2)
        servo3_angle = map_angle_to_servo(theta3)
        
        # 在关节位置添加角度文本
        theta1_text = ax.text(xs[1]/2, ys[1]/2, f"θ1: {np.degrees(theta1):.1f}°", 
                            ha='center', va='center', color='blue')
        theta2_text = ax.text((xs[1]+xs[2])/2, (ys[1]+ys[2])/2, 
                            f"θ2: {np.degrees(theta2):.1f}° (舵机: {servo2_angle:.1f}°)", 
                            ha='center', va='center', color='green')
        theta3_text = ax.text((xs[2]+xs[3])/2, (ys[2]+ys[3])/2, 
                            f"θ3: {np.degrees(theta3):.1f}° (舵机: {servo3_angle:.1f}°)", 
                            ha='center', va='center', color='red')
        
        # 添加末端坐标文本
        end_x, end_y = get_end_position(theta1, theta2, theta3)
        end_pos_text = ax.text(xs[3], ys[3] + 0.3, f"末端: ({end_x:.2f}, {end_y:.2f})", 
                             ha='center', va='center', color='black', 
                             bbox=dict(facecolor='white', alpha=0.7))
        
        ax.set_title(f"目标位置: ({target_x:.2f}, {target_y:.2f})")
        fig.canvas.draw()
    except ValueError as e:
        # 不可达时，保持当前位置，只更新标题
        ax.set_title(f"目标位置不可达: ({x:.2f}, {y:.2f})\n当前保持在: ({target_x:.2f}, {target_y:.2f})\n原因: {str(e)}")
        fig.canvas.draw()

# 在初始化部分添加文本对象变量
theta1_text, theta2_text, theta3_text, end_pos_text = None, None, None, None

# 按钮回调函数
def x_plus(event):
    update_target(target_x + 0.1, target_y)

def x_minus(event):
    update_target(target_x - 0.1, target_y)

def y_plus(event):
    update_target(target_x, target_y + 0.1)

def y_minus(event):
    update_target(target_x, target_y - 0.1)

# 绑定按钮事件
btn_x_plus.on_clicked(x_plus)
btn_x_minus.on_clicked(x_minus)
btn_y_plus.on_clicked(y_plus)
btn_y_minus.on_clicked(y_minus)

# 初始绘制
update_target(target_x, target_y)

plt.show()
