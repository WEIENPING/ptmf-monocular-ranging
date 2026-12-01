import cv2
import numpy as np
import math
import matplotlib.pyplot as plt
import os

# 相机参数
f_x = 2762.40928 * 0.002215  # 相机的焦距，x方向
f_y = 2767.62186 * 0.002215  # 相机的焦距，y方向
#f_x = 2762.40928 * 0.002215  # 相机的焦距，x方向
#f_y = 2767.62186 * 0.002215  # 相机的焦距，y方向

# 视场参数 像素1376*770  2560*1440
v_center_y = 423
v_center_x = 621.5
x_pix = 0.002215
y_pix = 0.002215

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

def calculate_distance(camera_height, alpha_degree, point):
    v_x = point.x
    v_y = point.y

    alpha_radians = math.radians(alpha_degree)
    gamma_radians = math.atan(( v_y - v_center_y ) * y_pix / f_y)
    #beta_radians = alpha_radians - gamma_radians
    beta_radians = alpha_radians + gamma_radians
    O3_P = camera_height / math.tan(beta_radians)
    O2_P1 = math.sqrt((( v_y - v_center_y ) * y_pix) ** 2 + f_y ** 2)
    O2_P = camera_height / math.sin( alpha_radians + math.atan((( v_y - v_center_y ) * y_pix) / f_y ))
    P1_Q1 = (v_x - v_center_x) * x_pix
    P_Q = O2_P * P1_Q1 / O2_P1
    O3_Q = math.sqrt((O3_P ** 2) + (P_Q ** 2)) / 1000
    return P_Q, O3_Q

# 加载视频和模板
cap = cv2.VideoCapture('D:\\video.mp4')
template = cv2.imread('D:\\template.png', 0)

if template is None:
    raise FileNotFoundError(f"Template image not found. Please check the file path: {os.path.abspath('template.png')}")

h, w = template.shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 设置视频编码格式
out = cv2.VideoWriter('D:\\ranging coding\\video output\\output_video2.mp4', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

distances = []
frame_times = []
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gray_frame, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    top_left = max_loc
    bottom_right = (top_left[0] + w, top_left[1] + h)
    
    camera_height = 25900  # 相机高度
    # b=0.35 r=1.05还是r=2.29   ###a=0.7可实验
    angle_degrees = -0.8  # 视角角度
    point = Point(top_left[0] + w // 2, top_left[1] + h // 2)
    _, distance = calculate_distance(camera_height, angle_degrees, point)
    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
    text_position = (bottom_right[0] + 10, top_left[1] + 30)
    cv2.putText(frame, f'Distance: {distance:.2f} m', text_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    out.write(frame)
    frame_time = frame_idx / 30  # 假设视频帧率为30fps
    distances.append(distance)
    frame_times.append(frame_time)
    
    frame_idx += 1

cap.release()
out.release()

# 保存时间和距离到TXT文件
with open('D:\\ranging coding\\video distance output\\distance_time_data_original.txt', 'w') as file:
    for time, dist in zip(frame_times, distances):
        file.write(f"{time:.2f}, {dist:.2f}\n")

# 绘制距离随时间变化的图
plt.plot(frame_times, distances)
plt.xlabel('Time (seconds)')
plt.ylabel('Distance (meters)')
plt.title('Distance vs Time')
plt.show()

print("Video processing completed and saved as 'D:\\ranging coding\\video output\\output_video2.mp4'.")
print("Distance and time data saved as 'D:\\ranging coding\\video distance output\\distance_time_data_original.txt'.")