import cv2
import numpy as np
import os
import glob

print(1)

# 标定板设置
square_size = 20.0      # 正方形的大小（可以根据实际情况修改）
pattern_size = (8, 6)  # 标定板上角点的数量，如8x6格

# 准备对象点，如(0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp *= square_size

# 数组存储对象点和图像点
objpoints = [] # 真实世界中的点
imgpoints = [] # 图像中的点

# 读取指定文件夹下的所有图像文件
images = glob.glob('D:/ranging coding/calibration images/calibrition2/*.jpg')  # 指定文件夹和文件类型

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 找到棋盘角点
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

    # 如果找到足够的角点，添加对象点，图像点
    if ret:
        objpoints.append(objp)
        imgpoints.append(corners)

        # 可以选择显示角点
        cv2.drawChessboardCorners(img, pattern_size, corners, ret)
        cv2.imwrite(f'corners_{fname.replace("/", os.sep).split(os.sep)[-1]}', img)

cv2.destroyAllWindows()

# 标定
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

# 保存标定结果
calibration_file = "D:/ranging coding/calibration images/results/calibration_parameters2.txt"
with open(calibration_file, 'w') as f:
    f.write(f"Camera matrix:\n{mtx}\n")
    f.write(f"Distortion coefficients:\n{dist}\n")
    f.write(f"Rotation Vectors:\n{rvecs}\n")
    f.write(f"Translation Vectors:\n{tvecs}\n")

#print("标定参数已保存到:", calibration_file)
print("D:/ranging coding/calibration images/results", calibration_file)