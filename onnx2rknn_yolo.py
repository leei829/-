from rknn.api import RKNN

# ========== 配置区 ==========
ONNX_MODEL = "best.onnx"
RKNN_OUT = "best_yolo.rknn"
TARGET_CHIP = "rk3588"  # 改成你的开发板芯片 rk3568 / rk3588
IMG_SIZE = 640
# YOLO输入归一化参数
MEAN = [[0, 0, 0]]
STD = [[255.0, 255.0, 255.0]]
CALIB_TXT = "./calib.txt"
# ==========================

rknn = RKNN(verbose=True)

# 【关键】先配置芯片与归一化，再加载ONNX
print("配置RKNN参数")
rknn.config(
    target_platform=TARGET_CHIP,
    mean_values=MEAN,
    std_values=STD
)

# 再加载ONNX模型
print("加载ONNX模型")
ret = rknn.load_onnx(model=ONNX_MODEL)
if ret != 0:
    print("加载onnx失败")
    rknn.release()
    exit(-1)

# 构建模型
print("开始构建模型")
# 无校准文件测试：do_quantization=False，删掉dataset=CALIB_TXT
ret = rknn.build(do_quantization=False)
if ret != 0:
    print("模型构建失败")
    rknn.release()
    exit(-1)

# 导出rknn
ret = rknn.export_rknn(RKNN_OUT)
if ret == 0:
    print(f"转换成功！输出文件：{RKNN_OUT}")
else:
    print("导出rknn失败")

rknn.release()
