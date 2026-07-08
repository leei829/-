from ultralytics import YOLO

# Load trained weight
model = YOLO("train_3_best.pt")

# Export ONNX compatible with RKNN-Toolkit2
model.export(
    format="onnx",
    imgsz=640,
    opset=17,
    simplify=True,
    dynamic=False,
    device="cpu",
    half=False,       # 新增：导出FP32，不要FP16，防止量化精度丢失
    nms=False         # 新增：关闭模型内置NMS，后处理在代码手动写
)
