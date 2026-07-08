import cv2
import numpy as np
import time
import os
from rknnlite.api import RKNNLite

# ========== 配置 ==========
RKNN_MODEL = "best_yolo.rknn"
IMG_DIR    = "images/"          # 存放待检测图片的文件夹
OUTPUT_DIR = "output/"          # 结果保存文件夹
IMG_SIZE   = 640
CONF_THRESH = 0.1
NMS_THRESH  = 0.45
# ==========================

def letterbox(img, new_shape=(640, 640)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, dw, dh

def detect_image(img, rknn):
    """对单张图片进行检测，返回绘制后的图像和耗时（毫秒）"""
    orig_h, orig_w = img.shape[:2]
    img_pre, r, dw, dh = letterbox(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_pre, cv2.COLOR_BGR2RGB)
    input_data = np.expand_dims(img_rgb, axis=0).astype(np.float16)

    t0 = time.time()
    outputs = rknn.inference(inputs=[input_data])
    t1 = time.time()
    cost_ms = (t1 - t0) * 1000

    out0 = outputs[0]
    pred = out0.transpose(0, 2, 1).reshape(-1, 8)

    scores = pred[:, 4]
    mask = scores > CONF_THRESH
    if np.sum(mask) == 0:
        return img, cost_ms   # 无检测目标，直接返回原图

    boxes = pred[mask, :4]
    scores = scores[mask]

    dets = []
    for i in range(boxes.shape[0]):
        cx, cy, w, h = boxes[i]
        x1 = (cx - w/2 - dw) / r
        y1 = (cy - h/2 - dh) / r
        x2 = (cx + w/2 - dw) / r
        y2 = (cy + h/2 - dh) / r
        x1 = max(0, min(orig_w, x1))
        y1 = max(0, min(orig_h, y1))
        x2 = max(0, min(orig_w, x2))
        y2 = max(0, min(orig_h, y2))
        dets.append([x1, y1, x2, y2, scores[i], 0])

    if len(dets) > 0:
        boxes_nms = np.array([[d[0], d[1], d[2], d[3]] for d in dets])
        scores_nms = np.array([d[4] for d in dets])
        idx = cv2.dnn.NMSBoxes(boxes_nms.tolist(), scores_nms.tolist(), CONF_THRESH, NMS_THRESH)
        if len(idx) > 0:
            idx = idx.flatten()
            for i in idx:
                x1, y1, x2, y2, score, cid = dets[i]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(img, f"vehicle:{score:.2f}", (int(x1), int(y1)-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img, cost_ms

if __name__ == "__main__":
    # 创建输出文件夹
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取所有图片文件（支持常见格式）
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    img_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(img_exts)]
    if not img_files:
        print(f"在 {IMG_DIR} 中未找到图片文件")
        exit(-1)

    # 初始化 RKNN（只一次）
    rknn = RKNNLite()
    ret = rknn.load_rknn(RKNN_MODEL)
    if ret != 0:
        print("加载 RKNN 模型失败")
        exit(-1)
    ret = rknn.init_runtime()
    if ret != 0:
        print("初始化 runtime 失败")
        rknn.release()
        exit(-1)

    total_time = 0
    print(f"开始批量处理 {len(img_files)} 张图片...")
    for idx, fname in enumerate(img_files, 1):
        img_path = os.path.join(IMG_DIR, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"跳过无法读取的图片: {fname}")
            continue

        result_img, cost_ms = detect_image(img, rknn)
        total_time += cost_ms

        # 保存结果
        out_path = os.path.join(OUTPUT_DIR, f"result_{fname}")
        cv2.imwrite(out_path, result_img)
        print(f"[{idx}/{len(img_files)}] {fname} 检测完成，耗时 {cost_ms:.2f} ms")

    avg_ms = total_time / len(img_files)
    fps = 1000 / avg_ms if avg_ms > 0 else 0
    print(f"\n平均单张耗时：{avg_ms:.2f} ms")
    print(f"平均 FPS：{fps:.2f}")
    print(f"所有结果已保存至 {OUTPUT_DIR}")

    rknn.release()
