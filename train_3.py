#train3，根据豆包里面嵌入式1里面的改动，改进后的，专门应对板子上小目标检测不到的问题
from ultralytics import YOLO
import os

def main():
    model = YOLO("yolo11s.pt")
    
    #训练
    results = model.train(
        data="data.yaml",
        epochs=50,
        lr0=0.0005,          # 上调基础学习率，加速浅层小特征收敛
        lrf=0.01,            # 搭配余弦退火
        patience=10,
        batch=16,
        imgsz=640,
        save=True,
        save_period=-1,
        device=0,
        workers=0,           #直接调成0（这个以后直接用0）
        optimizer='AdamW',          
        augment=True,              
        warmup_epochs=3,
        mosaic=0.8,          # 四图拼接的概率，可生成大量缩小尺度小目标，取值 0~1.提高mosaic比例，丰富小尺度样本
        mixup=0.0,           # 关闭mixup，避免小目标特征模糊
        close_mosaic=20,     # 前20轮都开启mosaic，全程强化多尺度
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,  # 弱化色彩扰动，保留轮廓
        perspective=0.001,   # 透视变换，模拟远处缩小的小目标
        weight_decay=0.0001, # 降低权重衰减，保留细微特征
        #multi_scale=True,    # 开启多尺度训练(480~800)，强制学习极小目标（不用了，因为，这个加上之后训练速度大幅降低，而且爆显存）
        box=8.0,             # 小目标loss加权：提升小框损失权重
        cls=0.5,
        dfl=1.5,
        project="3", name="train",   #配置train的路径
        exist_ok=False
        
       
    )

    #测试
    metrics = model.val(
        data="data.yaml",
        split="test",
        imgsz=640,
        batch=16,
        project="3", name="test",      #配置test测试结果的路径
        exist_ok=False
    )

    #计算帧率和map
    total_ms = sum(metrics.speed.values())      #下面两行用来显示处理帧率
    fps = 1000 / total_ms
    map50 = metrics.box.map50
    map_all = metrics.box.map
    
    #终端打印帧率和map
    print("\n===== 测试集评估结果 =====")
    print(f"推理总帧率FPS：{fps:.2f}")
    print(f"测试集mAP@0.5: {map50:.4f}")
    print(f"测试集mAP@0.5:0.95: {map_all:.4f}")
    #print(f"小目标(像素<32) mAP@0.5: {metrics.box.small_map50:.4f}")   #（这个删了因为没有单独的生成的小目标的map） 额外打印小目标mAP（验证优化效果）

    #保存帧率和map到test文件夹
    save_dir = os.path.join("runs/detect/3", "test")
    save_path = os.path.join(save_dir, "A-test_result.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("===== 测试集评估指标 =====\n")
        f.write(f"推理总帧率FPS：{fps:.2f}\n")
        f.write(f"测试集mAP@0.5: {map50:.4f}\n")
        f.write(f"测试集mAP@0.5:0.95: {map_all:.4f}\n")

if __name__ == "__main__":
    main()