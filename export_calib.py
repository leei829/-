import os
# ==========仅修改此行，填你的测试集文件夹路径==========
img_dir = r"C:\Users\zyh31\Desktop\恶劣天气—嵌入式—终版\datasets\bvn\self_yolo\images\test"
# ====================================================

with open("calib_list.txt", "w", encoding="utf-8") as f:
    for file_name in os.listdir(img_dir):
        if file_name.lower().endswith((".jpg", ".png", ".jpeg")):
            full_path = os.path.join(img_dir, file_name)
            f.write(full_path + "\n")

print("calib_list.txt 生成完成，已载入全部测试集图片作为校准集")