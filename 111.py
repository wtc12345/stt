import os
import shutil

# --------------------------
# 请根据你的实际路径修改这里
# --------------------------
# 源数据集根目录（你提供的所有文件夹所在的路径）
source_root = "/data/wangtc/dataset/TeethAlign3D/test_data111"
# 以 data_ 开头的文件夹要复制到的目标路径
data_target_root = "/data/wangtc/dataset/TeethAlign3D/orthTooth"
# 以 EH_ 开头的文件夹要复制到的目标路径
eh_target_root = "/data/wangtc/dataset/TeethAlign3D/orthTooth_enhance"

# 创建目标目录（如果不存在）
os.makedirs(data_target_root, exist_ok=True)
os.makedirs(eh_target_root, exist_ok=True)


# --------------------------
# 遍历源目录并分类复制
# --------------------------
def copy_folders_by_prefix(source_root, data_target, eh_target):
    # 遍历源目录下的所有项
    for item in os.listdir(source_root):
        item_path = os.path.join(source_root, item)
        # 只处理文件夹，跳过文件
        if not os.path.isdir(item_path):
            continue

        try:
            # 复制以 data_ 开头的文件夹
            if item.startswith("data_"):
                dest_path = os.path.join(data_target, item)
                shutil.copytree(item_path, dest_path, dirs_exist_ok=True)
                print(f"✅ 已复制 data_ 文件夹: {item_path} → {dest_path}")
            # 复制以 EH_ 开头的文件夹
            elif item.startswith("EH_"):
                dest_path = os.path.join(eh_target, item)
                shutil.copytree(item_path, dest_path, dirs_exist_ok=True)
                print(f"✅ 已复制 EH_ 文件夹: {item_path} → {dest_path}")
            # 其他前缀的文件夹跳过
            else:
                print(f"⚠️  跳过非目标前缀的文件夹: {item}")
        except Exception as e:
            print(f"❌ 复制失败 {item_path}: {str(e)}")


# 执行分类复制
copy_folders_by_prefix(source_root, data_target_root, eh_target_root)

print("\n🎉 所有目标文件夹复制完成！原数据集未做任何修改")