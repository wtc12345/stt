import os
import numpy as np
import vedo
import shutil

# ================= 配置区域 (请根据你的截图修改这里) =================
# 1. 数据集根目录 (对应截图中的 E:\data\TeethAlign3D\orthTooth-dataset)
DATASET_ROOT = "/data/wangtc/dataset/TeethAlign3D/orthTooth-dataset"

# 2. 输出目录 (生成的训练数据存放处)
OUTPUT_ROOT = "/data/wangtc/dataset/TeethAlign3D/STTAlign/orthTooth"


# ===================================================================

def load_matrix_from_txt(file_path):
    """
    解析 target_matrix.txt，将行优先的 4x4 矩阵转置为列优先(VTK标准)
    """
    matrices = {}
    if not os.path.exists(file_path):
        return matrices

    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                # 确保这一行数据足够 (1个ID + 16个矩阵参数)
                if len(parts) >= 17:
                    tooth_id = parts[0]
                    vals = [float(x) for x in parts[1:17]]
                    # 重塑为 4x4 (Row-Major)
                    mat_raw = np.array(vals).reshape(4, 4)
                    # 转置为 (Column-Major) 供 vedo 使用
                    mat_final = mat_raw.T
                    matrices[tooth_id] = mat_final
    except Exception as e:
        print(f"  [Error] 读取矩阵文件出错: {e}")
    return matrices


def process_jaw(case_name, jaw_type, input_dir, matrix_dict, OUTPUT_ROOT):
    """
    处理单个颌面 (up 或 down) 并生成包含真实矩阵的 toothMat.txt
    """
    # 构造输出文件夹名称
    dir_name_base = f"{case_name}_{jaw_type}"
    dir_end = os.path.join(OUTPUT_ROOT, f"{dir_name_base}_end")
    dir_start = os.path.join(OUTPUT_ROOT, f"{dir_name_base}_start")

    # 如果输入目录不存在，直接跳过
    if not os.path.exists(input_dir):
        return

    # 创建输出目录
    os.makedirs(dir_end, exist_ok=True)
    os.makedirs(dir_start, exist_ok=True)

    stl_files = [f for f in os.listdir(input_dir) if f.endswith(".stl")]

    # 用于收集写入 toothMat.txt 的内容
    valid_matrix_lines = []

    count = 0
    for f in stl_files:
        tooth_id = f.replace(".stl", "")
        # 处理 ID 匹配 (矩阵里可能是 "2", 文件名是 "02" 的情况)
        mat = None
        matched_id_key = None  # 记录匹配到的矩阵ID键名

        if tooth_id in matrix_dict:
            mat = matrix_dict[tooth_id]
            matched_id_key = tooth_id
        elif str(int(tooth_id)) in matrix_dict:
            mat = matrix_dict[str(int(tooth_id))]
            matched_id_key = str(int(tooth_id))

        src_path = os.path.join(input_dir, f)
        dst_start = os.path.join(dir_start, f)
        dst_end = os.path.join(dir_end, f)

        # 1. 保存 Start (原始单牙)
        shutil.copy(src_path, dst_start)

        # 2. 生成 End (变换后单牙) 并 收集矩阵
        if mat is not None:
            # --- 生成 End STL ---
            mesh = vedo.Mesh(src_path)
            mesh.apply_transform(mat)
            mesh.write(dst_end)
            count += 1

            # --- 收集矩阵信息 ---
            # 这里的 mat 是为了 vedo 转置过的 (Column-Major)
            # 写入 txt 需要还原回原始格式 (Row-Major)，所以再次 .T
            mat_original_format = mat.T
            # 展平为一维数组
            vals = mat_original_format.flatten()
            # 拼接成字符串: ID val1 val2 ... val16
            vals_str = " ".join([f"{x:.6f}" for x in vals])
            line = f"{matched_id_key} {vals_str}\n"
            valid_matrix_lines.append(line)
        else:
            # 如果没有矩阵，直接复制充当 End
            shutil.copy(src_path, dst_end)

    # 3. 写入真实的 toothMat.txt 到 _start 文件夹
    if valid_matrix_lines:
        # 按牙位ID简单排序一下，看起来整洁 (可选)
        try:
            valid_matrix_lines.sort(key=lambda x: int(x.split()[0]))
        except:
            pass

        with open(os.path.join(dir_start, "toothMat.txt"), 'w') as f:
            f.writelines(valid_matrix_lines)
    else:
        # 如果真的没有任何矩阵（极端情况），写个空文件防止报错
        with open(os.path.join(dir_start, "toothMat.txt"), 'w') as f:
            pass

    print(f"    - {jaw_type}: 处理 {len(stl_files)} 个文件, 写入矩阵 {len(valid_matrix_lines)} 条")


def main():
    if not os.path.exists(DATASET_ROOT):
        print(f"错误: 找不到数据集根目录: {DATASET_ROOT}")
        return

    # 遍历所有 data_XXX 文件夹
    cases = [d for d in os.listdir(DATASET_ROOT) if os.path.isdir(os.path.join(DATASET_ROOT, d))]
    print(f"发现 {len(cases)} 个病例文件夹，准备开始处理...")

    for i, case_name in enumerate(cases):
        case_path = os.path.join(DATASET_ROOT, case_name)

        # 1. 寻找矩阵文件
        matrix_file = os.path.join(case_path, "target_matrix.txt")
        full_matrices = load_matrix_from_txt(matrix_file)

        print(f"[{i + 1}/{len(cases)}] 正在处理 {case_name}... (矩阵库: {len(full_matrices)}个)")

        # 2. 处理 UP (上颌)
        input_up = os.path.join(case_path, "tooth", "up")
        process_jaw(case_name, "up", input_up, full_matrices, OUTPUT_ROOT)

        # 3. 处理 DOWN (下颌)
        input_down = os.path.join(case_path, "tooth", "down")
        process_jaw(case_name, "down", input_down, full_matrices, OUTPUT_ROOT)

    print("\n========================================")
    print("全部处理完成！")
    print(f"生成的数据位于: {os.path.abspath(OUTPUT_ROOT)}")
    print("每个 start 文件夹内现在包含了真实的 toothMat.txt。")


if __name__ == "__main__":
        main()
