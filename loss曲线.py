import matplotlib.pyplot as plt
import re
import sys
import numpy as np  # 引入 numpy 来处理空值


def parse_log_file(file_path):
    """
    解析日志文件，强制对齐所有数据长度
    """
    iterations = []
    # 定义我们需要提取的所有字段
    keys = ['total_loss', 'recon_loss', 'trans_loss', 'dof_loss', 'angle_loss']

    # 初始化数据字典
    losses = {k: [] for k in keys}

    patterns = {
        'total_loss': r'loss:\s*([\d\.]+)',
        'recon_loss': r'recon_loss:\s*([\d\.]+)',
        'trans_loss': r'trans_loss:\s*([\d\.]+)',
        'dof_loss': r'dof_loss:\s*([\d\.]+)',
        'angle_loss': r'angle_loss:\s*([\d\.]+)'
    }

    global_step = 0

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 过滤只包含训练数据的行
                if 'Orth-Tooth' not in line:
                    continue

                # 只有当这一行包含至少一个 loss 信息时，才算作一步
                # 我们先解析这一行的所有数据
                line_data = {}
                found_any_in_this_line = False

                for key, pattern in patterns.items():
                    match = re.search(pattern, line)
                    if match:
                        line_data[key] = float(match.group(1))
                        found_any_in_this_line = True
                    else:
                        # 关键修改：如果这行没找到这个 loss，就填 NaN (空值)
                        # 这样能保证列表长度永远和 iterations 一样长
                        line_data[key] = float('nan')

                # 如果这一行确实提取到了数据，才更新全局列表
                if found_any_in_this_line:
                    global_step += 1
                    iterations.append(global_step)
                    for key in keys:
                        losses[key].append(line_data[key])

        return iterations, losses

    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
        return None, None


def plot_curves(iterations, losses):
    if not iterations:
        print("数据为空，无法绘图")
        return

    # 打印一下数据长度，确认修复
    print(f"数据检查: X轴长度={len(iterations)}, Angle Loss长度={len(losses['angle_loss'])}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- 左图：总 Loss ---
    ax1.plot(iterations, losses['total_loss'], label='Total Loss', color='blue', linewidth=1.0)
    ax1.set_title('Total Training Loss')
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Loss Value')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # --- 右图：子 Loss 详解 ---
    ax2.plot(iterations, losses['recon_loss'], label='Recon Loss', color='green', alpha=0.8)
    ax2.plot(iterations, losses['trans_loss'], label='Trans Loss', color='red', alpha=0.8)

    # 双 Y 轴
    ax2_twin = ax2.twinx()
    # Matplotlib 会自动忽略 NaN 值，只画有数据的部分
    ax2_twin.plot(iterations, losses['dof_loss'], label='DOF Loss', color='orange', linestyle='--', linewidth=1.5)
    ax2_twin.plot(iterations, losses['angle_loss'], label='Angle Loss', color='purple', linestyle=':', linewidth=1.5)

    ax2.set_title('Sub-Loss Components')
    ax2.set_xlabel('Iterations')
    ax2.set_ylabel('Recon / Trans Loss')
    ax2_twin.set_ylabel('DOF / Angle Loss')

    # 合并图例
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper right')

    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 请确保路径正确，Windows下建议在路径前加 r 或使用双斜杠
    log_filename = r"F:\待跑代码\STTAlign-main\outputs\exp_stand1\run_.log"

    print(f"正在读取 {log_filename} ...")
    x, y = parse_log_file(log_filename)

    if x:
        print(f"成功解析 {len(x)} 条数据，正在绘图...")
        plot_curves(x, y)