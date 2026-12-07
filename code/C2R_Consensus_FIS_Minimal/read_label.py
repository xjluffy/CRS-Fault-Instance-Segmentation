import numpy as np
import open3d as o3d
import os
import sys
import matplotlib.pyplot as plt

def read_and_reshape_fault_volume(file_path, cube_shape=(128, 128, 128)):
    """
    读取一维体数据，检查是否具备实例标签，并提取断层点云进行着色与三维可视化
    """
    if not os.path.exists(file_path):
        print(f"[!] 错误：找不到文件 {file_path}")
        return

    print(f"[*] 正在读取文件: {file_path} ...")
    
    # ==========================================
    # 1. 二进制流读取
    # ==========================================
    try:
        raw_data = np.fromfile(file_path, dtype=np.float32)
        if raw_data.size != np.prod(cube_shape):
            raw_data = np.fromfile(file_path, dtype=np.uint8)
    except Exception as e:
        print(f"[!] 读取二进制数据失败: {e}")
        return

    if raw_data.size != np.prod(cube_shape):
        print(f"[!] 警告：读取的数据大小 ({raw_data.size}) 与期望的 128^3 ({np.prod(cube_shape)}) 不匹配！")
        return

    # ==========================================
    # 2. 维度重构 (Reshape)
    # ==========================================
    volume = raw_data.reshape(cube_shape)
    
    # ==========================================
    # 3. 提取断层点与真实标签
    # ==========================================
    # 提取所有非背景(>0.5)的坐标索引
    i_indices, j_indices, k_indices = np.where(volume > 0.5)
    fault_points = np.vstack((i_indices, j_indices, k_indices)).T
    
    if fault_points.shape[0] == 0:
        print("[!] 提示：重构后的矩阵中全为0，未检测到任何断层点。请确认数据内容。")
        return

    # 提取这些坐标对应的真实数值(标签)，并转为整型
    point_labels = volume[i_indices, j_indices, k_indices].astype(int)
    
    # 获取所有的唯一标签
    unique_labels = np.unique(point_labels)
    # 判断是否为多实例标签 (如果只有1个唯一值，说明只是简单的二值化数据)
    has_instance_labels = len(unique_labels) > 1

    print("-" * 40)
    print(f"[+] 拓扑提取成功！提取出的断层点总数: {fault_points.shape[0]}")
    
    # 输出标签检测结果与部分样本
    if has_instance_labels:
        print(f"[+] 标签检查结果：检测到实例标签！")
        print(f"[+] 共发现 {len(unique_labels)} 个独立的断层实例。")
        print(f"[+] 实例标签种类列表 (展示前15个): {unique_labels[:15]}")
    else:
        print(f"[+] 标签检查结果：未检测到多实例标签。")
        print(f"[+] 当前数据为统一二值化 (仅包含标签: {unique_labels[0]})。")
    print("-" * 40)

    # ==========================================
    # 4. 构建 Open3D 对象并依据标签着色渲染
    # ==========================================
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(fault_points.astype(np.float64))
    
    colors = np.zeros((len(fault_points), 3))
    
    if has_instance_labels:
        # 存在实例标签：使用丰富的 tab20 色带按类别上色
        cmap = plt.get_cmap("tab20")
        for i, label in enumerate(unique_labels):
            # 找到属于当前标签的所有点的布尔索引
            mask = (point_labels == label)
            # 循环从 20 种颜色中取色并赋予对应的点
            colors[mask] = cmap(i % 20)[:3]
    else:
        # 不存在实例标签：回退到原有的深度/时间线热力图渐变着色[cite: 6]
        z_coords = fault_points[:, 2]
        z_norm = (z_coords - np.min(z_coords)) / (np.max(z_coords) - np.min(z_coords) + 1e-6)
        colors[:, 0] = z_norm          
        colors[:, 2] = 1.0 - z_norm    

    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    print("[*] 正在启动 Open3D 可视化渲染...")
    vis = o3d.visualization.Visualizer()
    # 动态修改窗口标题，提示当前显示的是哪种模式
    window_title = "128x128x128 断层多实例可视化" if has_instance_labels else "128x128x128 断层二值化可视化"
    vis.create_window(window_name=window_title, width=1024, height=768)
    vis.add_geometry(pcd)
    
    render_option = vis.get_render_option()
    render_option.point_size = 3.0 
    
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # 两种用法都支持：
    # 1. python read_label.py "D:\\path\\sample.dat"
    # 2. python read_label.py，然后按提示粘贴文件地址
    data_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else input("请输入要查看的 .dat 文件地址：")
    ).strip().strip('"').strip("'")

    if not data_file:
        print("[!] 未输入文件地址。")
    else:
        read_and_reshape_fault_volume(data_file, cube_shape=(128, 128, 128))
