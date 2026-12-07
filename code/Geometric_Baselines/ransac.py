import numpy as np
import open3d as o3d
import math
import matplotlib.pyplot as plt
import random
import copy
import os
from collections import deque, Counter

# ========================================================================
# 1. 基础算法模块（包含区域生长、RANSAC及新增的噪声回填函数）
# ========================================================================

def voxel_downsample(pcd, voxel_size):
    """通过明确指定的物理体素大小进行下采样"""
    if voxel_size <= 0:
        return pcd, 0.0
    pcd_down = pcd.voxel_down_sample(voxel_size)
    return pcd_down, voxel_size

def basic_region_growing(pcd, angle_threshold_deg, knn=30, min_cluster_size=200):
    """
    区域生长算法：仅根据法向量夹角（表面平滑度）进行区域生长。
    邻域连接采用固定的 KNN 确保基础空间拓扑连通。
    """
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    num_points = len(points)
    
    visited = np.zeros(num_points, dtype=bool)
    regions = []
    
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    angle_threshold_rad = math.radians(angle_threshold_deg)
    
    for i in range(num_points):
        if visited[i]:
            continue
            
        cluster = []
        queue = deque([i])
        visited[i] = True
        
        while queue:
            curr_idx = queue.popleft()
            cluster.append(curr_idx)
            
            [k, idx, _] = kdtree.search_knn_vector_3d(pcd.points[curr_idx], knn)
            
            for neighbor_idx in idx:
                if not visited[neighbor_idx]:
                    cos_sim = abs(np.dot(normals[curr_idx], normals[neighbor_idx]))
                    cos_sim = min(1.0, max(-1.0, cos_sim))  
                    angle = math.acos(cos_sim)
                    
                    if angle < angle_threshold_rad:
                        visited[neighbor_idx] = True
                        queue.append(neighbor_idx)
                        
        if len(cluster) >= min_cluster_size:
            regions.append(cluster)
            
    return regions

def backfill_noise_points(segmented_data, knn=7):
    """
    新功能模块: 噪声点邻域投票回填
    针对标签为 -1 的点，搜寻其最近的 K 个有效平面邻居，通过投票决定其最终归属标签。
    """
    points = segmented_data[:, 0:3]
    labels = segmented_data[:, 3].astype(int)
    
    noise_mask = (labels == -1)
    valid_mask = ~noise_mask
    
    # 如果没有噪声点或者没有有效平面点，则无需回填
    if not np.any(noise_mask) or not np.any(valid_mask):
        print("   提示: 未检测到噪声点或有效分类平面，跳过回填。")
        return segmented_data
        
    valid_points = points[valid_mask]
    valid_labels = labels[valid_mask]
    noise_points = points[noise_mask]
    noise_indices = np.where(noise_mask)[0]
    
    print(f"   正在对 {len(noise_points)} 个噪声点进行邻域标签投票回填...")
    
    # 仅针对有效点云构建 KDTree
    valid_pcd = o3d.geometry.PointCloud()
    valid_pcd.points = o3d.utility.Vector3dVector(valid_points)
    kdtree = o3d.geometry.KDTreeFlann(valid_pcd)
    
    # 确保设定的 KNN 不超过有效点总数
    actual_knn = min(knn, len(valid_points))
    refined_labels = labels.copy()
    
    for idx, noise_pt in zip(noise_indices, noise_points):
        [k, neighbor_idx, _] = kdtree.search_knn_vector_3d(noise_pt, actual_knn)
        if k > 0:
            # 提取邻居点的平面标签
            neighbor_labels = valid_labels[neighbor_idx]
            # 统计频次最高的标签（得票最多者）
            majority_label = Counter(neighbor_labels).most_common(1)[0][0]
            refined_labels[idx] = majority_label
            
    refined_data = segmented_data.copy()
    refined_data[:, 3] = refined_labels
    return refined_data

def SVD(points):
    pts = points.copy()
    c = np.mean(pts, axis=0)
    A = pts - c  
    A = A.T  
    u, s, vh = np.linalg.svd(A, full_matrices=False, compute_uv=True)
    normal = u[:, -1]
    nlen = np.sqrt(np.dot(normal, normal))
    normal = normal / nlen
    return u, s, c, normal

class plane_model(object):
    def __init__(self):
        self.parameters = None

    def calc_inliers(self, points, dst_threshold, Vector):
        c = self.parameters[0:3]
        n = self.parameters[3:6]
        dst = abs(np.dot(points - c, n))
        final = self.caculate_normal(Vector, n)

        ind1 = dst < dst_threshold
        ind2 = final < 0.3
        ind = ind1 & ind2
        return ind, ind1

    def caculate_normal(self, a, b):
        final = 1 - abs((a[:, 0] * b[0] + a[:, 1] * b[1] + a[:, 2] * b[2]) / (
                pow(a[:, 0] ** 2 + a[:, 1] ** 2 + a[:, 2] ** 2, 0.5) * pow(b[0] ** 2 + b[1] ** 2 + b[2] ** 2, 0.5)))
        return final

    def estimate_parameters(self, pts):
        num = pts.shape[0]
        if num == 3:
            c = np.mean(pts, axis=0)
            l1 = pts[1] - pts[0]
            l2 = pts[2] - pts[0]
            n = np.cross(l1, l2)    # 叉积
            scale = [n[i] ** 2 for i in range(n.shape[0])]
            
            # --- 新增安全检查：防止三点共线或点重合导致分母为 0 ---
            sum_scale = np.sum(scale)
            if sum_scale < 1e-12: 
                return None  # 无法构成有效平面，返回 None
            # --------------------------------------------------
            
            n = n / np.sqrt(sum_scale)    # 归一化
        else:
            _, _, c, n = SVD(pts)
            if n is None or np.isnan(n).any():
                return None

        params = np.hstack((c.reshape(1, -1), n.reshape(1, -1)))[0, :]   
        self.parameters = params
        return params

# 单平面RANSAC拟合
def ransac_planefit(points, ransac_n, max_dst, znor_dist, Vector, max_trials=1000, stop_inliers_ratio=1.0):
    pts = np.array(points.copy())
    Normal_Vec = np.array(Vector.copy())
    num = pts.shape[0]    
    best_inliers_ratio = 0  
    best_plane_params = None  
    bset_inliers = None   
    bset_remains = None   
    best_vector = None
    
    for i in range(max_trials):
        if num < ransac_n:
            break
        sample_index = random.sample(range(num), ransac_n)  
        sample_points = pts[sample_index, 0:3]      
        plane = plane_model()
        plane_params = plane.estimate_parameters(sample_points)    
        
        # --- 新增判断：如果抽样点共线导致拟合失败，直接跳过本次迭代 ---
        if plane_params is None:
            continue
        # --------------------------------------------------------

        index, index1 = plane.calc_inliers(pts[:, 0:3], max_dst, Normal_Vec)   
        inliers_ratio = pts[index].shape[0] / num  

        if inliers_ratio > best_inliers_ratio and caculate_nor_z(plane_params[3:6], [0, 0, 1]) > znor_dist:  
            best_inliers_ratio = inliers_ratio
            best_plane_params = plane_params
            bset_inliers = pts[index1]
            bset_remains = pts[index1 == False]
            best_vector = Normal_Vec[index1 == False]

        if best_inliers_ratio > stop_inliers_ratio:
            break

    return best_plane_params, bset_inliers, bset_remains, best_vector

def ransac_plane_detection(points, ransac_n, max_dst, znor_dist, Normal_Vector, max_trials=1000, 
                           stop_inliers_ratio=1.0, out_layer_inliers_threshold=100, out_layer_remains_threshold=100):
    inliers_num = out_layer_inliers_threshold + 1
    remains_num = out_layer_remains_threshold + 1

    plane_set = []
    plane_inliers_set = []
    plane_inliers_num_set = []

    data_remains = np.copy(points)
    data_vector_remains = np.copy(Normal_Vector)

    while inliers_num > out_layer_inliers_threshold and remains_num > out_layer_remains_threshold:
        best_plane_params, pts_inliers, pts_outliers, pts_vector = ransac_planefit(
            data_remains, ransac_n, max_dst, znor_dist, data_vector_remains,
            max_trials=max_trials, stop_inliers_ratio=stop_inliers_ratio
        )

        if best_plane_params is None or pts_inliers is None:
            break

        inliers_num = pts_inliers.shape[0]
        remains_num = pts_outliers.shape[0]

        if inliers_num > out_layer_inliers_threshold:
            plane_set.append(best_plane_params)
            plane_inliers_set.append(pts_inliers)
            plane_inliers_num_set.append(inliers_num)

        data_remains = pts_outliers
        data_vector_remains = pts_vector

    if len(plane_inliers_num_set) > 0:
        plane_set = [x for _, x in sorted(zip(plane_inliers_num_set, plane_set), key=lambda s: s[0], reverse=True)]
        plane_inliers_set = [x for _, x in sorted(zip(plane_inliers_num_set, plane_inliers_set), key=lambda s: s[0], reverse=True)]

    return plane_set, plane_inliers_set, data_remains

def caculate_nor_z(a, b):
    final = 1 - abs((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / \
                    (pow(a[0] ** 2 + a[1] ** 2 + a[2] ** 2, 0.5) * pow(b[0] ** 2 + b[1] ** 2 + b[2] ** 2, 0.5)))
    return final

# ========================================================================
# 2. 重新组织后的主工作流 (Main Workflow)
# ========================================================================

def main():
    # 路径配置
    input_pcd_path = "../data/A2_z50.pcd"
    output_dir = "../data/output_result"
    
    # 超参数配置
    VOXEL_SIZE = 2             # 体素下采样大小
    RG_ANGLE_THRESH = 10.0       # 区域生长：平滑法向量夹角限制（度数）
    RG_KNN = 30                  # 区域生长：拓扑连接邻域点数
    RANSAC_MAX_DIST = 3.0        # RANSAC：点到平面的最大容忍距离
    BACKFILL_KNN = 7             # 噪声回填：投票参考的最近邻居数

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_csv_path = os.path.join(output_dir, "f3d_segmented_result.csv")
    output_pcd_path = os.path.join(output_dir, "f3d_segmented_result.pcd")

    # Step 1: 读取点云数据并进行体素下采样
    print(f"步骤 1: 正在读取点云数据 -> {input_pcd_path}")
    if not os.path.exists(input_pcd_path):
        print(f"错误: 找不到输入文件 {input_pcd_path}")
        return
        
    pcd = o3d.io.read_point_cloud(input_pcd_path)
    print(f"原始点云总点数: {len(pcd.points)}")

    print(f"步骤 2: 正在进行体素下采样 (体素大小: {VOXEL_SIZE})...")
    pcd, _ = voxel_downsample(pcd, voxel_size=VOXEL_SIZE)
    points_original = np.asarray(pcd.points)
    print(f"下采样后点云总点数: {points_original.shape[0]}")

    # Step 2: 估计基础点云的法向量
    print("步骤 3: 正在估计点云法向量...")
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=5, max_nn=20))
    Normal_Vector = np.array(pcd.normals)

    # Step 3: 执行纯法向量夹角控制的区域生长（粗分类）
    print(f"步骤 4: 正在根据法向量夹角进行区域生长粗分类 (夹角阈值: {RG_ANGLE_THRESH}°)...")
    regions = basic_region_growing(pcd, angle_threshold_deg=RG_ANGLE_THRESH, knn=RG_KNN)
    print(f"-> 区域生长阶段完成，共粗筛出 {len(regions)} 个连续表面区域。")

    # Step 4: 针对每个区域内部独立应用 RANSAC 算法进行平面精细分割
    print("步骤 5: 正在针对各粗生长区域分别运行 RANSAC 多平面拟合算法...")
    final_segmented_data = None
    current_cluster_label = 0
    all_assigned_indices = set()  

    for idx, region_indices in enumerate(regions):
        region_pts = points_original[region_indices, :]
        region_normals = Normal_Vector[region_indices, :]
        
        # 拼接原始点云中的全局行号索引，结构：[X, Y, Z, Global_Index]
        region_data_with_idx = np.hstack((region_pts, np.array(region_indices).reshape(-1, 1)))
        
        # 子区域内提取平面
        _, plane_inliers_set, _ = ransac_plane_detection(
            points=region_data_with_idx,
            ransac_n=3,
            max_dst=RANSAC_MAX_DIST,
            znor_dist=0.8,
            Normal_Vector=region_normals,
            max_trials=600,
            out_layer_inliers_threshold=100,  
            out_layer_remains_threshold=100
        )
        
        for plane_inliers in plane_inliers_set:
            inlier_global_indices = plane_inliers[:, 3].astype(int)
            all_assigned_indices.update(inlier_global_indices)
            
            pts = points_original[inlier_global_indices, :]
            labels = np.ones(len(pts)) * current_cluster_label
            current_cluster_label += 1
            
            cluster_block = np.hstack((pts, labels.reshape(-1, 1)))
            if final_segmented_data is None:
                final_segmented_data = cluster_block
            else:
                final_segmented_data = np.vstack((final_segmented_data, cluster_block))

    # 收集未被任何平面采纳的散落点，暂时标记为噪声 (-1)
    total_indices = set(range(len(points_original)))
    remain_global_indices = list(total_indices - all_assigned_indices)
    
    if len(remain_global_indices) > 0:
        remain_pts = points_original[remain_global_indices, :]
        remain_labels = np.ones(len(remain_pts)) * -1
        remain_block = np.hstack((remain_pts, remain_labels.reshape(-1, 1)))
        if final_segmented_data is None:
            final_segmented_data = remain_block
        else:
            final_segmented_data = np.vstack((final_segmented_data, remain_block))

    if final_segmented_data is None:
        print("未生成任何有效的分割结果。")
        return

    # Step 5: 核心改造新模块 —— 针对 -1 噪声点进行邻域最多点标签投票回填
    print("步骤 6: 正在启动噪声点回填机制...")
    final_segmented_data = backfill_noise_points(final_segmented_data, knn=BACKFILL_KNN)
    print("-> 噪声点投票优化回填已完成。")

    # Step 6: 本地数据导出与可视化
    print(f"步骤 7: 正在将回填优化后的分割数据导出至本地...")
    
    # 6.1 导出 CSV 矩阵表格 [X, Y, Z, Label_ID]
    np.savetxt(output_csv_path, final_segmented_data, delimiter=',', fmt='%f,%f,%f,%d')
    print(f"-> 文本分割矩阵成功保存至: {output_csv_path}")

    # 6.2 导出带有平面伪彩色渲染的本地 PCD 文件
    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(final_segmented_data[:, 0:3])
    
    all_labels = final_segmented_data[:, 3].astype(int)
    max_label = all_labels.max()
    
    colors = plt.get_cmap("tab20")(all_labels / (max_label if max_label > 0 else 1))
    colors[all_labels < 0] = 0  # 若仍存在无法归类的极端孤立散点则设为黑色
    out_pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])

    o3d.io.write_point_cloud(output_pcd_path, out_pcd)
    print(f"-> 彩色点云文件成功保存至: {output_pcd_path}")

    # 6.3 三维可视化窗口渲染
    mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10, origin=[0, 0, 0])
    o3d.visualization.draw_geometries([out_pcd, mesh_frame], window_name="Region Growing + RANSAC + Noise Backfilling")

if __name__ == "__main__":
    main()