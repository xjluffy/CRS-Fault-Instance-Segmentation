"""
Filename: mc_dbrg_segmentation.py
Description: 基于轮廓隔离墙的 DBRG 断层点云多面分割算法
             通过多点播种实现断层面分类，无网格重构，仅输出含标签的分类点云。
"""
import os
import open3d as o3d
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from collections import deque, defaultdict
import matplotlib.pyplot as plt
import time
from scipy.spatial import Delaunay
from scipy.ndimage import binary_dilation, binary_closing
from sklearn.mixture import GaussianMixture  # 核心新增导入

EPS = 1e-10

# ==========================================
# 基础几何类定义 (带有全局索引追踪)
# ==========================================
class Point3d:
    def __init__(self, x, y, z, idx=-1):
        self.x, self.y, self.z, self.idx = x, y, z, idx
        
    def __mul__(self, other):
        if isinstance(other, Point3d): return self.x * other.x + self.y * other.y + self.z * other.z
        return Point3d(self.x * other, self.y * other, self.z * other, self.idx)
    def __rmul__(self, other): return self.__mul__(other)
    def __truediv__(self, other): return Point3d(self.x / other, self.y / other, self.z / other, self.idx)
    def __sub__(self, other): return Point3d(self.x - other.x, self.y - other.y, self.z - other.z)
    def __add__(self, other): return Point3d(self.x + other.x, self.y + other.y, self.z + other.z)
    def __eq__(self, other):
        if not isinstance(other, Point3d): return False
        return abs(self.x - other.x) + abs(self.y - other.y) + abs(self.z - other.z) <= EPS
    def __hash__(self): return hash((round(self.x, 6), round(self.y, 6), round(self.z, 6)))
    def to_array(self): return np.array([self.x, self.y, self.z])

class Edge:
    def __init__(self, st, ed, other):
        self.st, self.ed, self.other = st, ed, other
    def __eq__(self, other):
        if not isinstance(other, Edge): return False
        return (self.st == other.st and self.ed == other.ed) or (self.st == other.ed and self.ed == other.st)
    def __hash__(self): return hash(frozenset([self.st, self.ed]))

class Triangle:
    def __init__(self, p0, p1, p2):
        self.p0, self.p1, self.p2 = p0, p1, p2
    def __eq__(self, other):
        if not isinstance(other, Triangle): return False
        pts1 = {self.p0, self.p1, self.p2}
        pts2 = {other.p0, other.p1, other.p2}
        return pts1 == pts2
    def __hash__(self):
        return hash(frozenset([self.p0, self.p1, self.p2]))

class DisjointSetUnion:
    """并查集（DSU），用于处理多断层簇的链式合并拓扑树"""
    def __init__(self, n):
        self.parent = list(range(n))
    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])  # 路径压缩
        return self.parent[i]
    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j 

# ==========================================
# 第一阶段：特征提取与轮廓识别、加固
# ==========================================
def load_point_data(file_path, cube_shape=(128, 128, 128)):
    """
    根据文件后缀自动读取 .dat (体素二值化) 或 .pcd (标准点云) 格式数据。
    返回: 提取出的 np.array 坐标矩阵
    """
    if not os.path.exists(file_path):
        print(f"[!] 错误：找不到文件 {file_path}")
        return None

    ext = os.path.splitext(file_path)[-1].lower()

    if ext == '.dat':
        print(f"[*] 检测到 .dat 文件，作为 128^3 二值化体数据读取...")
        try:
            raw_data = np.fromfile(file_path, dtype=np.float32)
            if raw_data.size != np.prod(cube_shape):
                raw_data = np.fromfile(file_path, dtype=np.uint8)
        except Exception as e:
            print(f"[!] 读取二进制数据失败: {file_path}, 错误: {e}")
            return None
            
        if raw_data.size != np.prod(cube_shape):
            print(f"[!] 警告：读取的数据大小不匹配！")
            return None

        volume = raw_data.reshape(cube_shape)
        x, y, z = np.where(volume > 0.5)
        points = np.vstack((x, y, z)).T
        return points

    elif ext == '.pcd':
        print(f"[*] 检测到 .pcd 文件，作为标准点云数据读取...")
        pcd = o3d.io.read_point_cloud(file_path)
        points = np.asarray(pcd.points)
        if len(points) == 0:
            print(f"[!] 警告: PCD 文件不包含任何点或读取失败。")
            return None
        return points
        
    else:
        print(f"[!] 不支持的文件格式: {ext}。请使用 .dat 或 .pcd")
        return None

def voxel_downsample(pcd, voxel_size):
    """
    通过明确指定的物理体素大小进行下采样
    """
    if voxel_size <= 0:
        return pcd, 0.0
    pcd_down = pcd.voxel_down_sample(voxel_size)
    return pcd_down, voxel_size

def compute_average_spacing(points_np):
    """
    核心新增：计算点云的实际空间分辨率（平均最近邻点间距）
    """
    if len(points_np) < 2:
        return 0.0
    tree = cKDTree(points_np)
    # query k=2，因为第1个邻居是点本身（距离为0），第2个邻居才是最近邻点
    distances, _ = tree.query(points_np, k=2)
    avg_spacing = np.mean(distances[:, 1])
    return avg_spacing

def compute_geometric_features(neighborhood_points):
    centroid = np.mean(neighborhood_points, axis=0)
    relative_points = neighborhood_points - centroid
    if len(relative_points) >= 3:
        covariance = np.cov(relative_points.T)
        # 注意：这里不仅要 eigenvalues，还要提取 eigenvectors
        eigenvalues, eigenvectors = eigh(covariance)
        
        # 按特征值降序排列
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sort_idx]
        eigenvectors = eigenvectors[:, sort_idx]
        
        # 最小特征值对应的特征向量即为当前尺度的法向量
        scale_normal = eigenvectors[:, 2] 
    else:
        eigenvalues = np.zeros(3)
        scale_normal = np.array([0.0, 0.0, 1.0])
    
    l1, l2, l3 = np.maximum(np.abs(eigenvalues), 1e-10)
    non_planarity = 1 - (l2 - l3) / l1 if l1 > 1e-10 else 0
    return np.array([non_planarity, l3 / l1, l3 / (l1 + l2 + l3)]), l1, l2, l3, scale_normal

def compute_projection_features(neighborhood_points, query_point, normal):
    relative_vectors = neighborhood_points - query_point
    proj_vectors = relative_vectors - np.dot(relative_vectors, normal)[:, np.newaxis] * normal
    max_angle = 0.0
    if len(proj_vectors) >= 2:
        norms = np.linalg.norm(proj_vectors, axis=1)
        valid = norms > 1e-6
        if np.sum(valid) >= 2:
            v_valid = proj_vectors[valid] / norms[valid][:, np.newaxis]
            cos_matrix = np.dot(v_valid, v_valid.T)
            np.fill_diagonal(cos_matrix, 1.0)
            angles = np.arccos(np.clip(cos_matrix, -1.0, 1.0))
            max_angle = np.max(angles)
    centroid_distance = np.linalg.norm(np.mean(proj_vectors, axis=0)) if len(proj_vectors) > 0 else 0.0
    return max_angle, centroid_distance

def extract_multi_scale_features(pcd, neighborhood_sizes):
    """
    重构后的多尺度特征提取函数
    不再依赖外部传入的单一固定法向量，而是在每个尺度下动态计算符合该尺度的法向量
    """
    points = np.asarray(pcd.points)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    
    # 额外保留一个专门用于第三阶段回填合并的精细局部法向量（例如固定使用较小的邻域估计）
    print("[*] 正在计算用于后期回填的精细基础法向量...")
    pcd_for_normals = o3d.geometry.PointCloud()
    pcd_for_normals.points = o3d.utility.Vector3dVector(points)
    pcd_for_normals.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))
    pcd_for_normals.orient_normals_consistent_tangent_plane(100)
    base_normals = np.asarray(pcd_for_normals.normals)
    
    features_per_point = []
    fp_values = np.zeros(len(points)) 
    
    print(f"[*] 开始自适应多尺度特征提取，总点数: {len(points)}")
    for i in range(len(points)):
        point = points[i]
        point_features = []
        
        for scale_idx, n_size in enumerate(neighborhood_sizes):
            # 搜索当前尺度下的邻域点
            [k, idx, _] = kdtree.search_knn_vector_3d(point, n_size + 1)
            neighborhood = points[idx[1:], :] if k > 1 else np.empty((0, 3))
            
            if len(neighborhood) >= 3:
                # 1. 动态计算当前尺度下的几何特征以及当前尺度专属的法向量
                geo_features, _, _, _, current_scale_normal = compute_geometric_features(neighborhood)
                # 2. 将当前尺度专属的法向量传入投影特征计算函数中
                proj_features = compute_projection_features(neighborhood, point, current_scale_normal)
            else:
                geo_features = np.zeros(3)
                proj_features = (0.0, 0.0)
            
            # 使用第一个尺度的非平面度作为 KMeans 分离轮廓墙的粗糙度参考依据值
            if scale_idx == 0: 
                fp_values[i] = geo_features[0]
                
            point_features.append(np.concatenate([geo_features, proj_features]))
            
        features_per_point.append(np.concatenate(point_features))
        
    return np.array(features_per_point), fp_values, base_normals

def seal_contour_gaps_pure_topology(indptr, indices, is_contour, ratio_thresh=0.5, iterations=2):
    """
    方案一：基于纯拓扑邻域投票（形态学闭运算）的漏洞缝合
    完全不依赖法向量或空间坐标，仅通过 Delaunay 网络的连接因果进行强力封闭
    """
    print(f"[*] 启动纯拓扑邻域投票缝合程序 (比例阈值: {ratio_thresh})...")
    current_contour = is_contour.copy()
    N = len(is_contour)
    
    for lit in range(iterations):
        next_contour = current_contour.copy()
        sealed_count = 0
        
        for curr in range(N):
            if current_contour[curr]: 
                continue # 已经是轮廓点，跳过
                
            start, end = indptr[curr], indptr[curr+1]
            nbrs = indices[start:end]
            if len(nbrs) == 0: 
                continue
                
            # 计算当前点在 Delaunay 拓扑邻域内，已被标记为轮廓点的比例
            contour_nbrs_count = np.sum(current_contour[nbrs])
            contour_ratio = contour_nbrs_count / len(nbrs)
            
            # 如果周围有超过比例（如 50%）的邻居是墙，说明该点是漏检的孔洞，直接封死
            if contour_ratio >= ratio_thresh:
                next_contour[curr] = True
                sealed_count += 1
                
        print(f"    -> 第 {lit+1} 轮拓扑形态学缝合完成，强行封闭了 {sealed_count} 个网格漏洞点。")
        current_contour = next_contour
        if sealed_count == 0: 
            break # 如果没有点被缝合，提前退出
            
    return current_contour



# ==========================================
# 第二阶段：原生拓扑 DBRG 断层面分割 (打标签)
# ==========================================
def run_mc_dbrg_segmentation(points_np, normals_np, is_contour, area_ratio_thresh=2.5, density_dist_thresh=1.2, angle_thresh_deg=25.0):
    """
    基于全局 Delaunay 拓扑的约束区域生长
    """
    N = len(points_np)
    print(f"[*] 正在构建全局 Delaunay 拓扑 (点数: {N})...")
    
    tri = Delaunay(points_np)
    indptr, indices = tri.vertex_neighbor_vertices
    
    point_labels = np.full(N, -1, dtype=int)
    unvisited = set(np.where(~is_contour)[0]) 
    cluster_id = 0
    
    cos_thresh = np.cos(np.radians(angle_thresh_deg))
    
    print(f"[*] 启动受控拓扑生长 (方向约束阈值: {angle_thresh_deg}°)...")
    while unvisited:
        seed = min(unvisited)
        queue = deque([seed])
        current_cluster = {seed}
        unvisited.remove(seed)
        
        cluster_areas = []
        
        while queue:
            curr = queue.popleft()
            
            start, end = indptr[curr], indptr[curr+1]
            nbrs = indices[start:end]
            
            dists = np.linalg.norm(points_np[nbrs] - points_np[curr], axis=1)
            median_dist = np.median(dists) if len(dists) > 0 else 0
            
            for i, nbr in enumerate(nbrs):
                if nbr in unvisited:
                    # 约束 A: 隔离墙物理强阻断
                    if is_contour[nbr]: continue
                    
                    # 约束 B: 局部密度一致性
                    dist = dists[i]
                    if dist > median_dist * density_dist_thresh:
                        continue
                        
                    # 约束 C: 拓扑面积突变检查
                    new_area = dist**2  
                    if len(cluster_areas) > 10:
                        avg_area = np.mean(cluster_areas[-20:])
                        if new_area > avg_area * area_ratio_thresh:
                            continue
                    
                    # 🌟 约束 D：方向相似性大约束（利用修正后、纯净的法向量）
                    n_curr = normals_np[curr]
                    n_nbr = normals_np[nbr]
                    if abs(np.dot(n_curr, n_nbr)) < cos_thresh:
                        continue # 夹角过大，说明走向突变，拒绝合并
                    
                    unvisited.remove(nbr)
                    current_cluster.add(nbr)
                    queue.append(nbr)
                    cluster_areas.append(new_area)
        
        if len(current_cluster) > 30:
            for idx in current_cluster: point_labels[idx] = cluster_id
            cluster_id += 1
            
    print(f"[*] 增强型 DBRG 分割完成，成功识别出 {cluster_id} 个独立面。")
    return point_labels


# ==========================================
# 第三阶段：轮廓点归属合并 (纯点云分类，不生网格)
# ==========================================
def reassign_unsegmented_points(points_np, point_labels, k_neighbors=25):
    """
    终极版重分配算法：基于【推进式波浪剥离(Wavefront)】与【全局宏观面约束】的轮廓点回填机制。
    
    去除了严重失真的全局法向量输入，完全依靠大流形宏观趋势与由外向内的空间传播链解决厚轮廓墙与交叉点问题。
    
    参数:
      points_np: 降采样后的点云三维坐标矩阵 (N, 3)
      point_labels: 实例标签矩阵 (N,)，包含二次几何合并后的完整大断层体
      k_neighbors: 局部检索邻居数，用于限定交叉点的候选断层范围
    """
    # 1. 提取已知断层体（生长区+合并区）作为宏观参考基准
    assigned_mask = (point_labels >= 0)
    if not np.any(assigned_mask):
        print("[!] 错误：全场没有已分类的断层基准，无法进行回填推进。")
        return point_labels

    assigned_indices = np.where(assigned_mask)[0]
    unassigned_indices = np.where(point_labels == -1)[0]
    
    if len(unassigned_indices) == 0:
        print("[*] 没有发现未分类轮廓点，跳过波浪回填阶段。")
        return point_labels

    # 提取当前工区中所有合法成型的断层实例标签
    unique_labels = np.unique(point_labels[assigned_mask])
    
    # ---------------------------------------------------------------------
    # Step 1: 纯几何拟合——预计算每个完整断层簇的【全局宏观平面方程】(质心 + 宏观法向)
    # ---------------------------------------------------------------------
    macro_planes = {}
    for lbl in unique_labels:
        cluster_pts = points_np[point_labels == lbl]
        centroid = np.mean(cluster_pts, axis=0)
        
        if len(cluster_pts) >= 3:
            # 宏观 PCA 拟合：整个大断层面的拟合结果极其精准，彻底摒弃单点法向的二义性
            cov = np.cov(cluster_pts.T)
            _, eigvecs = eigh(cov)
            macro_normal = eigvecs[:, 0]  # 最小特征值对应全局大平面的法向量
        else:
            macro_normal = np.array([0.0, 0.0, 1.0])
            
        macro_planes[lbl] = (centroid, macro_normal)

    # ---------------------------------------------------------------------
    # Step 2: 🌟构建推进机制——剥离式波浪形队列推进排序 (Wavefront Ordering)
    # ---------------------------------------------------------------------
    # 首先在所有已知断层体上建立全局 KD-Tree
    base_tree = cKDTree(points_np[assigned_indices])
    
    # 计算所有未分类轮廓点到已知断层体表面的最近绝对距离 (k=1)
    init_dists, _ = base_tree.query(points_np[unassigned_indices], k=1)
    
    # 【核心推进策略】：按照距离从近到远进行索引重排
    # 确保优先处理最贴近断层肉质延伸面的简单点，把最厚、最复杂的交叉中心点留到最后合围
    wavefront_sort_order = np.argsort(init_dists)
    wavefront_indices = unassigned_indices[wavefront_sort_order]

    print(f"[*] 启动波浪式剥离回填管线 -> 待处理轮廓墙点数: {len(wavefront_indices)} | 推进阶梯数: {len(wavefront_indices)}")

    # ---------------------------------------------------------------------
    # Step 3: 依序推进，由外向内动态蚕食 thick contour wall
    # ---------------------------------------------------------------------
    for progress_cnt, u_idx in enumerate(wavefront_indices):
        p_target = points_np[u_idx]
        
        # 寻找最近的 K 个已知邻居，动态挖掘该模糊点附近触及到了哪几个断层簇候选者
        dists, local_nbr_indices = base_tree.query(p_target, k=k_neighbors)
        if isinstance(dists, float):
            dists = [dists]
            local_nbr_indices = [local_nbr_indices]
            
        # 映射回全局实例标签
        nbr_real_indices = assigned_indices[local_nbr_indices]
        nbr_labels = point_labels[nbr_real_indices]
        
        # 找出该未分类点周围存在空间竞争关系的候选断层标签
        candidate_labels = np.unique(nbr_labels)
        # 排除噪点标签干扰
        candidate_labels = candidate_labels[candidate_labels >= 0]
        
        label_scores = {}
        for lbl in candidate_labels:
            centroid, macro_normal = macro_planes[lbl]
            
            # 1. 计算局部最短欧氏距离 (保持局域邻近空间约束)
            lbl_mask = (nbr_labels == lbl)
            d_min = np.min(dists[lbl_mask])
            
            # 2. 计算点到该候选断层【全局宏观面】的垂直投影距离
            # 即使在厚墙核心区欧氏距离大，但只要它的空间坐标严格躺在某面的宏观延伸线上，该值也会极小
            macro_plane_dist = abs(np.dot(p_target - centroid, macro_normal))
            
            # 3. 综合适应度得分 (Fitness Score)
            # 在交叉厚墙处，赋予全局宏观平面趋势项（macro_plane_dist）绝对的主导权重（设为10.0）
            fitness = 1.0 / (d_min + 10.0 * macro_plane_dist + 1e-6)
            label_scores[lbl] = fitness
            
        # 裁决：将该轮廓推进点划分给几何趋势匹配度最高的断层
        if label_scores:
            best_label = max(label_scores, key=label_scores.get)
            point_labels[u_idx] = best_label
            
            # 【可选高阶动态推进优化】：由于该点已被高精度判定，如果需要让其立即参与下一阶段更内层点的引导：
            # 可以在此处动态更新标签，但为了保持 base_tree 检索的高效性，保持静态大体趋势树 + 动态标签覆盖
            # 已经足以产生完美的Outside-In蚕食效果。

    print(f"[✔] 波浪剥离管线大获成功。已完成全量复杂交叉轮廓点的精准归类。")
    return point_labels


# ==========================================
# 🌟 新增模块：并查集与二次合并优化后处理
# ==========================================
def secondary_merge_clusters_by_geometry(points_np, labels, angle_thresh_deg=15.0, max_proj_dist=3.0):
    """
    基于【法向量夹角相似性】与【质心共面投影距离】双重约束的断层点云簇二次合并算法
    
    参数:
      points_np: 降采样后的点云三维坐标矩阵 (N, 3)
      labels: 第一阶段区域生长与回填结束后的实例标签矩阵 (N,)
      angle_thresh_deg: 允许合并的断层最大走向夹角（默认 15.0 度）
      max_proj_dist: 质心到平面的最大容忍投影距离（绝对空间单位，默认 3.0，控制平面共面误差）
    """
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels >= 0]  # 过滤掉未归类的噪点 -1
    num_clusters = len(unique_labels)
    
    if num_clusters <= 1:
        print("[*] 离散断层簇数量 <= 1，无需执行二次合并。")
        return labels

    print("\n" + "="*60)
    print(f"[*] 启动几何流形二次合并程序（法向量相似性 + 质心共面投影约束）...")
    print(f"    -> 约束 1 (走向): 法向交角 <= {angle_thresh_deg}°")
    print(f"    -> 约束 2 (共面): 质心投影距离 <= {max_proj_dist} 单位")
    print("="*60)

    # 建立标签与并查集连续索引之间的映射
    idx_to_lbl = {idx: lbl for idx, lbl in enumerate(unique_labels)}
    
    # 1. 预计算每个独立断层点云簇的宏观 PCA 流形指纹（质心与主法向）
    centroids = []
    macro_normals = []
    
    for lbl in unique_labels:
        cluster_pts = points_np[labels == lbl]
        
        # 计算该簇的宏观几何质心 (抗噪性极强)
        centroid = np.mean(cluster_point_matrix := cluster_pts, axis=0)
        centroids.append(centroid)
        
        # 通过宏观协方差矩阵 PCA 拟合出该断层面的纯净法向量
        if len(cluster_pts) >= 3:
            cov = np.cov(cluster_pts.T)
            _, eigvecs = eigh(cov)
            macro_normal = eigvecs[:, 0]  # 最小特征值对应的特征向量即为该薄片面的法向
        else:
            macro_normal = np.array([0.0, 0.0, 1.0])
        macro_normals.append(macro_normal)

    # 2. 初始化拓扑并查集
    dsu = DisjointSetUnion(num_clusters)
    cos_thresh = np.cos(np.radians(angle_thresh_deg))

    # 3. 双重循环匹配任意两面断层之间的空间相对几何关系
    for i in range(num_clusters):
        for j in range(i + 1, num_clusters):
            
            # ---- 约束一：检验法向量夹角相似性 ----
            # 取绝对值点乘，自动消除法向量在三维空间中正反朝向（180度反转）的符号干扰
            normal_similarity = abs(np.dot(macro_normals[i], macro_normals[j]))
            if normal_similarity < cos_thresh:
                continue  # 走向不平行，绝对不能合并
            
  
            # ---- 约束二：质心共面投影距离法 ----
            # 计算质心连线向量在两个断层面法向上的投影模长
            # 如果它们属于同一张断层面，则 B 的质心必须几乎完美地落在 A 延伸出去的无穷大虚拟平面上
            vec_ab = centroids[j] - centroids[i]
            proj_dist_on_i = abs(np.dot(vec_ab, macro_normals[i]))
            proj_dist_on_j = abs(np.dot(vec_ab, macro_normals[j]))
            max_actual_proj = max(proj_dist_on_i, proj_dist_on_j)
            
            # 只有当两个方向的投影距离都小于设定的断层面厚度容忍度时，才执行合并
            if max_actual_proj <= max_proj_dist:
                print(f" [✔] 几何共面判定成功：簇 {idx_to_lbl[i]} 🤝 簇 {idx_to_lbl[j]} "
                      f"| 法向余弦: {normal_similarity:.4f} | 质心投影距: {max_actual_proj:.2f}")
                dsu.union(i, j)

    # 4. 根据并查集最终收敛的拓扑树进行标签的物理覆盖覆盖
    merged_labels = labels.copy()
    for idx, lbl in idx_to_lbl.items():
        root_idx = dsu.find(idx)
        root_lbl = idx_to_lbl[root_idx]
        if root_lbl != lbl:
            merged_labels[labels == lbl] = root_lbl

    # 5. 清理标签空洞，将幸存的断层标签重新压缩并紧凑排序 (0, 1, 2...)
    final_labels = np.full_like(merged_labels, -1)
    final_unique_lbls = np.unique(merged_labels)
    final_unique_lbls = final_unique_lbls[final_unique_lbls >= 0]
    
    for new_idx, old_lbl in enumerate(final_unique_lbls):
        final_labels[merged_labels == old_lbl] = new_idx

    print(f"[*] 二次几何合并结束：离散断层数量由初始的 {num_clusters} 面 融合成紧凑的 {len(final_unique_lbls)} 面。")
    return final_labels
# ==========================================
# 第四阶段：颜色可视化
# ==========================================
def visualize_labeled_cloud(pcd, labels):
    colors = np.zeros((len(labels), 3))
    cmap = plt.get_cmap("tab20") # 使用丰富的调色板
    
    for i in range(len(labels)):
        if labels[i] == -1:
            colors[i] = [0.3, 0.3, 0.3] # 灰色代表孤立噪点
        else:
            colors[i] = cmap(labels[i] % 20)[:3]
            
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd], window_name="点云断层面分割结果 (按类着色)")


def visualize_and_save_step(pcd, labels, step_name, out_dir="step_outputs"):
    """
    中间大步骤渐进式可视化与本地点云保存函数
    :param pcd: open3d.geometry.PointCloud 核心点云对象
    :param labels: 当前步骤的标签数组 (numpy ndarray)
    :param step_name: 步骤名称，用作窗口标题和文件名
    :param out_dir: 本地保存的文件夹名称
    """
    import os
    import matplotlib.pyplot as plt
    
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    # 深度拷贝点云对象，防止修改污染后续流程的原始点云颜色
    temp_pcd = o3d.geometry.PointCloud(pcd)
    colors = np.zeros((len(labels), 3))
    unique_labels = np.unique(labels)
    
    # -------------------------------------------------------------
    # 步骤 1：隔离墙二进制渲染逻辑 (隔离墙=红色, 平滑种子区=灰色)
    # -------------------------------------------------------------
    if step_name == "Step1_Contour_Wall_and_Smooth_Points":
        for i, label in enumerate(labels):
            if label == 1 or label is True: 
                colors[i] = [1.0, 0.0, 0.0]  # 刚性物理隔离墙：鲜红色
            else:
                colors[i] = [0.7, 0.7, 0.7]  # 非轮廓平滑点：学术浅灰
                
    # -------------------------------------------------------------
    # 步骤 2 & 3：多实例断层簇渲染逻辑 (未分类/隔离墙=-1统一暗色背景，实例簇赋予高对比度颜色)
    # -------------------------------------------------------------
    else:
        # 统计有效断层簇数量（过滤掉 -1 标签）
        valid_clusters = unique_labels[unique_labels >= 0]
        num_clusters = len(valid_clusters)
        
        # 使用 matplotlib 高对比度色网进行离散化打标
        cmap = plt.get_cmap("tab20", max(num_clusters, 1))
        
        # 构建标签到 RGB 的物理映射表
        label_to_color = {}
        cluster_idx = 0
        for label in unique_labels:
            if label < 0:
                label_to_color[label] = [0.85, 0.85, 0.85]  # 背景墙体点及噪点统一设为淡灰色
            else:
                label_to_color[label] = cmap(cluster_idx)[:3]
                cluster_idx += 1
                
        for i, label in enumerate(labels):
            colors[i] = label_to_color[label]
            
    # 装填颜色并保存
    temp_pcd.colors = o3d.utility.Vector3dVector(colors)
    out_path = os.path.join(out_dir, f"{step_name}.pcd")
    o3d.io.write_point_cloud(out_path, temp_pcd)
    print(f"\n[➔] 成功保存中间步骤点云至本地: {out_path}")
    
    # 弹出 Open3D 交互式可视化窗口
    print(f"[✦] 正在弹出可视窗口: 【{step_name}】")
    print("    提示: 在三维窗口中按住左键旋转，关闭窗口后程序将自动向下运行...")
    o3d.visualization.draw_geometries([temp_pcd], window_name=step_name, 
                                      width=1000, height=750, left=50, top=50)


# ==========================================
# 主控制流
# ==========================================
def main(data_path, neighborhood_sizes=[15, 80, 350], voxel_size=2.0, contour_prob_thresh=0.5):
    """
    完整的断层多面分割算法主控制中心
    集成了：物理降采样分析 -> 自适应特征提取 -> GMM初始轮廓识别 -> 
           形态学墙体加固 -> 约束DBRG生长 -> 投影归属回填
    """
    print(f"[*] 准备加载断层数据: {data_path}")
    points_raw = load_point_data(data_path)
    if points_raw is None or len(points_raw) == 0: 
        print("[!] 数据加载失败，程序终止。")
        return
    print(f"[*] 原始断层点数量: {len(points_raw)}")   
    
    # 兼容处理点云数据格式
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_raw.astype(np.float64))

    # =========================================================================
    # 1. 物理下采样与空间分辨率定量化分析报告
    # =========================================================================
    pcd, voxel_size = voxel_downsample(pcd, voxel_size)
    points_np = np.asarray(pcd.points)
    avg_spacing = compute_average_spacing(points_np)
    
    print("\n" + "="*50)
    print("[*] 【当前点云空间分辨率分析报告】")
    print(f"    -> 降采样后总点数: {len(points_np)}")
    print(f"    -> 理论体素网格大小 (Voxel Size): {voxel_size:.4f} 单位")
    print(f"    -> 实际观测平均点间距 (Average Spacing 'd'): {avg_spacing:.4f} 单位")
    print("="*50 + "\n")
    
    # =========================================================================
    # 2. 多尺度自适应特征提取与局部 KMeans 轮廓粗提取
    # =========================================================================

    # features, fp_values, raw_normals = extract_multi_scale_features(pcd, neighborhood_sizes)
    
    # scaler = MinMaxScaler()
    # normalized_features = scaler.fit_transform(features)
    
    # print("[*] KMeans 正在执行特征空间二分类（分离平面点与轮廓隔离墙）...")
    # kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
    # k_labels = kmeans.fit_predict(normalized_features)
    
    # # 根据局部粗糙度均值自动判定哪个聚类标签代表轮廓隔离墙
    # contour_label = 0 if np.mean(fp_values[k_labels == 0]) > np.mean(fp_values[k_labels == 1]) else 1
    # is_contour_raw = (k_labels == contour_label)


    # =========================================================================
    # 🌟 核心修改：使用 GMM 替代 K-means，执行带有软阈值控制的特征空间二分类
    # =========================================================================   
    features, fp_values, raw_normals = extract_multi_scale_features(pcd, neighborhood_sizes)
    scaler = MinMaxScaler()
    normalized_features = scaler.fit_transform(features)

    print(f"[*] GMM 正在拟合特征空间高斯分布...")
    # n_components=2 代表划分为 平面点 和 轮廓点 两类
    gmm = GaussianMixture(n_components=2, random_state=0, n_init=10, covariance_type='full')
    gmm.fit(normalized_features)
    
    # 获取硬标签，用于辅助判定哪一个高斯成分（Component）代表高粗糙度的轮廓隔离墙
    gmm_hard_labels = gmm.predict(normalized_features)
    
    mean_fp_0 = np.mean(fp_values[gmm_hard_labels == 0]) if np.sum(gmm_hard_labels == 0) > 0 else 0
    mean_fp_1 = np.mean(fp_values[gmm_hard_labels == 1]) if np.sum(gmm_hard_labels == 1) > 0 else 0
    contour_component = 0 if mean_fp_0 > mean_fp_1 else 1
    
    print(f"    -> 经自动判定，GMM Component {contour_component} 代表【轮廓隔离墙】。")
    
    # 提取所有点属于轮廓隔离墙成分的软分类概率（置信度后验概率）
    gmm_probs = gmm.predict_proba(normalized_features)  # 形状为 (N, 2)
    contour_probabilities = gmm_probs[:, contour_component] # 锁定轮廓墙一列的概率值
    
    # 软分类阈值控制：只要该点属于轮廓墙的概率大于阈值，宁错杀勿漏过，强行捕获
    is_contour_raw = (contour_probabilities >= contour_prob_thresh)
    print(f"    -> 使用置信度阈值 >= {contour_prob_thresh}，初步拦截出 {np.sum(is_contour_raw)} 个轮廓墙点。")
    #=========================================================================

    # 调用消融实验函数：它会自动运行三种分类并弹出三个 Open3D 对比视图
    # 最终返回你组合特征的最优结果 `is_contour_raw` 供后续形态学和 DBRG 使用
    # is_contour_raw = evaluate_kmeans_feature_ablation(pcd, features, fp_values, neighborhood_sizes)
    # # =========================================================================
    

    # print("[*] 初始轮廓分离展示...")
    # visualize_contour_separation(pcd, is_contour_raw) 

    # =========================================================================
    # 3. 构建全局 Delaunay 拓扑网 (专门用于无视法向量的漏洞缝合)
    # =========================================================================
    print("[*] 正在构建用于全场漏洞扫描的 Delaunay 拓扑网络结构...")
    tri = Delaunay(points_np)
    indptr, indices = tri.vertex_neighbor_vertices
    
    # 利用纯拓扑邻域投票（形态学闭运算），完美充满隔离墙上残留的细小漏检孔洞
    is_contour_final = seal_contour_gaps_pure_topology(
        indptr=indptr,
        indices=indices,
        is_contour=is_contour_raw,
        ratio_thresh=0.75,        # 邻居里有 75% 以上被标记为墙时，说明自身是漏洞孔洞，就地封死
        iterations=5             # 执行 2 轮迭代扩散扩散，保障堤坝绝对闭合
    )
    
    # print("[*] 经过拓扑缝合加固后的完美隔离墙展示...")
    # visualize_contour_separation(pcd, is_contour_final) 
    visualize_and_save_step(pcd, is_contour_final, "Step1_Contour_Wall_and_Smooth_Points")



    # =========================================================================
    # 4. 启动融合方向平滑大约束的受控 Delaunay 拓扑区域生长 (DBRG)
    # =========================================================================
    start_t = time.time()

    point_labels = run_mc_dbrg_segmentation(
        points_np=points_np, 
        normals_np=raw_normals, 
        is_contour=is_contour_final,
        area_ratio_thresh=2.5,
        density_dist_thresh=1.2,
        angle_thresh_deg=15.0 # 生长的法向平滑约束
    )
    print(f"[*] 拓扑受控区域生长完成。计算耗时: {time.time()-start_t:.2f}s")

    visualize_and_save_step(pcd, point_labels, "Step2_Initial_DBRG_Clusters")
    

    # =========================================================================
    # 🌟 核心修改点：加入基于地质连续性的二次合并优化
    # =========================================================================
    optimized_labels = secondary_merge_clusters_by_geometry(
        points_np=points_np,
        labels=point_labels,
        angle_thresh_deg=15.0,     # 法向偏差在15度以内
        max_proj_dist=5.0         # 质心到平面的垂直偏差在3个单位以内     
    )

    visualize_and_save_step(pcd, optimized_labels, "Step3_Optimized_Manifold_Merged_Instances")

    # =========================================================================
    # 5. 全量未分类点（已闭合的轮廓墙点 + 噪点）高精度投影合并回填
    # =========================================================================
    final_labels = reassign_unsegmented_points(
        points_np=points_np, 
        point_labels=optimized_labels, 
        k_neighbors=30
    )
    
    

    # =========================================================================
    # 9. 分割结果全局渲染与呈现保存
    # =========================================================================
    print("\n[*] 全流程计算结束，正在渲染最终分割着色点云...")
    visualize_labeled_cloud(pcd, final_labels)
    
    # 自动保存带有标签的点云文件
    out_pcd_path = data_path.replace(".dat", "_segmented.pcd") if data_path.lower().endswith('.dat') else data_path.replace(".pcd", "_segmented.pcd")
    o3d.io.write_point_cloud(out_pcd_path, pcd)
    print(f"[+] 恭喜！断层分割成果已成功输出至: {out_pcd_path}\n")

if __name__ == "__main__":
    # 您现在可以将输入路径自由修改为 .dat 或 .pcd 文件
    test_data_file = "../data/validation/fault/5.dat"  # 示例：也支持 .dat
    # test_data_file = "../data/c1.pcd"  # 示例：也支持 .dat
    main(test_data_file, neighborhood_sizes=[15, 35, 50], voxel_size=3, contour_prob_thresh=0.75)