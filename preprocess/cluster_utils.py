from viewid_generator import create_text_mesh
import numpy as np
import pyvista as pv
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import pdist, squareform

def process_pose(pose):
    fix_coord = np.diag([1, -1, -1, 1])  # 坐标轴变换
    pose_fixed = pose @ fix_coord 
    position = pose_fixed[:3, 3]

    R = pose_fixed[:3, :3]
    # right = R[:, 0]
    # up = R[:, 1]
    forward = R[:, 2]
    direction = -forward  # 相机看向的方向

    return position, direction

def cluster_by_distance_threshold(distance_matrix, distance_threshold):
    """
    使用给定的距离阈值进行层次聚类。

    Args:
        distance_matrix (numpy.ndarray): view 之间的距离矩阵。
        distance_threshold (float): 聚类的距离阈值。

    Returns:
        numpy.ndarray: 聚类标签。
    """
    if distance_matrix.size == 0:
        return np.array([])

    clustering = AgglomerativeClustering(
        n_clusters=None,  # 当设置 distance_threshold 时，n_clusters 必须为 None
        linkage='average',
        distance_threshold=distance_threshold
    )
    labels = clustering.fit_predict(distance_matrix)
    return labels

def evaluate_clustering(distance_matrix, labels):
    """
    评估聚类结果，返回轮廓系数。

    Args:
        distance_matrix (numpy.ndarray): view 之间的距离矩阵。
        labels (numpy.ndarray): 聚类标签。

    Returns:
        float: 轮廓系数，如果只有一个或零个簇，则返回 -1。
    """
    if len(np.unique(labels)) > 1:
        return silhouette_score(distance_matrix, labels)
    else:
        return -1

def find_optimal_threshold(distance_matrix, poses, threshold_samples):
    """
    采样不同的距离阈值，找到最优的聚类方案。

    Args:
        distance_matrix (numpy.ndarray): view 之间的距离矩阵。
        poses (dict): 包含 view id 和对应的 4x4 位姿矩阵的字典。
        threshold_samples (list of float): 要尝试的距离阈值列表。

    Returns:
        tuple: 包含最佳聚类结果字典和最佳轮廓系数。
    """
    best_clusters = {}
    best_silhouette_score = -2  # 初始化为一个更差的值
    best_threshold = None

    for threshold in threshold_samples:
        labels = cluster_by_distance_threshold(distance_matrix, threshold)
        silhouette = evaluate_clustering(distance_matrix, labels)
        print(f"距离阈值: {threshold}, 轮廓系数: {silhouette}, 聚类数量: {len(np.unique(labels))}")

        if silhouette > best_silhouette_score:
            best_silhouette_score = silhouette
            best_threshold = threshold
            best_clusters = {}
            alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            for i, label in enumerate(labels):
                cluster_label = alphabet[label % len(alphabet)]
                if cluster_label not in best_clusters:
                    best_clusters[cluster_label] = []
                view_id = list(poses.keys())[i]
                best_clusters[cluster_label].append(view_id)

    print(f"\n最佳距离阈值: {best_threshold}, 最佳轮廓系数: {best_silhouette_score}")
    return best_clusters, best_silhouette_score, best_threshold

def load_poses(pose_file_paths):
    """
    加载 pose.txt 文件中的相机位姿。

    Args:
        pose_file_paths (list of str): pose.txt 文件的路径列表。

    Returns:
        dict: 一个字典，键为 view 的 id (从 0 开始的索引)，值为 4x4 的相机到世界坐标系矩阵。
    """
    poses = {}
    for i, path in enumerate(pose_file_paths):
        try:
            pose = np.loadtxt(path)
            if pose.shape == (4, 4):
                poses[i] = pose
            else:
                print(f"警告: 文件 {path} 的格式不正确，跳过。")
        except FileNotFoundError:
            print(f"警告: 文件 {path} 未找到，跳过。")
        except Exception as e:
            print(f"警告: 读取文件 {path} 时发生错误: {e}，跳过。")
    return poses

def calculate_view_distances(poses):
    """
    计算不同 view 之间的距离。这里我们使用相机位置之间的欧氏距离作为度量。

    Args:
        poses (dict): 包含 view id 和对应的 4x4 位姿矩阵的字典。

    Returns:
        numpy.ndarray: 一个对称的距离矩阵，shape 为 (n_views, n_views)。
    """
    num_views = len(poses)
    if num_views < 2:
        return np.array([])

    positions = np.array([pose[:3, 3] for pose in poses.values()])
    distances = pdist(positions)  # 计算所有成对的欧氏距离
    distance_matrix = squareform(distances)  # 将距离向量转换为方阵

    return distance_matrix

def auto_cluster_views(distance_matrix, view_ids, min_clusters=2, max_clusters=10):
    """
    自动确定聚类数量并进行聚类 (移除 'affinity' 参数).

    Args:
        distance_matrix (numpy.ndarray): view 之间的距离矩阵。
        poses (dict): 包含 view id 和对应的 4x4 位姿矩阵的字典。
        min_clusters (int): 最小聚类数量。
        max_clusters (int): 最大聚类数量。

    Returns:
        dict: 一个字典，键为聚类标签 (大写字母)，值为包含该类中所有 view 的 id 的列表，
              以及最佳的聚类数量。
    """
    if distance_matrix.size == 0:
        return {}, 0

    best_n_clusters = -1
    best_labels = None
    best_score = -1  # 初始化为一个较差的值

    for n_clusters in range(min_clusters, max_clusters + 1):
        if n_clusters > distance_matrix.shape[0]:  # 聚类数量不能超过样本数量
            break
        clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='average')
        labels = clustering.fit_predict(distance_matrix)

        # 计算评估指标 (这里使用轮廓系数作为示例)
        if len(np.unique(labels)) > 1:  # 至少需要两个簇才能计算轮廓系数
            score = silhouette_score(distance_matrix, labels)
            # print(f"聚类数量: {n_clusters}, 轮廓系数: {score}")
            if score > best_score:
                best_score = score
                best_n_clusters = n_clusters
                best_labels = labels

    if best_labels is None:
        print("无法找到有效的聚类，返回单个簇。")
        # 如果没有找到有效的聚类 (例如，样本数量太少)，则将所有 view 归为一类
        best_n_clusters = 1
        best_labels = np.zeros(distance_matrix.shape[0], dtype=int)

    clusters = {}
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for i, label in enumerate(best_labels):
        cluster_label = alphabet[label % len(alphabet)]
        if cluster_label not in clusters:
            clusters[cluster_label] = []
        view_id = view_ids[i]
        clusters[cluster_label].append(view_id)

    return clusters, best_n_clusters

def cluster_views(distance_matrix, n_clusters, view_ids, sparse=False):
    """
    使用层次聚类方法对 view 进行聚类。

    Args:
        distance_matrix (numpy.ndarray): view 之间的距离矩阵。
        n_clusters (int): 期望的聚类数量。
        view_ids (list of int): view 的 id 列表。
        sparse (bool, optional): 是否使用稀疏距离矩阵。默认为 False。

    Returns:
        dict: 一个字典，键为聚类标签 (大写字母)，值为包含该类中所有 view 的 id 的列表。
    """
    if distance_matrix.size == 0:
        return {}

    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='average')
    labels = clustering.fit_predict(distance_matrix)

    clusters = {}
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for i, label in enumerate(labels):
        cluster_label = alphabet[label % len(alphabet)]  # 使用字母作为聚类标签
        if cluster_label not in clusters:
            clusters[cluster_label] = []
        # 找到与当前标签对应的 view 的 id
        view_id = view_ids[i]
        clusters[cluster_label].append(view_id)

    return clusters

def create_text_meshes(clusters, poses):
    """
    为每个聚类创建一个文本网格，放置在聚类中心附近。

    Args:
        clusters (dict): 聚类结果字典。
        poses (dict): 包含 view id 和对应的 4x4 位姿矩阵的字典。

    Returns:
        list of pyvista.PolyData: 包含所有聚类标签文本网格的列表。
    """
    text_meshes = []
    for label, view_ids in clusters.items():
        # 计算该聚类中所有 view 位置的平均值作为文本放置的位置
        cluster_positions = [poses[view_id][:3, 3] for view_id in view_ids]
        center = np.mean(cluster_positions, axis=0)

        # 创建文本网格
        text_mesh = create_text_mesh(label, position=center + np.array([0, 0, 0.1]), scale=0.3, rgb=(0, 255, 255)) # cyan色，稍微向上偏移以避免遮挡
        text_meshes.append(text_mesh)
    return text_meshes

def to_vertical_view(plotter, mesh):
    cam = plotter.camera
    forward = np.array(cam.focal_point) - np.array(cam.position)
    forward /= np.linalg.norm(forward)

    center = mesh.center
    distance = 12  # 你可以动态设置
    position = (center[0], center[1], center[2] + distance)

    # 焦点就是中心
    focal_point = center
    up_vector = (0, 1, 0)  # 改变这里的方向来调整文字的方向感
    plotter.camera_position = [position, focal_point, up_vector]

