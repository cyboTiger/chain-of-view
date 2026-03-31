import os
import argparse
from cluster_utils import *

def main(scene_id='0015_00', sparse=False):
    # 假设您有以下 pose.txt 文件
    prefix = f'/Users/zhuruihan/Desktop/llava-3d/data/{scene_id}/scans/{scene_id}/pose/'
    pose_files = [os.path.join(prefix,pose_files) for pose_files in os.listdir(prefix)]
    pose_files = sorted(pose_files, key=lambda x: int(x.split('/')[-1].split('.')[0]))
    view_ids = list(range(len(pose_files)))
    # 确保每个 pose.txt 文件包含一个 4x4 的相机到世界坐标系矩阵

    # 加载相机位姿
    poses = load_poses(pose_files)
    if not poses:
        print("没有加载到任何有效的相机位姿，程序结束。")
        exit()

    # 计算 view 之间的距离
    distance_matrix = calculate_view_distances(poses)

    # 进行聚类
    threshold_samples = np.linspace(1.0, 10, 10)  # 从 0.1 到 1.0 采样 10 个阈值
    best_clusters, best_score, best_threshold = find_optimal_threshold(distance_matrix, poses, threshold_samples)
    # clusters, best_cluster_num = auto_cluster_views(distance_matrix, view_ids)
    print("Best cluster threshold:", best_threshold)
    print("Best cluster score:", best_score)
    print("Clustering results:")
    for key, value_list in best_clusters.items():
        # formatted_list = ", ".join(str(value_list))
        print(f"{key}: {value_list}")
    # 创建文本网格
    text_meshes = create_text_meshes(best_clusters, poses)

    # 加载您的 ply 文件
    ply = f'/Users/zhuruihan/Desktop/llava-3d/data/{scene_id}/scans/{scene_id}/{scene_id}_vh_clean_2.ply'
    output_dir = '/Users/zhuruihan/Desktop/llava-3d/data/id_annotated_mesh/clustered'  # 替换为您的 ply 文件路径

    # 创建绘图对象
    plotter = pv.Plotter(window_size=[1920, 1080])

    mesh = pv.read(ply)
    # 检查是否包含颜色数据
    if 'Colors' not in mesh.point_data:
        if 'RGBA' in mesh.point_data:
            mesh.point_data['Colors'] = mesh.point_data['RGBA']  # 重命名为Colors
        elif 'RGB' in mesh.point_data:
            mesh.point_data['Colors'] = mesh.point_data['RGB']  # 重命名为Colors
            colors = np.zeros((mesh.n_points, 4), dtype=np.uint8)
            colors[:, :3] = mesh.point_data['RGB'][:, :]  # G通道
            colors[:, 3] = 255  # A通道设为255（完全不透明）
            mesh.point_data['Colors'] = colors
    
    combined = mesh.copy()
    for text_mesh in text_meshes:
        combined += text_mesh
    
    for i, pose in enumerate(pose_files):
        pose = np.loadtxt(pose)
        position, direction = process_pose(pose)

        view_id = create_text_mesh(text=f'{5*i if sparse else i}', position=position)
        combined += view_id

    combined.save(os.path.join(output_dir, f'{scene_id}_sparse.ply' if sparse else f'{scene_id}.ply'))
    # 添加 ply 场景
    plotter.add_mesh(combined, scalars='Colors', rgb=True)
    to_vertical_view(plotter, mesh)
    # 显示场景
    
    plotter.show()
    os.makedirs(os.path.join(output_dir, 'bird-eye'), exist_ok=True)
    plotter.screenshot(os.path.join(output_dir, 'bird-eye', f'{scene_id}_sparse.png' if sparse else f'{scene_id}.png'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize a PLY file with a given pose matrix.")
    parser.add_argument("--scene_id", type=str, help="scene id", default='scene0435_00')
    parser.add_argument("--sparse", action='store_true', help="save sparse point cloud")
    # parser.add_argument("--frame_id", type=str, help="frame id", default='80')
    args = parser.parse_args()
    main(scene_id=args.scene_id, sparse=args.sparse)

    