from vtkmodules.all import vtkVectorText
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
import pyvista as pv
import numpy as np
import argparse
import os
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

def print_plotter_info(plotter):
    forward = np.array(plotter.camera.focal_point) - np.array(plotter.camera.position)
    forward /= np.linalg.norm(forward)
    # plotter.render()
    print("Camera Forward:", forward)
    print("Camera Position:", plotter.camera.position)
    print("Camera Focal Point:", plotter.camera.focal_point)

    print("Camera Up Vector:", plotter.camera.up)
    # print("Camera View Up:", plotter.camera.view_up)
    # print("Camera View Angle:", plotter.camera.view_angle)
    print()
    
def main(scene_id='0011_00', sparse=False):
    plotter = pv.Plotter(window_size=[1920, 1080])
    ply = f'/Users/zhuruihan/Desktop/llava-3d/data/id_annotated_mesh/scene{scene_id}_sparse.ply'
    prefix = f'/Users/zhuruihan/Desktop/llava-3d/data/scene{scene_id}/scans/scene{scene_id}/pose/'
    view_pose = sorted([prefix + pose_file for pose_file in os.listdir(prefix)], key=lambda x: int(x.split('/')[-1].split('.')[0]))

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
        else:
            raise ValueError("导入的PLY文件不包含颜色数据")
    
    plotter.add_key_event("j", lambda: print_plotter_info(plotter))

    plotter.add_mesh(mesh, scalars='Colors', rgb=True)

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
    # cam.position = np.array([0, 0, 0])
    # cam.focal_point = cam.position + forward
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a PLY file with a given pose matrix.")
    parser.add_argument("--scene_id", type=str, help="scene id", default='0412_00')
    parser.add_argument("--sparse", action='store_true', help="save sparse point cloud")
    # parser.add_argument("--frame_id", type=str, help="frame id", default='80')
    args = parser.parse_args()
    args.scene_id = args.scene_id.replace('scene', '')
    main(scene_id=args.scene_id, sparse=args.sparse)