from vtkmodules.all import vtkVectorText
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
import pyvista as pv
import numpy as np
import argparse
import os

def create_text_mesh(text, position=(0, 0, 0), scale=0.1, rgb=(255, 0, 255)):
    # 1. 创建文本几何体
    vec_text = vtkVectorText()
    vec_text.SetText(text)
    vec_text.Update()

    # offset_x = position[0] + np.random.uniform(-0.03, 0.03)
    # offset_y = position[1] + np.random.uniform(-0.03, 0.03)
    # offset_z = position[2] + 0.05  # 提高一点
    # text_position = position + (offset_x, offset_y, offset_z)
    text_position = position

    # # 2. 创建旋转变换
    # rotate_transform = vtkTransform()
    # rotate_transform.RotateX(90)  # 绕X轴旋转90度，使文本竖直

    # # 3. 将旋转变换应用到文本几何体
    # rotate_filter = vtkTransformPolyDataFilter()
    # rotate_filter.SetInputConnection(vec_text.GetOutputPort())
    # rotate_filter.SetTransform(rotate_transform)
    # rotate_filter.Update()

    # 4. 平移 & 缩放
    transform = vtkTransform()
    transform.Translate(*text_position)
    transform.Scale(scale, scale, scale)
    
    trans_filter = vtkTransformPolyDataFilter()
    trans_filter.SetInputConnection(vec_text.GetOutputPort())
    # trans_filter.SetInputConnection(rotate_filter.GetOutputPort()) # 使用旋转后的输出
    trans_filter.SetTransform(transform)
    trans_filter.Update()
    
    # text mesh
    result = pv.wrap(trans_filter.GetOutput())

    # render as color
    n_points = result.n_points
    color = np.zeros((n_points, 4), dtype=np.uint8)
    r,g,b = rgb
    color[:, 0] = r  # r通道
    color[:, 1] = g  # g通道
    color[:, 2] = b  # b通道
    color[:, 3] = 255  # Alpha通道
    result.point_data['Colors'] = color

    return result
def create_yellow_sphere(center, radius=0.5, resolution=30, is_first=False):
    sphere = pv.Sphere(# center=center,
                    radius=radius, theta_resolution=resolution, phi_resolution=resolution).translate(center)
    
    # 创建黄色RGBA颜色数组 (R=255, G=255, B=0, A=255)
    n_points = sphere.n_points
    yellow_colors = np.zeros((n_points, 4), dtype=np.uint8)
    yellow_colors[:, 0] = 255  # R通道
    yellow_colors[:, 1] = 255 if not is_first else 0  # G通道
    yellow_colors[:, 3] = 255  # A通道
    
    sphere.point_data['Colors'] = yellow_colors
    return sphere

def create_green_line(a, b):
    line = pv.Line(a, b)
    
    # 创建黄色RGBA颜色数组 (R=255, G=255, B=0, A=255)
    n_points = line.n_points
    colors = np.zeros((n_points, 4), dtype=np.uint8)
    colors[:, 1] = 255  # G通道
    colors[:, 3] = 255  # A通道
    
    line.point_data['Colors'] = colors
    return line

def create_blue_arrow(start, direction):
    arrow = pv.Arrow(
            start=start,
            direction=direction,
            scale=0.25,
            shaft_radius=0.02,
            tip_radius=0.04,
            tip_length=0.3
    )
    n_points = arrow.n_points
    colors = np.zeros((n_points, 4), dtype=np.uint8)
    colors[:, 1] = 255
    colors[:, 2] = 255 
    colors[:, 3] = 255  # A通道设为255（完全不透明）
    arrow.point_data['Colors'] = colors
    
    return arrow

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


def main(scene_id='0011_00', sparse=False):
    ply = f'/Users/zhuruihan/Desktop/llava-3d/data/scene{scene_id}/scans/scene{scene_id}/scene{scene_id}_vh_clean_2.ply'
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
    
    plotter = pv.Plotter(window_size=[1920, 1080])
    combined = mesh.copy()
    pose_folder = f'/Users/zhuruihan/Desktop/llava-3d/data/scene{scene_id}/scans/scene{scene_id}/pose/'
    prev = None

    frame_list = sorted(os.listdir(pose_folder), key=lambda x: int(x.split('.')[0]))
    sparse_frame_list = [frame_list[i] for i in range(0, len(frame_list), 5)]
    using_frame_list = sparse_frame_list if sparse else frame_list
    for i, frame in enumerate(using_frame_list):
        pose = f'/Users/zhuruihan/Desktop/llava-3d/data/scene{scene_id}/scans/scene{scene_id}/pose/{frame}'
        pose = np.loadtxt(pose)
        # position, direction = process_pose(pose)
        position, direction = process_pose(pose)

        # # line
        # if prev is not None:
        #     line = create_green_line(prev, position)
        #     tube = line.tube(radius=0.006)
        #     combined += tube

        # # anchor
        # anchor = create_yellow_sphere(center=position, radius=0.05, is_first=(i==0))
        # combined += anchor

        # # direction arrow 
        # arrow = create_blue_arrow(start=position, direction=direction)
        # combined += arrow

        view_id = create_text_mesh(text=f'{5*i if sparse else i}', position=position)
        combined += view_id

        prev = position

        # plotter.add_point_labels([position], [f'{i}'], font_size=100, point_size=10, text_color='red',shape_color='white', shape_opacity=0.7, render_points_as_spheres=True, always_visible=True, shadow=True,)

    # 设置相机
    output_dir = f'/Users/zhuruihan/Desktop/llava-3d/data/id_annotated_mesh'
    os.makedirs(output_dir, exist_ok=True)
    combined.save(os.path.join(output_dir, f'scene{args.scene_id}_sparse.ply' if args.sparse else f'scene{args.scene_id}.ply'), texture='Colors')

    # plotter.add_mesh(combined, scalars='Colors', rgb=True)
    
    # plotter.show()
    # plotter.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a PLY file with a given pose matrix.")
    parser.add_argument("--scene_id", type=str, help="scene id", default='0015_00')
    parser.add_argument("--sparse", action='store_true', help="save sparse point cloud")
    # parser.add_argument("--frame_id", type=str, help="frame id", default='80')
    args = parser.parse_args()

    args.scene_id = args.scene_id.replace('scene', '')
    main(scene_id=args.scene_id, sparse=args.sparse)