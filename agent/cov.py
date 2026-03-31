import pyvista as pv
import numpy as np
import argparse
import os
import shortuuid
import re


def extract_patterns(log_text: str):
    """
    解析日志文本中的多个命令
    返回命令对象列表
    """
    commands = []
    patterns = {
        'movement': re.compile(r'(\w+)-movement\+(\d+)'),
        'rotation': re.compile(r'(\w+)-rotation\+(\d+)'),
        'switch': re.compile(r'switch(?:ing)?(?: to view (\d+))?')
    }

    # 查找所有movement命令
    for match in patterns['movement'].finditer(log_text):
        commands.append({
            'type': 'movement',
            'direction': match.group(1),
            'value': int(match.group(2))
        })
    
    # 查找所有rotation命令
    for match in patterns['rotation'].finditer(log_text):
        commands.append({
            'type': 'rotation',
            'direction': match.group(1),
            'value': int(match.group(2))
        })
    
    # 查找所有switch命令
    for match in patterns['switch'].finditer(log_text):
        commands.append({
            'type': 'switch',
            'target': int(match.group(1)) if match.group(1) is not None else None  # 如果没有目标，默认 None
        })
    
    return commands


def create_yellow_sphere(center, radius=0.5, resolution=30):
    sphere = pv.Sphere(# center=center,
                    radius=radius, theta_resolution=resolution, phi_resolution=resolution).translate(center)
    
    # 创建黄色RGBA颜色数组 (R=255, G=255, B=0, A=255)
    n_points = sphere.n_points
    yellow_colors = np.zeros((n_points, 4), dtype=np.uint8)
    yellow_colors[:, 0] = 255  # R通道
    yellow_colors[:, 1] = 255  # G通道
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



class Camera:

    def __init__(self, window_size=[1920, 1080], ply_path=None, pose_path=None, rgb_img_path=None):
        self.view_pose_list = sorted([pose_path + pose_file for pose_file in os.listdir(pose_path)], key=lambda x: int(x.split('/')[-1].split('.')[0]))
        self.view_img_list = sorted([rgb_img_path + rgb_img_file for rgb_img_file in os.listdir(rgb_img_path)], key=lambda x: int(x.split('/')[-1].split('.')[0]))
        self.cur_view_idx = -1
        self.plotter = pv.Plotter(window_size=window_size, off_screen=True)
        self.screen_shot_cnt = 0
        # if on trajectory, screen_shot will return the original RGB image
        # rather than mesh screenshot
        self.on_traj = False
        
        mesh = pv.read(ply_path)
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
        self.plotter.add_mesh(mesh, scalars='Colors', rgb=True)

    def _go_to_camera_view(self, pose):
        '''
        switch to specific view given pose matrix
        '''
        self.on_traj = True

        fix_coord = np.diag([1, -1, -1, 1])  # 坐标轴变换
        pose_fixed = pose @ fix_coord 
        position = pose_fixed[:3, 3]

        R = pose_fixed[:3, :3]
        # right = R[:, 0]
        up = R[:, 1]
        forward = R[:, 2]
        direction = -forward  # 相机看向的方向

        self.plotter.camera.position = position
        self.plotter.camera.focal_point = position + direction
        self.plotter.camera.up = up
        self.plotter.render()

    def switch_view(self):
        '''
        switch to next view
        '''
        self.cur_view_idx = (self.cur_view_idx + 3) % len(self.view_pose_list)
        pose = np.loadtxt(self.view_pose_list[self.cur_view_idx])
        self._go_to_camera_view(pose)
        print("Switching to view:", self.view_pose_list[self.cur_view_idx].split('/')[-1].split('.')[0])

    def switch_to_view(self, idx):
        '''
        switch to specific view given index
        '''
        if idx < 0 or idx >= len(self.view_pose_list):
            raise ValueError("Index out of range")
        self.cur_view_idx = idx
        pose = np.loadtxt(self.view_pose_list[self.cur_view_idx])
        self._go_to_camera_view(pose)
        print("Switching to view:", self.view_pose_list[self.cur_view_idx].split('/')[-1].split('.')[0])

    def switch_view_back(self):
        '''
        switch to previous view
        '''
        self.cur_view_idx = (self.cur_view_idx + len(self.view_pose_list) - 1) % len(self.view_pose_list)
        pose = np.loadtxt(self.view_pose_list[self.cur_view_idx])
        self._go_to_camera_view(self.plotter, pose)
        print("Switching to view:", self.view_pose_list[self.cur_view_idx].split('/')[-1].split('.')[0])

    def move_camera(self, direction):
        '''
        move camera towards specific direction
        '''
        self.on_traj = False

        step_size = 0.4

        cam = self.plotter.camera
        forward = np.array(cam.focal_point) - np.array(cam.position)
        forward /= np.linalg.norm(forward)

        right = np.cross(forward, cam.up)
        right /= np.linalg.norm(right)

        up = np.array(cam.up)

        offset = {
            'a': forward,
            's': -forward,
            'd': -right,
            'f': right,
            'j': up,
            'k': -up
        }.get(direction.lower(), np.zeros(3))

        offset *= step_size
        cam.position = np.array(cam.position) + offset
        cam.focal_point = np.array(cam.focal_point) + offset
        self.plotter.render()

    def rotate_horizontal(self, angle_deg):
        """
        rotate camera horizontally (around Y axis)
        """
        self.on_traj = False

        cam = self.plotter.camera
        pos = np.array(cam.position)
        focal = np.array(cam.focal_point)
        forward = focal - pos

        # 水平旋转：绕 Z 轴旋转 angle_deg 度
        angle_rad = np.radians(angle_deg)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        R = np.array([
            [cos_a, sin_a, 0],
            [-sin_a, cos_a, 0],
            [0,  0, 1]
        ])

        new_forward = R @ forward
        cam.focal_point = pos + new_forward
        self.plotter.render()

    def screen_shot(self, img_dir: str, img_name: str = None):
        '''
        take a screenshot of the current view
        return the screenshot path
        '''
        self.screen_shot_cnt += 1
        if self.on_traj:
            return self.view_img_list[self.cur_view_idx]
        os.makedirs(img_dir, exist_ok=True)
        name = os.path.join(img_dir, f'{self.screen_shot_cnt}.png' if not img_name else f'{img_name}.png')
        self.plotter.screenshot(name)
        return os.path.abspath(name)

    def exec_instruction(self, action: str):
        if 'done' in action.lower():
            answer = action.split('done+')[1].strip() if len(action.split('done+')) > 1 else action.split('done+')[0].strip()
            print(f"Final answer: {answer}")
        else:
            insts = extract_patterns(action)
            move_insts = [inst for inst in insts if inst['type']=='movement']
            rotate_insts = [inst for inst in insts if inst['type']=='rotation']
            switch_insts = [inst for inst in insts if inst['type']=='switch']
            DIRECTION_TO_KEY = {
                "forward": 'a',
                "backward": 's',
                "left": 'd',
                "right": 'f',
                "upward": 'j',
                "downward": 'k'
            }
            for inst in move_insts:
                for _ in range(inst['value']):
                    self.move_camera(DIRECTION_TO_KEY[inst['direction']])
                print(f"Moving camera {inst['direction']} by {inst['value']} steps")

            for inst in rotate_insts:
                angle = inst['value']
                direction = inst['direction']
                angle = -angle if "left" in direction.lower() else angle
                self.rotate_horizontal(angle)
                print(f"Rotating camera by {angle} degrees")
            
            for inst in switch_insts:
                if inst['target'] is not None:
                    self.switch_to_view(inst['target'])
                else:
                    self.switch_view()