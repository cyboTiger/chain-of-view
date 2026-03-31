from agent.cov import Camera
import os
def main(scene_id: str, screen_shot_dir: str):
    cam1 = Camera(ply_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/{scene_id}_vh_clean_2.ply', pose_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/pose/',rgb_img_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/color/')
    screen_shot_dir = os.path.join(screen_shot_dir, scene_id)
    for _ in range(20):
            # bird eye's view
            cam1.move_camera('a')
    cam1.screen_shot(screen_shot_dir)

if __name__ == "__main__":
    scene_list = []
    screen_shot_dir = '/data2/zhang/cov/CoV-main/bird-view'
    with open('/data2/zhang/cov/CoV-main/agent/scanqa_scenes.txt', 'r') as f:
        for line in f:
            line = line.strip()
            if line != '':
                scene_list.append(line)
    for scene in scene_list:
        main(scene_id=scene, screen_shot_dir=screen_shot_dir)
    print(f'Bird-eye view generation done!\nStored in {screen_shot_dir}')

