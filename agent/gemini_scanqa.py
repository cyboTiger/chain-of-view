from cov import Camera
from google import genai
from google.genai import types
import base64  # For encoding image data

import pyvista as pv
import numpy as np
import argparse
import os
import shortuuid

client = genai.Client(api_key='')

def generate_llm_response(prompt, image_path):
    """Generates a response from the LLM with the given prompt and image."""
    with open(image_path, 'rb') as f:
      img_bytes = f.read()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[
            prompt,
            types.Part.from_bytes(
                data=img_bytes,
                mime_type='image/png'
            )
        ]
    )
    return response.text.strip()

def user_interaction(scene_id="scene0011_00", question="Where does the trash can sit in the kitchen?"):
    """
    Handles the multi-turn user-LLM interaction.
    """
    camera = Camera(ply_path=f'/workspaces/{scene_id}/{scene_id}_vh_clean_2.ply', pose_path=f'/workspaces/{scene_id}/pose/')
    camera.switch_to_view(59)
    while True:
        image_path = camera.screen_shot()
        try:
            prompt = \
            f'''
            Question: {question}
            Based on this image, what perspective adjustment should I make to answer the question? 
            Please provide a single instruction in the format: 
            [forward/backward/left/right/upward/downward]-movement+[number of steps] or [left/right]-rotation+[angle].

            for example: forward-movement+5, left-rotation+30
            
            If no further action is needed, output done+[the answer to the question].

            You should keep giving instructions or exploring until you are able to answer the question.
            '''
            action = generate_llm_response(prompt, image_path)
            print(f"\n\nLLM suggests: {action}")

            if 'done' in action.lower():
                print(f"LLM answer: {action.split('+')[1].strip()}")
                break
            elif "movement +" in action:
                direction, steps_str = action.split("movement +")
                steps = int(steps_str.strip())
                if "forward" in direction:
                    for _ in range(steps):
                        camera.move_camera('a')
                elif "backward" in direction:
                    for _ in range(steps):
                        camera.move_camera('s')
                elif "left" in direction:
                    for _ in range(steps):
                        camera.move_camera('d')
                elif "right" in direction:
                    for _ in range(steps):
                        camera.move_camera('f')
                elif "upward" in direction:
                    for _ in range(steps):
                        camera.move_camera('j')
                elif "downward" in direction:
                    for _ in range(steps):
                        camera.move_camera('k')
                print(f"Moving camera {direction.strip()} by {steps} steps")
            elif "rotation +" in action:
                direction, angle_str = action.split("rotation +")
                angle = int(angle_str.strip())
                print(f"Rotating camera by {angle} degrees")
                camera.rotate_horizontal(angle)
        except FileNotFoundError:
            print(f"Error: Image file not found at {image_path}")
        except Exception as e:
            print(f"An error occurred: {e}")
        
        input("Move to the next view? (Press Enter to continue)")

if __name__ == "__main__":
    user_interaction()