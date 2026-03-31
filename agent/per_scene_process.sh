#!/bin/bash

# Path to the file containing scene IDs
SCENES_FILE="/home/ruihan/CoV/agent/scanqa_scenes.txt"

# Read each scene from the file
while IFS= read -r scene; do

    echo "analyzing all questions in scene: $scene"
    python multi_agent.py --scene_id "$scene"

done < "$SCENES_FILE"