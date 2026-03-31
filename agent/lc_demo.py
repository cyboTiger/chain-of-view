from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.message import add_messages


import os
import base64
from cov import Camera
from typing import Sequence
from typing_extensions import Annotated, TypedDict
from PIL import Image
import numpy as np
import oss2
import jinja2
import time
import uuid
import datetime
import re

try:
    from oss_config import OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET, OSS_ENDPOINT, OSS_BUCKET_NAME
except ImportError:
    # Fallback to environment variables or default values
    OSS_ACCESS_KEY_ID = os.environ.get("OSS_ACCESS_KEY_ID", "your_access_key_id")
    OSS_ACCESS_KEY_SECRET = os.environ.get("OSS_ACCESS_KEY_SECRET", "your_access_key_secret")
    OSS_ENDPOINT = os.environ.get("OSS_ENDPOINT", "oss-cn-hangzhou.aliyuncs.com")
    OSS_BUCKET_NAME = os.environ.get("OSS_BUCKET_NAME", "your-bucket-name")
    print("Error: oss_config.py not found")

os.environ["OPENAI_API_KEY"]='your_api_key_id'
os.environ["LANGSMITH_TRACING"]="false"

# Aliyun OSS Configuration
OSS_ACCESS_KEY_ID = os.environ.get("OSS_ACCESS_KEY_ID", OSS_ACCESS_KEY_ID)
OSS_ACCESS_KEY_SECRET = os.environ.get("OSS_ACCESS_KEY_SECRET", OSS_ACCESS_KEY_SECRET)
OSS_ENDPOINT = os.environ.get("OSS_ENDPOINT", OSS_ENDPOINT)
OSS_BUCKET_NAME = os.environ.get("OSS_BUCKET_NAME", OSS_BUCKET_NAME)

class OSSUploader:
    def __init__(self, max_retries=3):
        self.auth = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
        self.bucket = oss2.Bucket(self.auth, OSS_ENDPOINT, OSS_BUCKET_NAME)
        self.max_retries = max_retries
        self.custom_domain = ""
        
    def upload_file(self, local_path, remote_path):
        """Upload a file to Aliyun OSS with retry logic"""
        for attempt in range(self.max_retries):
            try:
                result = self.bucket.put_object_from_file(remote_path, local_path)
                if result.status == 200:
                    # print(f"Successfully uploaded {local_path} to OSS as {remote_path}")
                    return True
                else:
                    print(f"Failed to upload {local_path} to OSS. Status: {result.status}")
            except Exception as e:
                print(f"Error uploading file to OSS (attempt {attempt+1}/{self.max_retries}): {str(e)}")
                if attempt == self.max_retries - 1:
                    print("Maximum retry attempts reached. Upload failed.")
                    return False
                time.sleep(1)  # Wait before retrying
        return False
        
    def upload_html(self, html_content, remote_path):
        """Upload HTML content to Aliyun OSS with retry logic"""
        for attempt in range(self.max_retries):
            try:
                result = self.bucket.put_object(remote_path, html_content)
                if result.status == 200:
                    # print(f"Successfully uploaded HTML to OSS as {remote_path}")
                    return True
                else:
                    print(f"Failed to upload HTML to OSS. Status: {result.status}")
            except Exception as e:
                print(f"Error uploading HTML to OSS (attempt {attempt+1}/{self.max_retries}): {str(e)}")
                if attempt == self.max_retries - 1:
                    print("Maximum retry attempts reached. Upload failed.")
                    return False
                time.sleep(1)  # Wait before retrying
        return False
        
    def get_url(self, remote_path):
        """Get the public URL for a file"""
        return f"{self.custom_domain}/{remote_path}"

class HTMLGenerator:
    def __init__(self, session_id):
        self.session_id = session_id
        self.template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI Vision Navigation Session: {{ session_id }}</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 30px; }
                .container { max-width: 1200px; margin: 0 auto; }
                .header { text-align: center; margin-bottom: 30px; }
                .step { margin-bottom: 40px; border: 1px solid #ddd; padding: 20px; border-radius: 5px; }
                .step-header { display: flex; justify-content: space-between; margin-bottom: 15px; }
                .step-number { font-weight: bold; }
                .image-container { text-align: center; }
                img { max-width: 100%; max-height: 600px; border: 1px solid #eee; }
                .caption { margin-top: 15px; padding: 10px; background-color: #f5f5f5; border-radius: 5px; }
                .question { font-size: 1.2em; font-weight: bold; margin-bottom: 20px; }
                .answer { margin-top: 30px; padding: 20px; background-color: #e6f7ff; border-radius: 5px; font-weight: bold; }
                .aieval { margin-top: 30px; padding: 20px; background-color: #16f68d; border-radius: 5px; font-weight: bold; }
                .top-images {
                    margin-bottom: 30px;
                }
                .first-image {
                    text-align: center;
                    margin-bottom: 20px;
                }
                .first-image img {
                    max-width: 100%;
                    max-height: 400px;
                    border: 1px solid #ccc;
                    border-radius: 5px;
                }
                .grid-images {
                    display: flex;
                    justify-content: center;
                    gap: 15px;
                    flex-wrap: wrap;
                }
                .grid-image-item {
                    flex: 1 1 150px;
                    max-width: 200px;
                    text-align: center;
                }
                .grid-image-item img {
                    max-width: 100%;
                    border: 1px solid #ccc;
                    border-radius: 5px;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>AI Vision Navigation Session</h1>
                    <h2>Session ID: {{ session_id }}</h2>
                    <div class="question">Question: {{ question }}</div>
                </div>
                
                <div class="top-images">
                    <h2 style="text-align: center;">Bird eye view</h2>
                    <div class="first-image">
                        <img src="{{ birdeye }}" alt="Top Image 1">
                    </div>
                    <h2 style="text-align: center;">Best 5 views</h2>
                    <div class="grid-images">
                        {% for img_url in best5 %}
                            <div class="grid-image-item">
                                <img src="{{ img_url }}" alt="Top Image">
                            </div>
                        {% endfor %}
                    </div>
                </div>

                {% for step in steps %}
                <div class="step">
                    <div class="step-header">
                        <div class="step-number">Step {{ step.number }}</div>
                        <div class="timestamp">{{ step.timestamp }}</div>
                    </div>
                    <div class="image-container">
                        <img src="{{ step.image_url }}" alt="Step {{ step.number }}">
                    </div>
                    <div class="caption">{{ step.caption }}</div>
                </div>
                {% endfor %}
                
                {% if answer %}
                <div class="answer">
                    Final Answer: {{ answer }}
                </div>
                {% endif %}

                {% for gt in gts %}
                <div class="answer">
                    Ground Truth: {{ gt }}
                </div>
                {% endfor %}

                {% if aieval %}
                <div class="aieval">
                    AI Evaluation: {{ aieval }}
                </div>
                {% endif %}

            </div>
        </body>
        </html>
        """
        self.steps = []
        self.question = ""
        self.answer = ""
        self.gts = []
        self.ai_eval = ""
        self.best5 = []
        self.birdeye = ""
        
    def add_step(self, image_url, caption):
        """Add a step to the HTML"""
        # Convert OSS URL to custom domain URL if needed
        if "oss-ap-southeast-1.aliyuncs.com" in image_url:
            image_url = image_url.replace(
                "https://ziplab-data-worldwide.oss-ap-southeast-1.aliyuncs.com",
                "https://ziplab-data-worldwide-oss.ziplab.co"
            )
        self.steps.append({
            "number": len(self.steps) + 1,
            "image_url": image_url,
            "caption": caption,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        })
        
    def set_question(self, question):
        """Set the question for the session"""
        self.question = question

    def set_gts(self, gts):
            """Set the ground truth for the session"""
            self.gts = gts
    
    def set_answer(self, answer):
        """Set the final answer"""
        self.answer = answer

    def set_ai_eval(self, ai_eval):
        """Set the AI evaluation"""
        self.ai_eval = ai_eval

    def set_best5(self, best5):
        self.best5 = best5

    def set_birdeye(self, birdeye):
        self.birdeye = birdeye
        
    def generate_html(self):
        """Generate the HTML content"""
        template = jinja2.Template(self.template)
        return template.render(
            session_id=self.session_id,
            question=self.question,
            steps=self.steps,
            answer=self.answer,
            gts=self.gts,
            aieval=self.ai_eval,
            best5=self.best5,
            birdeye=self.birdeye
        )

def is_mostly_blank(image_path, threshold=0.9, blank_value=255):
    """
    检测图片是否大部分为空白
    :param image_path: 图片路径
    :param threshold: 空白像素占比阈值，默认
    :param blank_value: 视为空白的像素值(对于灰度图)，RGB则为(255,255,255)
    :return: True如果空白部分超过阈值
    """
    img = Image.open(image_path)
    
    # 转换为numpy数组
    img_array = np.array(img)
    
    # 判断是否为RGB/RGBA图像
    if len(img_array.shape) == 3:
        # 对于彩色图像，检查是否所有通道都是blank_value
        if img_array.shape[2] == 4:  # RGBA图像
            blank_pixels = np.all((img_array[:,:,:3] == blank_value) & (img_array[:,:,3] == 255), axis=2)
        else:  # RGB图像
            blank_pixels = np.all(img_array == blank_value, axis=2)
    else:  # 灰度图像
        blank_pixels = img_array == blank_value
    
    blank_ratio = np.mean(blank_pixels)
    return blank_ratio >= threshold

class ActionState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    image_data: str

class EvalBot:
    def __init__(self, answer: str = None, gts: list = [], question: str = None):
        self.model = ChatOpenAI(
            model="google/gemini-2.0-flash-001",
            # model="gemini-2.5-pro-exp",
            # model_kwargs={"api_endpoint": "https://api.chatapi.it.com/v1"},
            openai_api_base="https://openrouter.ai/api/v1/",
            temperature=0,
        )

        # Define a new graph
        self.workflow = StateGraph(state_schema=MessagesState)
        # Define the (single) node in the graph
        self.workflow.add_edge(START, "model")
        self.workflow.add_node("model", self.call_model)
        # Add memory
        memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=memory)

        # define a config
        self.config = {"configurable": {"thread_id": "abc345"}, 
                        "callbacks": [UsageMetadataCallbackHandler()]}
        
        self.chat_msgs = []
        intro_msg = SystemMessage(
                    f'''                    
                    You are a helpful assistant that can evaluate correctness of an answer to a question compared to ground truths about a 3D scenes.
                    You will be given images of a scene from different viewpoints, a question about that scene, an answer to the question and ground truth for the question.
                    Your goal is to evaluate whether the answer is close or same in meaning to the ground truth.

                    The question is: {question}
                    The answer is: {answer}
                    The ground truths are: {gts}

                    Output 'Correct' if the answer is correct or similar to the ground truth.
                    Otherwise output 'Incorrect'.
                    Then give a detailed explanation of your evaluation.
                    '''
                )
        self.chat_msgs.append(intro_msg)
    def call_model(self, state: ActionState):
        response = self.model.invoke(state["messages"])
        return {"messages": response}

    def invoke(self):
        response = self.app.invoke({"messages": self.chat_msgs}, self.config)
        response["messages"][-1].pretty_print()  # output contains all messages in state
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def get_token_usage(self):
        # Assuming the last message in the state is the model's response
        return self.config["callbacks"][0].usage_metadata  # Adjust this based on your callback implementation

class ViewSelBot:
    def __init__(self, question: str = None, view_ids: list = [], rgb_img_list: list = [], pose_matrix_list: list = []):
        self.model = ChatOpenAI(
            model="google/gemini-2.0-flash-001",
            # model="gemini-2.5-pro-exp",
            # model_kwargs={"api_endpoint": "https://api.chatapi.it.com/v1"},
            openai_api_base="https://openrouter.ai/api/v1/",
            temperature=0,
        )

        # Define a new graph
        self.workflow = StateGraph(state_schema=MessagesState)
        # Define the (single) node in the graph
        self.workflow.add_edge(START, "model")
        self.workflow.add_node("model", self.call_model)
        # Add memory
        memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=memory)

        # define a config
        self.config = {"configurable": {"thread_id": "abc234"}, 
                        "callbacks": [UsageMetadataCallbackHandler()]}
        
        self.chat_msgs = []
        intro_msg = SystemMessage(
                    f'''                    
                    You are a helpful assistant that can answer questions about 3D scenes.
                    You will be given images of a scene from different viewpoints and a question about that scene. 
                    Your goal is to select 5 viewpoint that are most useful for answering the question, and output the viewpoint ids of the 5 viewpoints.

                    VIEWPOINT EXPLORATION:
                    - You should ANALYZE THE CAMERA POSES to determine which views might be most relevant for answering the question.
                    - Base your view selection on the position and orientation data of all available views.
                    - You can follow these strategies for intelligent view selection:
                        1. For questions about specific parts of a scene, choose views whose position and direction vectors indicate they face that area
                        2. For questions about relationships between objects, select views that capture both objects
                        3. Pay attention to the up vector to understand the orientation of each view
                   
                    VIEW SELECTION:
                    - IMPORTANT: You MUST ONLY use view numbers from the provided "Available view IDs" list
                    - The system will provide a list of available view IDs with each image
                    - Choose views based on position/direction data

                    The question is: {question}
                    Available view IDs are: {view_ids}
                    The images are provided together with their view ids by the user.
                    The pose matrices corresponding to view ids are: {pose_matrix_list}
                    Note that each pose matrix is a 4x4 matrix representing the transition matrix from the camera coordinate system to the world coordinate system.

                    Output Format: Type "selected views: A, B, C, D, E;" where A,B,C,D,E are specific view ids
                    '''
                )
        self.chat_msgs.append(intro_msg)

        rgb_img_list = sorted(rgb_img_list, key=lambda x: int(x.split('/')[-1].split('.')[0]))
        for view_id, img_path in enumerate(rgb_img_list):
            with open(img_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
                img_msg = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"This is the image corresponding to view id: {view_id}",
                                },
                                {
                                    "type": "image",
                                    "source_type": "base64",
                                    "data": image_data,
                                    "mime_type": "image/jpeg",
                                },
                            ],
                        }
                self.chat_msgs.append(img_msg)
    def call_model(self, state: ActionState):
        response = self.model.invoke(state["messages"])
        return {"messages": response}

    def invoke(self):
        response = self.app.invoke({"messages": self.chat_msgs}, self.config)
        response["messages"][-1].pretty_print()  # output contains all messages in state
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def get_token_usage(self):
        # Assuming the last message in the state is the model's response
        return self.config["callbacks"][0].usage_metadata  # Adjust this based on your callback implementation

class Chatbot:
    def __init__(self, question: str = None, view_ids: list = [], best5_view_list: dict = {}, pose_matrix_list: list = [], bird_eye_view: str = None):
        self.model = ChatOpenAI(
            model="google/gemini-2.0-flash-001",
            # model="gemini-2.5-pro-exp",
            # model_kwargs={"api_endpoint": "https://api.chatapi.it.com/v1"},
            openai_api_base="https://openrouter.ai/api/v1/",
            temperature=0,
            # max_tokens=None,
            # timeout=None,
            # max_retries=2,
            # other params...
        )

        # self.model = ChatGoogleGenerativeAI(
        #     model="gemini-2.0-flash",
        #     # model="gemini-2.5-pro-exp-03-25",
        #     temperature=0,
        #     max_tokens=None,
        #     timeout=None,
        #     max_retries=2,
        #     # other params...
        # )
        # Define a new graph
        self.workflow = StateGraph(state_schema=MessagesState)
        # Define the (single) node in the graph
        self.workflow.add_edge(START, "model")
        self.workflow.add_node("model", self.call_model)
        # Add memory
        memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=memory)

        # define a config
        self.config = {"configurable": {"thread_id": "abc123"}, 
                        "callbacks": [UsageMetadataCallbackHandler()]}
        
        self.chat_msgs = []
        intro_msg = SystemMessage(
                    f'''                    
                    You are a helpful assistant that can answer questions about 3D scenes.
                    You will be given images from a 3D scene and a question about that scene. 
                    Your goal is to find the answer to the question by exploring different viewpoints and adjusting the camera.

                    VIEWPOINT EXPLORATION:
                    - You will be provided with 5 best camera views and the bird-eye's view in the scene.

                    CAMERA ADJUSTMENT COMMANDS:
                    - Based on the 5 most relevant viewpoints and the bird-eye's view, make viewpoint switch or fine adjustments to better see the target.
                    - For switching between the five viewpoints: switch to view N
                    - where N is the view id (e.g., switch to view 3)
                    - Alternatively, you can switch to bird eye's view by typing: switch to bird-eye-view
                    - For movement: forward-movement+N, backward-movement+N, left-movement+N, right-movement+N, upward-movement+N, or downward-movement+N
                    - For rotation: left-rotation+N or right-rotation+N
                    - Where N is a number (e.g., forward-movement+3, left-rotation+45, upward-movement+10)
                    - IMPORTANT: If a view appears TOO CLOSE to objects, IMMEDIATELY use backward-movement+5 or more to get a better overall perspective
                    - When objects are partially cut off or too close, always move backward before attempting other adjustments
                    - If exploration based on one viewpoint is not enough, you can switch to other 4 views and begin movement and rotation again.

                    VERIFY THE ANSWER:
                    - Before providing your final answer, you MUST verify it with deliberate camera movements
                    - State clearly: "I'm now verifying my answer by..." followed by CAMERA ADJUSTMENT COMMANDS
                    - verification should be limited to within 5 turns in total

                    ANSWERING THE QUESTION:
                    - When you have verified your answer thoroughly, respond with: done+[your answer]
                    - Be precise and thorough in your answer based on what you've observed across multiple views
                    - Your final answer should be COMPREHENSIVE and include relevant details from your exploration
                    - Specifically mention key observations that led to your conclusion
                    - Describe the spatial relationships and object characteristics you observed
                    - If applicable, mention which views provided the most informative perspectives

                    GUIDANCE:
                    1. Plan your exploration strategy based on the position and direction vectors of available views
                    2. When you've seen enough to have a hypothesis, MUST use CAMERA ADJUSTMENT to confirm your answer
                    3. Consider spatial relationships from all the views you've explored before finalizing your answer
                    4. If a view is too close or objects appear cropped at the edges, MOVE BACKWARD first to get a better overall view
                    5. Always perform the verification steps before submitting your final answer
                    6. Maintain memory of the views you've already explored to avoid redundant exploration
                    7. Please give one command at a time. Avoid multiple commands in one turn.

                    The question is: {question}
                    Available view IDs are: {view_ids}
                    The pose matrices corresponding to view ids are: {pose_matrix_list}
                    Note that each pose matrix is a 4x4 matrix representing the transition matrix from the camera coordinate system to the world coordinate system.
                    '''
                )
        self.chat_msgs.append(intro_msg)
        
        # best 5
        for view_id, img_path in best5_view_list.items():
            with open(img_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
                img_msg = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"This is one of the five best images, corresponding to view id: {view_id}",
                                },
                                {
                                    "type": "image",
                                    "source_type": "base64",
                                    "data": image_data,
                                    "mime_type": "image/jpeg",
                                },
                            ],
                        }
                self.chat_msgs.append(img_msg)
        # bird eye
        with open(bird_eye_view, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
            img_msg = {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"This is the image of the scene from bird eye's view for your reference",
                            },
                            {
                                "type": "image",
                                "source_type": "base64",
                                "data": image_data,
                                "mime_type": "image/jpeg",
                            },
                        ],
                    }
            self.chat_msgs.append(img_msg)
        
        self.chat_msgs.append(MessagesPlaceholder(variable_name="messages"))
        self.prompt_template = ChatPromptTemplate.from_messages(self.chat_msgs)

    def call_model(self, state: ActionState):
        prompt = self.prompt_template.invoke(state)
        response = self.model.invoke(prompt)
        return {"messages": response}

    def invoke(self, img_path: str):
        with open(img_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        input_messages = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Here is the provided view image based on your adjustment.",
                                },
                                {
                                    "type": "image",
                                    "source_type": "base64",
                                    "data": image_data,
                                    "mime_type": "image/jpeg",
                                },
                            ],
                        }
        response = self.app.invoke({"messages": input_messages}, self.config)
        response["messages"][-1].pretty_print()  # output contains all messages in state
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def invoke_in_text(self, text: str, img_path: str):
        with open(img_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        input_messages = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": text,
                                },
                                {
                                    "type": "image",
                                    "source_type": "base64",
                                    "data": image_data,
                                    "mime_type": "image/jpeg",
                                },
                            ],
                        }
        response = self.app.invoke({"messages": input_messages}, self.config)
        response["messages"][-1].pretty_print()  # output contains all messages in state
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def get_token_usage(self):
        # Assuming the last message in the state is the model's response
        return self.config["callbacks"][0].usage_metadata  # Adjust this based on your callback implementation


def agent(scene_id: str = "scene0207_00", question_id: str = "val-scene0207-42", question: str = "What is to the left of the oven?", gts = ["refrigerator","cabinets"]):
    # question = "What is above the brown cabinet?"
    print(f"Scene ID: {scene_id}")
    print(f"Question ID: {question_id}")
    print(f"Question: {question}")
    print('================================================================================')
    
    # Create a unique session ID with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{scene_id}_{question_id}_{timestamp}_{uuid.uuid4().hex[:6]}"
    
    # Initialize OSS uploader and HTML generator
    oss_uploader = OSSUploader()
    html_generator = HTMLGenerator(session_id)
    html_generator.set_question(question)
    if gts:
        html_generator.set_gts(gts)
    

    # Create local screenshot directory
    screen_shot_dir = f'/data2/zhang/cov/CoV-main/agent/refined_outputs/{scene_id}/screenshots/{question_id}'
    os.makedirs(screen_shot_dir, exist_ok=True)
    
    # Create local HTML output directory
    html_dir = f'/data2/zhang/cov/CoV-main/agent/refined_outputs/{scene_id}/html/{question_id}'
    html_path_log = os.path.join(f'/data2/zhang/cov/CoV-main/agent/refined_outputs/{scene_id}', 'urls.log')
    os.makedirs(html_dir, exist_ok=True)
    
    # Local HTML path with timestamp
    local_html_path = os.path.join(html_dir, f"session_{timestamp}_{uuid.uuid4().hex[:6]}.html")
    
    
    cam1 = Camera(ply_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/{scene_id}_vh_clean_2.ply', pose_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/pose/',rgb_img_path=f'/data2/zhang/cov/data/{scene_id}/scans/{scene_id}/color/')
    
    selbot = ViewSelBot(question=question, view_ids=list(range(len(cam1.view_pose_list))),rgb_img_list=cam1.view_img_list, pose_matrix_list=[np.loadtxt(pose_path) for pose_path in cam1.view_pose_list])

    selection = selbot.invoke()
    pattern = r"selected views: (\d+), (\d+), (\d+), (\d+), (\d+);"
    match = re.search(pattern, selection)
    sel_views = []
    if match:
        sel_views = match.groups()
    else:
        print("No matching pattern found for 'selected views: '")
    sel_views = [int(sel_view) for sel_view in sel_views]
    sel_view_path_list = {sel_view: cam1.view_img_list[sel_view] for sel_view in sel_views}
    
    # Upload best 5
    remote_best5_path = [f"CoVX_Project/{session_id}/images/best_view_{i}_{int(time.time())}.jpg" for i in sel_view_path_list.keys()]

    upload_success = all([oss_uploader.upload_file(image_path, remote_image_path) for image_path, remote_image_path in zip(sel_view_path_list.values(), remote_best5_path)])
    if upload_success:
        best5_urls = [oss_uploader.get_url(i) for i in remote_best5_path]
    else:
        # If upload fails, use local path instead for HTML
        best5_urls = sel_view_path_list.keys()
        oss_upload_successful = False

    html_generator.set_best5(best5_urls)
    # Track successful uploads
    oss_upload_successful = True
    public_url = None

    # metadata for chatbot
    answer = None
    action_repetition = 0
    prev_action = None
    total_action_cnt = 0
    switch_to_birdeye = False
    ai_eval = None

    # bird eye's view
    for _ in range(20):
        cam1.move_camera('a')
    birdeye_path = cam1.screen_shot(screen_shot_dir)

    remote_birdeye = f"CoVX_Project/{session_id}/images/birdeye_{int(time.time())}.jpg"
    upload_success = oss_uploader.upload_file(birdeye_path, remote_birdeye)
    if upload_success:
        birdeye_url = oss_uploader.get_url(remote_birdeye)
    else:
        # If upload fails, use local path instead for HTML
        birdeye_url = birdeye_path
        oss_upload_successful = False
    html_generator.set_birdeye(birdeye_url)

    chatbot = Chatbot(question=question, view_ids=list(range(len(cam1.view_pose_list))), pose_matrix_list=[np.loadtxt(pose_path) for pose_path in cam1.view_pose_list], best5_view_list=sel_view_path_list, bird_eye_view=birdeye_path)

    while total_action_cnt <= 65:
        image_path = birdeye_path if switch_to_birdeye else cam1.screen_shot(screen_shot_dir)
        switch_to_birdeye = False
        total_action_cnt += 1
        try:
            # Upload screenshot to OSS with timestamp to ensure uniqueness
            remote_image_path = f"CoVX_Project/{session_id}/images/step_{cam1.screen_shot_cnt}_{int(time.time())}.jpg"
            upload_success = oss_uploader.upload_file(image_path, remote_image_path)
            
            if upload_success:
                image_url = oss_uploader.get_url(remote_image_path)
            else:
                # If upload fails, use local path instead for HTML
                image_url = os.path.basename(image_path)
                oss_upload_successful = False
            
            if is_mostly_blank(image_path):
                cam1.switch_view()
                image_path = cam1.screen_shot(screen_shot_dir)
                text = "You are moving to a blank view and I switched back. Please resume from the view I provided and continue to give adjustment instructions or provide answer."
                action = chatbot.invoke_in_text(text=text, img_path=image_path)
            else:
                action = chatbot.invoke(image_path)

            if action == prev_action and 'switch' not in action:
                action_repetition += 1

            if action_repetition >= 10:
                # avoid multiple same movement/rotation 
                print(f'Too many times with action: {action}, changing to another...')
                text = "You have repeated this instruction too many times. Please try to use other instructions to get the proper view or answer the question if you can."
                action = chatbot.invoke_in_text(text=text, img_path=image_path)
                action_repetition = 0

            prev_action = action
                
            # Upload new screenshot after switching view with timestamp
            remote_image_path = f"CoVX_Project/{session_id}/images/step_{cam1.screen_shot_cnt}_{int(time.time())}.jpg"
            upload_success = oss_uploader.upload_file(image_path, remote_image_path)
            
            if upload_success:
                image_url = oss_uploader.get_url(remote_image_path)
            else:
                # If upload fails, use local path instead for HTML
                image_url = os.path.basename(image_path)
                oss_upload_successful = False
                
            # Add step to HTML generator
            html_generator.add_step(image_url, action)
            if "switch to bird-eye-view" in action:
                switch_to_birdeye = True
            else:
                cam1.exec_instruction(action)
            
            if 'done' in action.lower():
                answer = action.split('done+')[1].strip() if len(action.split('done+')) > 1 else action.split('done+')[0].strip()
                html_generator.set_answer(answer)

                evalbot = EvalBot(answer=answer, gts=gts, question=question)
                ai_eval = evalbot.invoke()
                html_generator.set_ai_eval(ai_eval)

                print(f"End!")
                print(f"Token usage: {chatbot.get_token_usage()}")
                break
                
            # Generate and upload HTML after each step
            html_content = html_generator.generate_html()
            
            # Save locally first
            with open(local_html_path, "w") as f:
                f.write(html_content)
            
            if oss_upload_successful:
                remote_html_path = f"CoVX_Project/{session_id}/index_{int(time.time())}.html"
                upload_success = oss_uploader.upload_html(html_content, remote_html_path)
                if not upload_success:
                    oss_upload_successful = False
            
        except Exception as e:
            print(f"Error: {e}")
            break
    
    if answer == None:
        answer = 'exceeds maximum turns'
    # Generate and upload final HTML
    html_content = html_generator.generate_html()
    
    # Always save locally
    with open(local_html_path, "w") as f:
        f.write(html_content)
    print(f"Local HTML saved to: {local_html_path}")
    
    # Try OSS upload for final version if previous uploads were successful
    if oss_upload_successful:
        final_timestamp = int(time.time())
        remote_html_path = f"CoVX_Project/{session_id}/index_{final_timestamp}.html"
        # Also create a copy as index.html for easier access
        remote_index_path = f"CoVX_Project/{session_id}/index.html"
        
        upload_success = oss_uploader.upload_html(html_content, remote_html_path)
        if upload_success:
            # Also upload as index.html
            oss_uploader.upload_html(html_content, remote_index_path)
            public_url = oss_uploader.get_url(remote_html_path)
            print(f"View session results at: {public_url}")
            # Also print the index.html URL
            index_url = oss_uploader.get_url(remote_index_path)
            with open(html_path_log, "a") as f:
                f.write(f'{question_id}: {index_url}\n')
            print(f"Local HTML saved to: {local_html_path}")
            print(f"View latest results at: {index_url}")
    
    return answer or 'null', cam1.screen_shot_cnt, public_url or local_html_path, ai_eval or "incorrect"

if __name__ == "__main__":
    agent()