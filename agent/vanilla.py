from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.message import add_messages

from tqdm import tqdm
import os
import base64
from cov import Camera
from typing import Sequence
from typing_extensions import Annotated, TypedDict
from PIL import Image
import numpy as np
import json
import random
import argparse

os.environ["OPENAI_API_KEY"]='your-api-key'
os.environ["LANGSMITH_TRACING"]="false"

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
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def get_token_usage(self):
        # Assuming the last message in the state is the model's response
        return self.config["callbacks"][0].usage_metadata  # Adjust this based on your callback implementation

class Answerbot:
    def __init__(self, question: str = None, img_path_list: list = []):
        self.model = ChatOpenAI(
            model="openai/gpt-4o-2024-11-20",
            # model="gemini-2.5-pro-exp",
            # model_kwargs={"api_endpoint": "https://api.chatapi.it.com/v1"},
            openai_api_base="https://openrouter.ai/api/v1/",
            temperature=0,
            # max_tokens=None,
            # timeout=None,
            # max_retries=2,
            # other params...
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
        self.config = {"configurable": {"thread_id": "ab123"}, 
                        "callbacks": [UsageMetadataCallbackHandler()]}
        
        self.chat_msgs = []
        intro_msg = SystemMessage(
                    f'''                    
                    You are a helpful assistant that can answer questions about 3D scenes.
                    You will be given images from a 3D scene and a question about that scene. 
                    Your goal is to find the answer to the question based on the images of the scene.

                    The question is: {question}
                    The images will be provide by the user below.
                    
                    '''
                )
        self.chat_msgs.append(intro_msg)
        
        for img_path in img_path_list:
            with open(img_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
                img_msg = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": 'Here is one of the images of the scene',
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
        self.prompt_template = ChatPromptTemplate.from_messages(self.chat_msgs)

    def call_model(self, state: ActionState):
        prompt = self.prompt_template.invoke(state)
        response = self.model.invoke(prompt)
        return {"messages": response}

    def invoke(self):
        query = 'Please give your answer:'
        input_messages = [HumanMessage(query)]
        response = self.app.invoke({"messages": input_messages}, config=self.config)
        content = response["messages"][-1].content
        return content.split('</think>')[1] if '</think>' in content else content
    
    def get_token_usage(self):
        # Assuming the last message in the state is the model's response
        return self.config["callbacks"][0].usage_metadata  # Adjust this based on your callback implementation


def agent(scene_id: str = "scene0207_00", question_id: str = "val-scene0207-42", question: str = "What is to the left of the oven?", gts = ["refrigerator","cabinets"]):
    # question = "What is above the brown cabinet?"
    
    # Create local screenshot directory
    screen_shot_dir = f'/home/ruihan/CoV/agent/refined_outputs/{scene_id}/screenshots/{question_id}'
    os.makedirs(screen_shot_dir, exist_ok=True)
    
    prefix = f'/home/ruihan/data/{scene_id}/scans/{scene_id}/color'
    img_path_list = [os.path.join(prefix, f) for f in os.listdir(prefix)]
    random_view_list = random.sample(img_path_list, 7)

    bot1 = Answerbot(question=question, img_path_list=random_view_list)
    ans = bot1.invoke()
    bot2 = EvalBot(answer=ans, gts=gts, question=question)
    ai_eval = bot2.invoke()

    output_file = '/home/ruihan/CoV/agent/vanilla_outputs/gemini.json'
    output_info = {
        'scene_id': scene_id,
        'question_id': question_id,
        'question': question,
        'pred_ans': ans,
        'gts': gts,
        'model_name': "google/gemini-2.0-flash-001",
        'ai_eval': ai_eval
    }
    with open(output_file, 'a') as f:
        f.write(json.dumps(output_info, indent=4) + ',')
    return ans, ai_eval

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--resume", action='store_true', help="resume from exception")
    args = parser.parse_args()


    output_file = '/home/ruihan/CoV/agent/vanilla_outputs/gemini.json'
    if not args.resume:
        with open(output_file, 'w') as f:
            f.write('[')
    question_file = '/home/ruihan/CoV/agent/ScanQA_v1.0_val.json'
    stat_file = '/home/ruihan/CoV/agent/vanilla_outputs/stat_gemini.txt'
    data = json.load(open(question_file, 'r'))
    total = 0
    correct = 0
    if args.resume:
        with open(stat_file, 'r') as f:
            correct, total = f.readline().replace('correct/total: ','').split('=')[0].split('/')
            correct, total = int(correct), int(total)
    for i, item in tqdm(enumerate(data)):
        if i+1 <= total:
            continue
        scene_id = item['scene_id']
        question = item['question']
        question_id = item['question_id']
        gts = item['answers']

        ans, ai_eval = agent(scene_id=scene_id, question_id=question_id, question=question, gts=gts)
        
        total += 1
        correct += ('incorrect' not in ai_eval.lower())

        with open(stat_file, 'w') as f:
            f.write(f'correct/total: {correct}/{total}={correct/total}\n')