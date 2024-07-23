"""
title: EasyNMT Pipeline
author: Felix Boelter
date: 2024-07-11
version: 1.0
license: MIT
description: A pipeline for automatically translating prompts from a specified language to english and back.
requirements: easynmt
"""
from typing import List, Union, Generator, Iterator, Optional
from pydantic import BaseModel
import dspy
from mathgen import Dataset
import requests
import re
def get_last_user_message(messages: List[dict]) -> str:
    for message in reversed(messages):
        if message["role"] == "user":
            if isinstance(message["content"], list):
                for item in message["content"]:
                    if item["type"] == "text":
                        return item["text"]
            return message["content"]
    return None


def get_last_assistant_message(messages: List[dict]) -> str:
    for message in reversed(messages):
        if message["role"] == "assistant":
            if isinstance(message["content"], list):
                for item in message["content"]:
                    if item["type"] == "text":
                        return item["text"]
            return message["content"]
    return None

class MathGen(dspy.Signature):
    """Klassifizierung des Satzes als mathematisches Generierungsproblem oder nicht"""

    sentence = dspy.InputField()
    answer = dspy.OutputField(desc="Klassifizierung eines mathematisches Generierungsproblem zwischen True und False")

class Translate(dspy.Signature):
    """Translate to German"""
    input = dspy.InputField()
    output = dspy.OutputField(desc="The same text but in the German Language")

class Pipeline:
    def __init__(self):
        # Pipeline filters are only compatible with Open WebUI
        # You can think of filter pipeline as a middleware that can be used to edit the form data before it is sent to the OpenAI API.
        # self.type = "filter"

        # Optionally, you can set the id and name of the pipeline.
        # Best practice is to not specify the id so that it can be automatically inferred from the filename, so that users can install multiple versions of the same pipeline.
        # The identifier must be unique across all pipelines.
        # The identifier must be an alphanumeric string that can include underscores or hyphens. It cannot contain spaces, special characters, slashes, or backslashes.
        # self.id = "libretranslate_filter_pipeline"
        self.name = "Mathgen"
        self.ollama = None
        class Valves(BaseModel):
            # List target pipeline ids (models) that this filter will be connected to.
            # If you want to connect this filter to all pipelines, you can set pipelines to ["*"]
            # e.g. ["llama3:latest", "gpt-3.5-turbo"]
            pipelines: List[str] = [""]

            # Assign a priority level to the filter pipeline.
            # The priority level determines the order in which the filter pipelines are executed.
            # The lower the number, the higher the priority.
            priority: int = 0
            OLLAMA_HOST : str
            OLLAMA_MODEL : str
            
        # Initialize
        self.valves = Valves(
            **{
                "pipelines": ["*"],  # Connect to all pipelines
                "OLLAMA_HOST" : "http://ollama:11434",
                "OLLAMA_MODEL": "llama3:70b"
            }
        )

        pass

    async def on_startup(self):
        # This function is called when the server is started.
        print(f"on_startup:{__name__}")
        self.classify_sentence = dspy.Predict(MathGen)
        self.translate_to_german = dspy.Predict(Translate)
        self.df = Dataset("pipelines/school_friendly_data.json")
        pass

    async def on_shutdown(self):
        # This function is called when the server is stopped.
        print(f"on_shutdown:{__name__}")
        pass

    async def on_valves_updated(self):
        # This function is called when the valves are updated.
        pass
    def _update_messages(self, messages):
        # Add system message at the beginning
        system_message = {
            "role": "system",
            "content": f"""Sie sind ein intelligenter deutscher Assistent, dessen Aufgabe es ist, Mathematik-Wortaufgaben für Gymnasiasten zu erstellen, die der beschriebenen Persona entsprechen.
            
            Gehen Sie wie folgt vor:
            1. **Erstellen Sie ein mathematisches Problem:**.
                - Beschreiben Sie auf Deutsch die Persona, die Sie für dieses mathematische Problem verwenden werden.
                - Erstellen Sie ein mathematisches Problem, das der Persona entspricht.
                - Stellen Sie sicher, dass das Problem klar formuliert ist und einen angemessenen Komplexitätsgrad aufweist.
                - Verwenden Sie das Markdown LaTeX Format für die mathematischen Formeln und Symbole, verwenden Sie das Format: $ <Formel> $ oder $$<Formel>$$, achten Sie auf die Leerzeichen.
                - Schreiben Sie alles in umgangssprachlichem Deutsch.

            Gliederung:
            ## 1. **Persona**:
            ## 2. **Wortproblem**:
            ## 3. **Tipps**:
                """
        }
        messages.insert(0, system_message)
        
        return messages

    async def inlet(self, body: dict, user: Optional[dict] = None) -> dict:
        print(f"inlet:{__name__}")
        self.ollama = dspy.OllamaLocal(model=self.valves.OLLAMA_MODEL, base_url=self.valves.OLLAMA_HOST, max_tokens=8000, num_ctx=2048, model_type='chat')
        dspy.configure(lm=self.ollama)
        print(self.ollama.kwargs)
        dspy.settings.experimental = True
        messages = body["messages"]
        user_message = get_last_user_message(messages)
        
        pred = self.classify_sentence(sentence=user_message)
        if pred.answer.lower() == 'true':
            random_persona = self.df.get_sentence()
            new_user_message = user_message.replace('Erstelle einen Titel:', f'Benutze folgende Persona: {random_persona}\n\nErstelle einen Titel:') if 'Erstelle einen Titel:' in user_message else f"{user_message} Benutze folgende Persona: {random_persona}"
            messages[-1]["content"] = new_user_message
            messages = self._update_messages(messages=messages)
        
        return body
    
    async def outlet(self, body: dict, user: Optional[dict] = None) -> dict:
        def convert_latex(text):
            # Regular expression to match single $...$ but not $$...$$
            pattern = r'(?<!\$)\$(?!\$)([^$]+)\$(?!\$)'
            # Replace single $...$ with $$...$$
            return re.sub(pattern, r'$$\1$$', text)
        print(f"outlet:{__name__}")
        messages = body["messages"]

        # translation = self.translate_to_german(input=assistant_message)
        for message in reversed(messages):
            if message["role"] == "assistant":
                message["content"] = convert_latex(message["content"])
                break

        body = {**body, "messages": messages}
        return body

    def pipe(
        self, user_message: str, model_id: str, messages: List[dict], body: dict
    ) -> Union[str, Generator, Iterator]:
        # This is where you can add your custom pipelines like RAG.
        print(f"pipe:{__name__}")
      
        if "user" in body:
            print("######################################")
            print(f'# User: {body["user"]["name"]} ({body["user"]["id"]})')
            print(f"# Message: {user_message}")
            print("######################################")

        try:
            r = requests.post(
                url=f"{self.valves.OLLAMA_HOST}/v1/chat/completions",
                json={**body, "model": self.valves.OLLAMA_MODEL, "options": {
                    "num_ctx" : 2048,
                    "num_gpu": 1,
                    "main_gpu": 0,
                }},
                stream=True,
            )

            r.raise_for_status()

            if body["stream"]:
                return r.iter_lines()
            else:
                return r.json()
        except Exception as e:
            return f"Error: {e}"
    # async def process_text(self, content: str, model: str, ollama_base_url: str) -> str:
    #     url = f"{ollama_base_url}/api/chat"
    #     payload = {
    #         "model": model,
    #         "messages": [
    #             {
    #                 "role": "user",
    #                 "content": content,
    #             }
    #         ]
    #     }

    #     async with aiohttp.ClientSession() as session:
    #         async with session.post(url, json=payload) as response:
    #             if response.status == 200:
    #                 content = []
    #                 async for line in response.content:
    #                     data = json.loads(line)
    #                     content.append(data.get("message", {}).get("content", ""))
    #                 return "".join(content)
    #             else:
    #                 print(f"Failed to process images with LLava, status code: {response.status}")
    #                 return ""

        
    
    # async def outlet(self, body: dict, user: Optional[dict] = None) -> dict:
    #     if "title" in body:
    #         return body

    #     print(f"outlet:{__name__}")

    #     messages = body["messages"]
    #     assistant_message = get_last_assistant_message(messages)
    #     print(f"Assistant message: {assistant_message}")
    #     self.valves.target_assistant = self.valves.source_user
        
    #     # Translate assisstant message
    #     translated_assistant_message = self.model.translate(
    #         assistant_message,
    #         source_lang=self.valves.source_assistant,
    #         target_lang=self.valves.target_assistant
    #     )

    #     print(f"Translated assistant message: {translated_assistant_message}")

    #     for message in reversed(messages):
    #         if message["role"] == "assistant":
    #             message["content"] = translated_assistant_message
    #             break

    #     body = {**body, "messages": messages}
    #     return body


    # print(new_pipeline.ollama.inspect_history(n=1))