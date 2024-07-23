"""
title: EasyNMT Pipeline
author: Felix Boelter
date: 2024-07-11
version: 1.0
license: MIT
description: A pipeline for automatically translating prompts from a specified language to english and back.
requirements: easynmt
"""

from typing import List, Optional
from pydantic import BaseModel
from easynmt import EasyNMT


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



class Pipeline:
    def __init__(self):
        # Pipeline filters are only compatible with Open WebUI
        # You can think of filter pipeline as a middleware that can be used to edit the form data before it is sent to the OpenAI API.
        self.type = "filter"

        # Optionally, you can set the id and name of the pipeline.
        # Best practice is to not specify the id so that it can be automatically inferred from the filename, so that users can install multiple versions of the same pipeline.
        # The identifier must be unique across all pipelines.
        # The identifier must be an alphanumeric string that can include underscores or hyphens. It cannot contain spaces, special characters, slashes, or backslashes.
        # self.id = "libretranslate_filter_pipeline"
        self.name = "EasyNMT Translate Filter"
        
        class Valves(BaseModel):
            # List target pipeline ids (models) that this filter will be connected to.
            # If you want to connect this filter to all pipelines, you can set pipelines to ["*"]
            # e.g. ["llama3:latest", "gpt-3.5-turbo"]
            pipelines: List[str] = [""]

            # Assign a priority level to the filter pipeline.
            # The priority level determines the order in which the filter pipelines are executed.
            # The lower the number, the higher the priority.
            priority: int = 0
            
            # Source and target languages
            # User message will be translated from source_user to target_user
            source_user: Optional[str] = "auto"
            target_user: Optional[str] = "en"

            source_assistant: Optional[str] = "en"
            target_assistant: Optional[str] = "auto"

        # Initialize
        self.valves = Valves(
            **{
                "pipelines": ["llama3:latest"],  # Connect to all pipelines
            }
        )
        self.model = None

        pass

    async def on_startup(self):
        # This function is called when the server is started.
        print(f"on_startup:{__name__}")
        self.model = EasyNMT('opus-mt', device='cpu')
        self.model.translate('This is a sentence we want to translate to German', target_lang='de')
        pass

    async def on_shutdown(self):
        # This function is called when the server is stopped.
        print(f"on_shutdown:{__name__}")
        pass

    async def on_valves_updated(self):
        # This function is called when the valves are updated.
        pass

    async def inlet(self, body: dict, user: Optional[dict] = None) -> dict:
        print(f"inlet:{__name__}")

        messages = body["messages"]
        user_message = get_last_user_message(messages)

        print(f"User message: {user_message}")
        self.valves.source_user = self.model.language_detection(user_message)
        
        # Translate user message
        translated_user_message = self.model.translate(
            user_message,
            source_lang=self.valves.source_user,
            target_lang=self.valves.target_user
        )

        print(f"Translated user message: {translated_user_message}")

        for message in reversed(messages):
            if message["role"] == "user":
                message["content"] = translated_user_message
                break

        body = {**body, "messages": messages}
        return body

    async def outlet(self, body: dict, user: Optional[dict] = None) -> dict:
        if "title" in body:
            return body

        print(f"outlet:{__name__}")

        messages = body["messages"]
        assistant_message = get_last_assistant_message(messages)
        print(f"Assistant message: {assistant_message}")
        self.valves.target_assistant = self.valves.source_user
        
        # Translate assisstant message
        translated_assistant_message = self.model.translate(
            assistant_message,
            source_lang=self.valves.source_assistant,
            target_lang=self.valves.target_assistant
        )

        print(f"Translated assistant message: {translated_assistant_message}")

        for message in reversed(messages):
            if message["role"] == "assistant":
                message["content"] = translated_assistant_message
                break

        body = {**body, "messages": messages}
        return body