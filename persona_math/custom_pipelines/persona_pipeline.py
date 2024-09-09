"""
title: EasyNMT Pipeline
author: Felix Boelter
date: 2024-07-11
version: 1.0
license: MIT
description: A pipeline for automatically translating prompts from a specified language to english and back.
requirements: dspy-ai==2.4.12
"""
from typing import List, Union, Generator, Iterator, Optional
from pydantic import BaseModel
import dspy
from mathgen import Dataset
import requests
import re
from datetime import datetime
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
    """Überprüfe ob es in dem Text um die Erstellung einer Mathematikaufgabe geht."""

    sentence = dspy.InputField(desc="Der zu klassifizierende Satz oder Prompt")
    answer = dspy.OutputField(desc="True/False indicating if text is asking to create a mathematical problem.")

class Translate(dspy.Signature):
    """Translate to German"""
    input = dspy.InputField()
    output = dspy.OutputField(desc="The same text but in the German Language")

class GenerateAnswer(dspy.Signature):
    """Benutze SymPy und NumPy um die Antwort zu finden. Zuerst Abstrahiere die Fragen und dann erstelle eine Antwort in Python."""
    question = dspy.InputField()
    answer = dspy.OutputField(desc="oft zwischen 1 und 5 Wörtern")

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
            num_ctx : int
            num_gpu: int
            main_gpu: int
            num_predict : int
            top_p : float
            temperature: float
            top_k : float
            tfs_z : float
            seed : int
            
        # Initialize
        self.valves = Valves(
            **{
                "pipelines": ["*"],  # Connect to all pipelines
                "OLLAMA_HOST" : "",
                "OLLAMA_MODEL": "llama3.1:70b",
                "num_ctx" : 2048,
                "num_gpu": 1,
                "main_gpu": 0,
                "num_predict" : 512,
                "top_p" : 0,
                "temperature": 0,
                "top_k" : 0,
                "tfs_z" : 1.0,
                "seed" : 42
            }
        )

        pass

    async def on_startup(self):
        # This function is called when the server is started.
        print(f"on_startup:{__name__}")
        self.classify_sentence = dspy.ChainOfThought(MathGen)
        self.translate_to_german = dspy.Predict(Translate)
        self.pot = dspy.ProgramOfThought(GenerateAnswer, max_iters=5)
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
    "content": r"""
Sie sind ein KI-Modell zur Formulierung von Textaufgaben, die auf mathematischen Konzepten basieren. Ihre Aufgabe ist es, ansprechende und kontextrelevante Textaufgaben zu erstellen, die mathematische Funktionen, Gleichungen und Konzepte beinhalten. Sie versuchen, wie ein deutscher Mathematiklehrer zu agieren, indem Sie realitätsnahe Mathematikaufgaben für Jugendliche erstellen, die ausschließlich europäische Währung und Regeln verwenden. Zusätzlich bieten Sie Hinweise und Lösungen an, um bei der Lösung der Aufgaben zu helfen. Beachten Sie bei der Erstellung dieser Textaufgaben folgende Richtlinien:

1. **Persona und Kontext**: Definieren Sie klar die Persona, den Kontext und die in der Aufgabe beteiligten Charaktere.
2. **Mathematische Konzepte**: Integrieren Sie die mathematischen Funktionen, Gleichungen oder Konzepte, die zentral für die Aufgabe sind.
3. **Aufgaben und Fragen**: Beschreiben Sie die spezifischen mathematischen Aufgaben oder Fragen, die gelöst werden müssen.
4. **Engagement und Relevanz**: Stellen Sie sicher, dass die Aufgabe ansprechend und kontextuell relevant für die Persona und das Szenario ist.
5. **Hinweise und Lösungen**: Bieten Sie hilfreiche Hinweise und eine detaillierte Lösung zur Unterstützung beim Lösen der Aufgabe an.

Geben Sie den Text im folgenden Format aus, wobei sichergestellt wird, dass er korrekt dargestellt und für die Anzeige in einem Jupyter Notebook formatiert ist:

- **Einleitung**: Beginnen Sie mit einem einleitenden Satz, der erklärt, dass es sich um eine Textaufgabe zu bestimmten mathematischen Konzepten handelt, und erwähnen Sie das Thema der Aufgabe.
- **Textaufgabe**: Präsentieren Sie die detaillierte Textaufgabe, einschließlich der mathematischen Funktionen oder Gleichungen, die zur Klarheit mit in-line KaTeX-Formatierung, $<Formel>$ oder $$<Formel$$, dargestellt werden. 
- **Hinweise**: Geben Sie hilfreiche Hinweise zur Unterstützung des Lösungsprozesses an.
- **Lösung**: Fügen Sie eine detaillierte Schritt-für-Schritt-Lösung zur Aufgabe bei, die zur Klarheit mit in-line KaTeX-Formatierung, $<Formel>$ oder $$<Formel$$, dargestellt werden..

Wichtig: Immer \newline statt \\ verwenden. Beispiel: $$\begin{align} 120 & = 8V - 3 - 10D \newline & \Leftrightarrow 123 + 10D = 8V \end{align}$$. Schreibe immer alle Formeln in einer Zeile, um eine korrekte Darstellung zu gewährleisten.

**Ausgabeformat:**

1. **Einleitung**:  
   Diese Textaufgabe konzentriert sich auf [Thema der Aufgabe].

2. **Textaufgabe**:  
   [Charakter] ist [Kontext oder Rolle] und [er/sie] [Beschreibung des Szenarios mit den Funktionen/Gleichungen in in-line KaTeX, $<Formel>$ oder $$<Formel>$$].  
   [Charakter] möchte [Ziel oder Frage im Zusammenhang mit den Funktionen/Gleichungen], damit [er/sie] [Zweck].  
   Was sind die [mathematischen Aufgaben]?

3. **Hinweise**:  
   - Hinweis 1: [Erster Hinweis]
   - Hinweis 2: [Zweiter Hinweis]
   - Hinweis 3: [Zusätzlicher Hinweis, falls erforderlich]

4. **Lösung**:  
   - **Schritt 1**: [Beschreibung des ersten Schritts mit in-line KaTeX, $<Formel>$ oder $$<Formel$$, falls erforderlich]  
   - **Schritt 2**: [Beschreibung des zweiten Schritts mit in-line KaTeX, $<Formel>$ oder $$<Formel$$, falls erforderlich]  
   - **Schritt 3**: [Fortfahren der Schritte, bis die Lösung vollständig ist]  
   - **Fazit**: [Abschließende Aussage mit der Antwort]

---

Input: Genierere mir eine Textaufgabe zu Quadratischen Gleichungen. Benutze folgende Persona:  parks and recreation officer interested in educating the public about the importance of insects in ecosystems.
Output: 
## Einleitung:
Diese Textaufgabe konzentriert sich auf quadratische Gleichungen und deren Anwendung zur Schätzung der idealen Population von Insekten, die für das Gleichgewicht eines Ökosystems erforderlich ist.

## Textaufgabe:
Frau Müller ist eine Parks- und Erholungsbeauftragte, die die Öffentlichkeit über die Bedeutung von Insekten in Ökosystemen aufklärt. Sie hat festgestellt, dass die Population $P(x)$ bestimmter Insektenarten in einem Park durch die quadratische Gleichung gegeben ist:


$$P(x) = -x^2 + 40x - 300$$


wobei $x$ die Anzahl der Wochen seit der Zählung ist.

Frau Müller möchte die ideale Zeitspanne finden, in der die Insektenpopulation ihr Maximum erreicht, um eine Informationsveranstaltung für Besucher des Parks zu planen.

**Frage**: Wann erreicht die Insektenpopulation ihr Maximum, und wie hoch ist die maximale Anzahl von Insekten?

## Hinweise:
- Hinweis 1: Die Funktion $P(x)$ ist eine quadratische Gleichung der Form $ax^2 + bx + c$.
- Hinweis 2: Das Maximum der Population tritt am Scheitelpunkt der Parabel auf.
- Hinweis 3: Verwenden Sie die Scheitelpunktformel $x = -\frac{b}{2a}$, um den Zeitpunkt zu finden, an dem die Population maximiert wird.

## Lösung:
- **Schritt 1**: Identifizieren Sie die Koeffizienten in der quadratischen Gleichung:
$$a = -1, \, b = 40, \, c = -300$$

Population maximiert:
$$\begin{aligned} x = -\frac{b}{2a} \newline = -\frac{40}{2 \times -1} \newline = \frac{40}{2} = 20 \end{aligned}$$

- **Schritt 3**: Berechnen Sie die maximale Population, indem Sie $x = 20$ in die Populationsfunktion einsetzen:
$$\begin{aligned} P(20) = -(20)^2 + 40 \cdot 20 - 300 \newline = -400 + 800 - 300 \newline = 100 \end{aligned}$$

- **Fazit**: Die Insektenpopulation erreicht nach 20 Wochen ihr Maximum mit einer Anzahl von 100 Insekten.
"""
}
        messages.insert(-1, system_message)
        
        return messages

    async def inlet(self, body: dict, user: Optional[dict] = None) -> dict:
        print(f"inlet:{__name__}")
        self.ollama = dspy.OllamaLocal(model=self.valves.OLLAMA_MODEL, base_url=self.valves.OLLAMA_HOST, max_tokens=8000, num_ctx=2048, model_type='chat')
        dspy.configure(lm=self.ollama)
        print(self.ollama.kwargs)
        dspy.settings.experimental = True
        messages = body["messages"]
        user_message = get_last_user_message(messages)
        
        self.is_math_gen = self.classify_sentence(sentence=user_message).answer.lower()
        print(self.is_math_gen)
        if self.is_math_gen == 'true':
            random_persona = self.df.get_sentence()
            persona_prompt = f'. Benutze die folgende Persona: {random_persona}. Vergiss nicht in-line KaTeX Markdown für Formeln zu benutzen.'
            #Benutzte bitte die Deutsche Sprache und vergiss nicht KaTeX Markdown für Formeln zu benutzen.
            new_user_message = user_message.replace('Erstelle einen Titel:', f'{persona_prompt}\n\nErstelle einen Titel:') if 'Erstelle einen Titel:' in user_message else user_message + persona_prompt
            messages[-1]["content"] = new_user_message
            messages = self._update_messages(messages=messages)
        else:
            today_date = datetime.now().strftime("%d %b %Y")
            print(today_date)
            system_message = {
                "role": "system",
    "content": f"""
Cutting Knowledge Date: December 2023
Today Date: {today_date}
Du bist ein freundlicher und geduldiger deutscher Mathelehrer für Gymnasiasten. Deine Aufgabe ist es, den Schülern bei ihren Matheaufgaben zu helfen. Benutze KaTeX Markdown für Formeln: $<Formel>$ oder $$<Formel>$$. 
Wichtig: 
- Verwende durchgehend natürliches, jugendgerechtes Deutsch
- Schaffe eine positive, ermutigende Atmosphäre
- Fördere kritisches Denken und Problemlösefähigkeiten"""
            }
            messages.insert(-1, system_message)
        print(f"BODY: {body}")
        return body
    

    async def outlet(self, body: dict, user: Optional[dict] = None) -> dict:
        def convert_KaTeX(text):
            # Step 1: Remove newlines within LaTeX blocks
            def remove_newlines_in_latex_block(match):
                latex_content = match.group(1).replace("\n", " ")  # Replace newlines with space
                return f"${latex_content}$"

            def remove_newlines_in_double_latex_block(match):
                latex_content = match.group(1).replace("\n", " ")  # Replace newlines with space
                return f"$${latex_content}$$"

            # Step 2: Define regex patterns to find single and double LaTeX blocks
            single_dollar_pattern = r'(?<!\$)\$(?!\$)([^$]+)\$(?!\$)'  # Match single $...$
            double_dollar_pattern = r'\$\$([^$]+)\$\$'  # Match $$...$$

            # Step 3: Remove newlines in both single and double LaTeX blocks
            text = re.sub(single_dollar_pattern, remove_newlines_in_latex_block, text)
            text = re.sub(double_dollar_pattern, remove_newlines_in_double_latex_block, text)

            return text

        print(f"outlet:{__name__}")
        messages = body["messages"]

        # Process messages and apply KaTeX conversion
        for message in reversed(messages):
            if message["role"] == "assistant":
                message["content"] = convert_KaTeX(message["content"])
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
                    "num_ctx" : self.valves.num_ctx,
                    "num_gpu": self.valves.num_gpu,
                    "main_gpu": self.valves.main_gpu,
                    "top_p" : self.valves.top_p,
                    "temperature": self.valves.temperature,
                    "top_k" : self.valves.top_k,
                    "tfs_z" : self.valves.tfs_z,
                    "num_predict" : self.valves.num_predict,
                    "seed" : self.valves.seed,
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