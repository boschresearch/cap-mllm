from openai import AzureOpenAI
from copy import deepcopy
import os
import tiktoken
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from models.llm_base import LLMBase


load_dotenv()
API_KEY = os.getenv("OPEN_AI_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")


class GPT(LLMBase):
    def __init__(self, model_name: str, temp: float = 0., top_p: float = 1.):
        super().__init__(temp, top_p)
        self.model_id = model_name
        self.key = API_KEY
        self.client = AzureOpenAI(
            api_key=self.key,
            api_version="2024-10-01-preview",
            azure_endpoint=AZURE_ENDPOINT
        )
        self.pre_encode = True
        self.requires_path = False

    def count_tokens(self, string: str):
        encoding_name = deepcopy(self.model_id)
        if "gpt-35" in encoding_name:
            encoding_name.replace("gpt-35", "gpt-3.5")
        encoding = tiktoken.encoding_for_model(encoding_name)
        return len(encoding.encode(string))

    def init_prompt_chain(self, content: str, prompt: str):
        assert len(self.prompt_chain) == 0, "Prompt chain is not empty!"
        self.prompt_chain.extend([{"role": "system", "content": content},
                                  {"role": "user", "content": prompt}])

    def update_prompt_chain(self, content: str, prompt: str):
        self.prompt_chain[0]["content"] = content
        self.prompt_chain.append({"role": "user", "content": prompt})

    def query_prompt_chain(self):
        response = self.client.chat.completions.create(
            model=self.model_id,
            temperature=self.temperature,
            # top_p=self.top_p,
            # frequency_penalty=0,
            # presence_penalty=0,
            messages=self.prompt_chain
        )
        return response.choices[0].message.content

    def query(self, content: str, prompt: List[Dict] | str):
        response = self.client.chat.completions.create(
            model=self.model_id,
            temperature=self.temperature,
            # top_p=self.top_p,
            # frequency_penalty=0,
            # presence_penalty=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": content},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
