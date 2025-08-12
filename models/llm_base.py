import json
import torch
from typing import List, Dict, Tuple


MAX_NEW_TOKENS = 2048


class LLMBase:
    def __init__(self, temp: float = 0., top_p: float = 1.):
        self.model_id = ""
        self.temperature = temp
        self.top_p = top_p
        self.max_new_tokens = MAX_NEW_TOKENS
        self.prompt_chain = []
        self.pre_encode = False
        self.requires_path = False
        torch.cuda.empty_cache()

    def reset(self):
        self.prompt_chain = []
        torch.cuda.empty_cache()

    def count_tokens(self, string: str):
        pass

    def init_prompt_chain(self, content: str, prompt: str):
        pass

    def update_prompt_chain(self, content: str, prompt: str):
        pass

    def update_prompt_chain_w_response(self, response: str):
        self.prompt_chain.append({"role": "assistant", "content": response})

    def query(self, content: str, prompt: str):
        pass

    def query_prompt_chain(self):
        pass

    def log(self, context, prompt, save_name: str):
        prompt_list = [context]
        for p in prompt:
            if p["type"] == "text":
                prompt_list.append(p["text"])
            elif "image" in p["type"]:
                if self.pre_encode:
                    prompt_list.append("<ignore encoded image>")
                else:
                    prompt_list.append(p["image"])
            else:
                raise Exception("Invalid prompt type!")
        prompt_str = "\n\n".join(prompt_list)
        with open(save_name, "w") as f:
            f.write(prompt_str)

    @staticmethod
    def log_json(context: dict, save_name: str):
        with open(save_name, "w") as f:
            json.dump(context, f, indent=4)
