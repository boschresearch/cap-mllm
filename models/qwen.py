from copy import deepcopy
import re
import torch
from typing import List, Dict, Tuple
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from models.llm_base import LLMBase


class Qwen2VL(LLMBase):
    def __init__(self, model_name: str, temp: float = 0., top_p: float = 1.,
                 min_pixels: int = 256*28*28, max_pixels: int = 1280*28*28):
        super().__init__(temp, top_p)
        self.model_id = "Qwen/{}".format(model_name)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map='auto'
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast=True,
            torch_dtype=torch.bfloat16,
            device_map='auto'
        )
        self.pre_encode = True
        self.requires_path = True

    def query(self, content: str, prompt: List[Dict]):
        msg_list = [{"type": "text", "text": content}]
        msg_list += prompt
        messages = [{"role": "user", "content": msg_list}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        # Inference
        # with torch.no_grad():  # Use no_grad to save memory during inference
        with torch.inference_mode():
            # generated_ids = self.model.generate(
            #     **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
            #     temperature=None, top_p=None, top_k=None)
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens)

        # Trim the generated output to remove the input prompt
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        # Decode the generated text
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        torch.cuda.empty_cache()

        # Formatting output
        if type(output_text) is list:
            output_text = output_text[0]
        if type(output_text) is str and "```" in output_text:
            output_text = re.sub(
                r'^```[\w]*\n|\n```$', '', output_text).strip()
        return output_text
