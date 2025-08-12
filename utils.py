import ast
import base64
import cv2
import os
import pandas as pd
import random
import re
from dotenv import load_dotenv
from models.gpt import GPT
from models.qwen import Qwen2VL
from models.llava import LLaVa
from prompt import get_prompt_gpt, get_prompt_qwen, get_prompt_llava, get_prompt_icl_caption_gpt, get_prompt_icl_caption_qwen


load_dotenv()
PROX_PATH = os.getenv("PROX_PATH")


def get_prox_path(seq, file):
    root_dir = os.path.join(PROX_PATH, "qualitative/recordings")
    seq_dir = os.path.join(root_dir, seq, "Color")
    f_path = os.path.join(seq_dir, file) + ".jpg"
    return f_path


def load_dataset(data_path: str, icl: bool = False, n_exp: int = 1):
    eval_df = pd.read_csv(data_path)
    eval_set = eval_df.values.tolist()
    icl_set = None
    if icl and n_exp > 0:
        icl_set = random.sample(eval_set, n_exp)
        eval_set = [x for x in eval_set if x not in icl_set]
    return eval_set, icl_set


def load_llm(model_name: str, temp: float = 0., top_p: float = 1.):
    if "gpt" in model_name.lower():
        return GPT(model_name, temp, top_p)
    elif "qwen" in model_name.lower():
        return Qwen2VL(model_name, temp, top_p)
    elif "llava" in model_name.lower():
        return LLaVa(model_name, temp, top_p)
    else:
        raise Exception("Invalid model name!")


def generate_icl_caption(icl_set, model):
    print("Generating captions for ICL dataset")
    for exp in icl_set:
        model.reset()
        hist_2_frame, hist_1_frame, hist_0_frame = exp[2], exp[5], exp[8]
        hist_2_img = encode_image(get_prox_path(exp[0], hist_2_frame))
        hist_1_img = encode_image(get_prox_path(exp[0], hist_1_frame))
        hist_0_img = encode_image(get_prox_path(exp[0], hist_0_frame))
        hist_2_label, hist_1_label, hist_0_label = eval(
            exp[3]), eval(exp[6]), eval(exp[9])
        next_1_label, next_2_label, next_3_label = eval(
            exp[12]), eval(exp[15]), eval(exp[18])
        if "gpt" in model.model_id.lower():
            content, prompt = get_prompt_icl_caption_gpt(hist_2_img, hist_2_label,
                                                         hist_1_img, hist_1_label,
                                                         hist_0_img, hist_0_label,
                                                         next_1_label, next_2_label, next_3_label)
        else:
            content, prompt = get_prompt_icl_caption_qwen(hist_2_img, hist_2_label,
                                                          hist_1_img, hist_1_label,
                                                          hist_0_img, hist_0_label,
                                                          next_1_label, next_2_label, next_3_label)
        caption = model.query(content, prompt)
        if type(caption) is dict:
            exp.append(caption["caption"])
        elif type(caption) is str:
            if "{" in caption and "}" in caption:
                exp.append(eval(caption)["caption"])
            else:
                exp.append(caption)
        else:
            raise Exception("Unknown caption type {}!".format(type(caption)))
    model.reset()
    return icl_set


def load_prompt(model_name, style, horizon=3, icl_set=None, autoreg=False,
                hist_2_frame=None, hist_2_label=None,
                hist_1_frame=None, hist_1_label=None,
                hist_0_frame=None, hist_0_label=None):
    if "gpt" in model_name.lower():
        return get_prompt_gpt(style, horizon, icl_set, autoreg,
                              hist_2_frame, hist_2_label,
                              hist_1_frame, hist_1_label,
                              hist_0_frame, hist_0_label)
    elif "qwen" in model_name.lower() or "llava" in model_name.lower():
        return get_prompt_qwen(style, horizon, icl_set, autoreg,
                               hist_2_frame, hist_2_label,
                               hist_1_frame, hist_1_label,
                               hist_0_frame, hist_0_label)
    # elif "llava" in model_name.lower():
        # return get_prompt_llava(style, horizon, icl_set, autoreg,
        #                         hist_2_frame, hist_2_label,
        #                         hist_1_frame, hist_1_label,
        #                         hist_0_frame, hist_0_label)
        # raise NotImplementedError("LLaVa model not implemented yet!")
    else:
        raise Exception("Invalid model name!")


def encode_image(image_path):
    image = cv2.imread(image_path)
    _, buffer = cv2.imencode(".jpg", image)
    image = f'data:image/jpg;base64,{base64.b64encode(buffer).decode("utf-8")}'
    return image


def extract_actions_from_str(input_str: str):
    actions = []

    # Case 1: Extract from Python-style list notation ['action1', 'action2']
    list_pattern = r"\[['\"](.*?)['\"](,\s*['\"].*?['\"])*\]"
    list_matches = re.findall(list_pattern, input_str)

    if list_matches:
        # If we found a list, extract all items from it
        list_content = re.search(r"\[(.*?)\]", input_str)
        if list_content:
            # Split by comma and clean up each item
            list_items = list_content.group(1).split(',')
            for item in list_items:
                # Extract content from quotes (single or double)
                quoted_content = re.search(r"['\"](.+?)['\"]", item.strip())
                if quoted_content:
                    actions.append(quoted_content.group(1))
    else:
        # Case 2: Extract individual quoted strings (not in a list)
        # Find all single-quoted strings
        single_quotes = re.findall(r"'(.*?)'", input_str)
        actions.extend(single_quotes)

        # Find all double-quoted strings
        double_quotes = re.findall(r"\"(.*?)\"", input_str)
        actions.extend(double_quotes)

    return actions


def correct_dict_string(input_string):
    """
    Extract and correct dictionary strings where multiple values aren't properly wrapped in a list.

    Handles cases with additional text before or after the dictionary.

    Example:
    "Text before {'prediction': 'sit on-sofa', 'touch-table'} text after" 
    -> {'prediction': ['sit on-sofa', 'touch-table']}
    """
    # Extract the dictionary part from the string
    dict_match = re.search(r'(\{[^{}]*\})', input_string)
    if not dict_match:
        print("Warning: No dictionary found in the input string.")
        return input_string

    dict_string = dict_match.group(1)

    try:
        # Try to evaluate as a valid Python literal
        corrected = ast.literal_eval(dict_string)
        return corrected
    except (SyntaxError, ValueError):
        # If there's an error, it might be our specific case
        pass

    # Pattern to match the case where multiple values aren't in a list
    pattern = r"'(\w+)'\s*:\s*'([^']*)'\s*,\s*'([^']*)'"

    # Check if our specific pattern exists in the string
    match = re.search(pattern, dict_string)
    if match:
        key = match.group(1)
        val1 = match.group(2)
        val2 = match.group(3)

        # Replace with properly formatted list
        corrected_string = dict_string.replace(
            f"'{key}': '{val1}', '{val2}'",
            f"'{key}': ['{val1}', '{val2}']"
        )

        try:
            # Try to evaluate the corrected string
            return ast.literal_eval(corrected_string)
        except (SyntaxError, ValueError):
            pass

    # More general approach using regex
    def replace_multiple_values(match):
        key = match.group(1)
        values = re.findall(r"'([^']*)'", match.group(2))
        return f"'{key}': {values}"

    # Pattern to match key followed by multiple comma-separated values
    general_pattern = r"'(\w+)'\s*:\s*((?:'[^']*'\s*,\s*)+(?:'[^']*'))"
    corrected_string = re.sub(
        general_pattern, replace_multiple_values, dict_string)

    try:
        # Try to evaluate the generally corrected string
        return ast.literal_eval(corrected_string.replace("'", '"'))
    except (SyntaxError, ValueError):
        # If all else fails, return the original string with a warning
        print("Warning: Could not correct the string format automatically.")
        return dict_string


def format_response(response: str) -> dict:
    resp_formatted = {"prediction": []}
    try:
        # Check if response fulfills JSON format
        print("Orig. Response: {}".format(response))
        if "{" in response and "}" in response:
            if "[" in response and "]" in response:
                resp_formatted = eval(
                    re.sub(r'^.*?({.*})', r'\1', response, flags=re.DOTALL))
            else:
                resp_formatted = correct_dict_string(response)
            # prediction = response["prediction"]
        else:
            resp_formatted["prediction"] = extract_actions_from_str(response)

        # Check if type of prediction is list
        prediction = resp_formatted["prediction"]
        if type(prediction) == str:
            if "[" in prediction and "]" in prediction:
                prediction = eval(re.findall(r"(\{.*?\})", prediction)[0])
            else:
                prediction = [prediction]
            # Ensure labels are correctly split if they contain multiple actions
            prediction = [label.strip()
                          for pred in prediction for label in pred.split(",")]
            resp_formatted["prediction"] = prediction
        assert type(resp_formatted["prediction"]) is list, \
            "Type of prediction is not list!"
        if type(prediction[0]) is list:
            resp_formatted["prediction"] = prediction[0]
        return resp_formatted
    except Exception:
        return {"prediction": []}


def save_result(vlm: str, log_path: str, result: dict):
    result_file = os.path.join(log_path, f"result_{vlm}.csv")
    if not os.path.exists(result_file):
        result_df = pd.DataFrame([result])
        result_df.to_csv(result_file, index=False)
        print(f"New file created with result: {result_file}")
    else:
        existing_df = pd.read_csv(result_file)
        new_result_df = pd.DataFrame([result])
        updated_df = pd.concat([existing_df, new_result_df], ignore_index=True)
        updated_df.to_csv(result_file, index=False)
        print(f"New result appended to existing file: {result_file}")
