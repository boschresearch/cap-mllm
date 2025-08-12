import utils


ROLE = "You are an excellent human action predictor. Given visual and/or textual input of historical human actions, you can predict the next possible human action."


AVAILABLE_ACTIONS = ['jump on', 'lie down', 'lie on', 'move leg', 'move on', 'side walk', 'sit down',
                     'sit on', 'sit up', 'stand on', 'stand up', 'step down', 'step up', 'touch', 'walk on']


AVAILABLE_OBJECTS = ['bed', 'board_panel', 'cabinet', 'chair', 'floor',
                     'objects', 'shelving', 'sofa', 'table', 'tv_monitor', 'wall']


OUTPUT_FORMAT_LABEL = {
    "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] without further explanations"}


def OUTPUT_FORMAT_LABEL_AUTOREG(horizon=3):
    if horizon == 1:
        raise Exception(
            "Horizon 1 is not supported for autoregressive prediction.")
    elif horizon == 2:
        return {"intermediate_next_1": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 1s",
                "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] at time step {horizon}s without further explanations"}
    elif horizon == 3:
        return {"intermediate_next_1": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 1s",
                "intermediate_next_2": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 2s",
                "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] at time step {horizon}s without further explanations"}
    else:
        raise Exception(
            f"Horizon {horizon} is not supported for autoregressive prediction.")


OUTPUT_FORMAT_CAPTION = {
    "caption": "A brief description of the human behaviors in the given input scene image(s)",
    "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] without further explanations"}


def OUTPUT_FORMAT_CAPTION_AUTOREG(horizon=3):
    if horizon == 1:
        raise Exception(
            "Horizon 1 is not supported for autoregressive prediction.")
    elif horizon == 2:
        return {"caption": "A brief description of the human behaviors in the given input scene image(s)",
                "intermediate_next_1": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 1s",
                "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] at time step {horizon}s without further explanations"}
    elif horizon == 3:
        return {"caption": "A brief description of the human behaviors in the given input scene image(s)",
                "intermediate_next_1": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 1s",
                "intermediate_next_2": f"List of intermediate predicted interaction label(s) in the form of ['action-object'] at time step 2s",
                "prediction": f"List of predicted interaction label(s) in the form of ['action-object'] at time step {horizon}s without further explanations"}
    else:
        raise Exception(
            f"Horizon {horizon} is not supported for autoregressive prediction.")


QUERY = "QUERY: Now given the following input, provide the response in the given output format."


def ICL_INTRO(n_exp=1):
    return f"""IN-CONTEXT LEARNING (ICL) EXAMPLE:
The following shows {n_exp} example(s) of predicting human interactions."""


def PROBLEM_STATEMENT(horizon, input, output):
    return f"""PROBLEM_STATEMENT:
Task: Predict the most probable human interaction label at the time {horizon} seconds in the future based on the historical human interactions. 
Input: {input}
Output format (in JSON): {output}

NECESSARY KNOWLEDGE:
An interaction label is a combination of a human action and an object, connected with a '-'.
E.g., 'walk on-floor', 'stand on-sofa', 'touch-table'.

The following are the available actions:\n{AVAILABLE_ACTIONS}

The following are the available objects:\n{AVAILABLE_OBJECTS}
"""


def get_exp_label_prompt_w_horizon(next_1_label=None, next_2_label=None, next_3_label=None, horizon=3, autoreg=False):
    if autoreg:
        if horizon == 1:
            raise Exception(
                "Horizon 1 is not supported for autoregressive prediction.")
        elif horizon == 2:
            return f"Example target interaction label at time step 1s and 2s: {next_1_label}, {next_2_label}"
        elif horizon == 3:
            return f"Example target interaction label at time step 1s, 2s, and 3s: {next_1_label}, {next_2_label}, {next_3_label}"
        else:
            raise Exception(
                f"Horizon {horizon} is not supported for autoregressive prediction.")
    else:
        if horizon == 1:
            return f"Example target interaction label at time step {horizon}s: {next_1_label}"
        elif horizon == 2:
            return f"Example target interaction label at time step {horizon}s: {next_2_label}"
        elif horizon == 3:
            return f"Example target interaction label at time step {horizon}s: {next_3_label}"
        else:
            raise Exception(
                f"Horizon {horizon} is not supported for autoregressive prediction.")


def get_target_label_w_horizon(next_1_label=None, next_2_label=None, next_3_label=None, horizon=3):
    if horizon == 1:
        return next_1_label
    elif horizon == 2:
        return next_2_label
    elif horizon == 3:
        return next_3_label
    else:
        raise Exception(
            f"Horizon {horizon} is not supported for autoregressive prediction.")


def get_prompt_gpt(style, horizon=3, icl_set=None, autoreg=False,
                   hist_2_frame=None, hist_2_label=None,
                   hist_1_frame=None, hist_1_label=None,
                   hist_0_frame=None, hist_0_label=None):
    prompt = []
    if style == "img":
        input = "An image of a human in current time step and the interaction labels in time steps -2s, -1s, and 0 (current time step)."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image of a human in the current time step:"})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[8])), "detail": "low"}})
                prompt.append(
                    {"type": "text", "text": f"Example interaction labels in time steps -2s, -1s, and 0 (current time step): {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here is the image frame in current time step:"})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_0_frame, "detail": "low"}})
        prompt.append(
            {"type": "text", "text": f"Here are the interaction labels in time steps -2s, -1s, and 0 (current time step): {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "seq":
        input = "An image sequence of a human in time steps -2s, -1s, and 0 (current time step), and the corresponding interaction labels."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image sequence of a human in time steps -2s, -1s, and 0 (current time step):"})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[2])), "detail": "low"}})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[5])), "detail": "low"}})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[8])), "detail": "low"}})
                prompt.append(
                    {"type": "text", "text": f"Corresponding example interaction labels: {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here are the historical image frames:"})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_2_frame, "detail": "low"}})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_1_frame, "detail": "low"}})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_0_frame, "detail": "low"}})
        prompt.append(
            {"type": "text", "text": f"Here are the corresponding interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "cap":
        input = "An image sequence of a human in time steps -2s, -1s, and 0 (current time step), and the corresponding interaction labels."
        output = OUTPUT_FORMAT_CAPTION if not autoreg else OUTPUT_FORMAT_CAPTION_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image sequence of a human in time steps -2s, -1s, and 0 (current time step):"})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[2])), "detail": "low"}})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[5])), "detail": "low"}})
                prompt.append(
                    {"type": "image_url",
                     "image_url": {"url": utils.encode_image(utils.get_prox_path(exp[0], exp[8])), "detail": "low"}})
                prompt.append(
                    {"type": "text", "text": f"Corresponding example interaction labels: {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": f"Example image caption: {exp[19]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here are the historical image frames:"})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_2_frame, "detail": "low"}})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_1_frame, "detail": "low"}})
        prompt.append(
            {"type": "image_url", "image_url": {"url": hist_0_frame, "detail": "low"}})
        prompt.append(
            {"type": "text", "text": f"Here are the corresponding interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "blind":
        input = "A sequence of a human interaction labels in time steps -2s, -1s, and 0 (current time step)."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": f"Example sequence of human interaction labels in time steps -2s, -1s, and 0 (current time step): {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": f"Here are the historical interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    else:
        raise NotImplementedError(f"Prompt style {style} not implemented.")
    return ROLE, prompt


def get_prompt_qwen(style, horizon=3, icl_set=None, autoreg=False,
                    hist_2_frame=None, hist_2_label=None,
                    hist_1_frame=None, hist_1_label=None,
                    hist_0_frame=None, hist_0_label=None):
    prompt = []
    if style == "img":
        input = "An image of a human in current time step and the interaction labels in time steps -2s, -1s, and 0 (current time step)."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image of a human in the current time step:"})
                prompt.append(
                    {"type": "image",
                     "image": utils.encode_image(utils.get_prox_path(exp[0], exp[8])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "text", "text": f"Example interaction labels in time steps -2s, -1s, and 0 (current time step): {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here is the image frame in current time step:"})
        prompt.append({"type": "image", "image": hist_0_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append(
            {"type": "text", "text": f"Here are the interaction labels in time steps -2s, -1s, and 0 (current time step): {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "seq":
        input = "An image sequence of a human in time steps -2s, -1s, and 0 (current time step), and the corresponding interaction labels."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image sequence of a human in time steps -2s, -1s, and 0 (current time step):"})
                prompt.append(
                    {"type": "image",
                     "image": utils.encode_image(utils.get_prox_path(exp[0], exp[2])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "image",
                     "image": utils.encode_image(utils.get_prox_path(exp[0], exp[5])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "image",
                     "image": utils.encode_image(utils.get_prox_path(exp[0], exp[8])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "text", "text": f"Corresponding example interaction labels: {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here are the historical image frames:"})
        prompt.append({"type": "image", "image": hist_2_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append({"type": "image", "image": hist_1_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append({"type": "image", "image": hist_0_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append(
            {"type": "text", "text": f"Here are the corresponding interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "cap":
        input = "An image sequence of a human in time steps -2s, -1s, and 0 (current time step), and the corresponding interaction labels."
        output = OUTPUT_FORMAT_CAPTION if not autoreg else OUTPUT_FORMAT_CAPTION_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": "Example image sequence of a human in time steps -2s, -1s, and 0 (current time step):"})
                prompt.append(
                    {"type": "image", "image": utils.encode_image(utils.get_prox_path(exp[0], exp[2])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "image", "image": utils.encode_image(utils.get_prox_path(exp[0], exp[5])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "image", "image": utils.encode_image(utils.get_prox_path(exp[0], exp[8])),
                     "resized_height": 270, "resized_width": 480})
                prompt.append(
                    {"type": "text", "text": f"Corresponding example interaction labels: {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": f"Example image caption: {exp[19]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": "Here are the historical image frames:"})
        prompt.append({"type": "image", "image": hist_2_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append({"type": "image", "image": hist_1_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append({"type": "image", "image": hist_0_frame,
                       "resized_height": 270, "resized_width": 480})
        prompt.append(
            {"type": "text", "text": f"Here are the corresponding interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    elif style == "blind":
        input = "A sequence of a human interaction labels in time steps -2s, -1s, and 0 (current time step)."
        output = OUTPUT_FORMAT_LABEL if not autoreg else OUTPUT_FORMAT_LABEL_AUTOREG(
            horizon)
        prompt.append(
            {"type": "text", "text": PROBLEM_STATEMENT(horizon, input, output)})
        if icl_set is not None:
            prompt.append({"type": "text", "text": ICL_INTRO(len(icl_set))})
            for exp in icl_set:
                prompt.append(
                    {"type": "text", "text": f"Example sequence of human interaction labels in time steps -2s, -1s, and 0 (current time step): {exp[3]}, {exp[6]}, {exp[9]}"})
                prompt.append(
                    {"type": "text", "text": get_exp_label_prompt_w_horizon(exp[12], exp[15], exp[18], horizon, autoreg)})
        prompt.append({"type": "text", "text": QUERY})
        prompt.append(
            {"type": "text", "text": f"Here are the historical interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}"})

    else:
        raise NotImplementedError(f"Prompt style {style} not implemented.")
    return ROLE, prompt


def get_prompt_llava(style, horizon=3, icl_set=None, autoreg=False,
                     hist_2_frame=None, hist_2_label=None,
                     hist_1_frame=None, hist_1_label=None,
                     hist_0_frame=None, hist_0_label=None):
    pass


def get_prompt_icl_caption_gpt(hist_2_frame=None, hist_2_label=None,
                               hist_1_frame=None, hist_1_label=None,
                               hist_0_frame=None, hist_0_label=None,
                               next_1_label=None, next_2_label=None, next_3_label=None, horizon=3):
    role = "You are an excellent assist in generating image captions. Given an image sequence of a human, you can write a brief description of the human behaviors in the given input scene images."
    output_format = {
        "caption": "A brief description of the human behaviors in the given input scene image(s)"}
    problem_statement = f"""PROBLEM_STATEMENT:
Task: Generate a brief description of the human behaviors in the given input scene image(s).
Input: An image sequence of a human in time steps -2s, -1s, and 0 (current time step), the corresponding interaction labels, and a target interaction label at the time {horizon} seconds in the future.
Output (in JSON): {output_format}"""
    prompt = [{"type": "text", "text": problem_statement}]
    prompt.append(
        {"type": "text", "text": "Here are the historical image frames in time steps -2s, -1s, and 0 (current time step):"})
    prompt.append({"type": "image_url", "image_url": {
                  "url": hist_2_frame, "detail": "low"}})
    prompt.append({"type": "image_url", "image_url": {
                  "url": hist_1_frame, "detail": "low"}})
    prompt.append({"type": "image_url", "image_url": {
                  "url": hist_0_frame, "detail": "low"}})
    prompt.append(
        {"type": "text", "text": f"Here are the corresponding historical interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}. The target interaction label at time step {horizon}s is: {get_target_label_w_horizon(next_1_label, next_2_label, next_3_label)}. Now write the caption."})
    return role, prompt


def get_prompt_icl_caption_qwen(hist_2_frame=None, hist_2_label=None,
                                hist_1_frame=None, hist_1_label=None,
                                hist_0_frame=None, hist_0_label=None,
                                next_1_label=None, next_2_label=None, next_3_label=None, horizon=3):
    role = "You are an excellent assist in generating image captions. Given an image sequence of a human, you can write a brief description of the human behaviors in the given input scene images."
    output_format = {
        "caption": "A brief description of the human behaviors in the given input scene image(s)"}
    problem_statement = f"""PROBLEM_STATEMENT:
Task: Generate a brief description of the human behaviors in the given input scene image(s).
Input: An image sequence of a human in time steps -2s, -1s, and 0 (current time step), the corresponding interaction labels, and a target interaction label at the time {horizon} seconds in the future.
Output (in JSON): {output_format}"""
    prompt = [{"type": "text", "text": problem_statement}]
    prompt.append(
        {"type": "text", "text": "Here are the historical image frames in time steps -2s, -1s, and 0 (current time step):"})
    prompt.append({"type": "image", "image": hist_2_frame,
                   "resized_height": 270, "resized_width": 480})
    prompt.append({"type": "image", "image": hist_1_frame,
                   "resized_height": 270, "resized_width": 480})
    prompt.append({"type": "image", "image": hist_0_frame,
                   "resized_height": 270, "resized_width": 480})
    prompt.append(
        {"type": "text", "text": f"Here are the corresponding historical interaction labels: {hist_2_label}, {hist_1_label}, and {hist_0_label}. The target interaction label at time step {horizon}s is: {get_target_label_w_horizon(next_1_label, next_2_label, next_3_label)}. Now write the caption."})
    return role, prompt
