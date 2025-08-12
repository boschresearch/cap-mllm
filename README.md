# CAP-MLLM: Context-Aware Human Behavior Prediction using MLLMs

This repository is the python implementation for the paper [Context-Aware Human Behavior Prediction Using Multimodal Large Language Models: Challenges and Insights](https://arxiv.org/abs/2504.00839).

**🎉 The paper is accepted at IEEE International Conference on Robot and Human Interactive Communication (RO-MAN) 2025.**

In this paper, we present a systematic analysis of applying pre-trained state-of-the-art MLLMs (**GPT-4o**, **Qwen2-VL**, and **LLaVA-NeXT-Video** families) for context-aware human behavior prediction from third-person view. To this end, we introduce a modular multimodal human activity prediction framework that allows us to benchmark various MLLMs with different representations of the visual context, In-Context Learning (ICL), and autoregressive prediction techniques.

The code is implemented in Python 3.10.16.

<img src="images/system_overview.png" alt="system"/>

## Usage from source

### Preparations

#### Create a virtual environment

Assuming you have already installed Anaconda, run the following command to create a conda environment with Python 3.10:

```
conda create -n cap-mllm python=3.10
```

#### Install the dependencies

Activate the conda environment and install the required packages with the following commands:

```
conda activate cap-mllm
pip install -r requirements.txt
```

#### Access to the MLLMs

The code inferences the GPT models via [Azure OpenAI Service](https://learn.microsoft.com/en-us/azure/ai-services/openai/). For using the Azure OpenAI API, please first apply for the access, then obtain the end point and API key from [Azure OpenAI Studio](https://oai.azure.com/portal). Create a `.env` file in the root folder and place the your key and end point there:

```
AZURE_API_KEY = "YOUR_AZURE_API_KEY"
AZURE_ENDPOINT = "https://YOUR_AZURE_ENDPOINT.openai.azure.com/"
```

If your wish to use the regular [OpenAI API](https://platform.openai.com/docs/api-reference/introduction), please adjust the corresponding part in the `__init()__` function of the `GPT` class in file `model/gpt.py`.

To use the [Qwen2-VL](https://huggingface.co/collections/Qwen/qwen2-vl-66cee7455501d7126940800d) and [LLaVA-NeXT-Video](https://huggingface.co/collections/llava-hf/llava-next-video-6666a9173a64c7052930f153) models, create a Hugging Face account and generate [access tokens](https://huggingface.co/settings/tokens). Log in to your Hugging Face account with the following commands for downloading the model weights and checkpoints:

```
pip install -U "huggingface_hub[cli]"
huggingface-cli login --token YOUR_HF_TOKEN
```

By default the models weights will be downloaded and stored in `~/.cache/huggingface/`. If you wish to store the models weights in a different directory, please execute the following command:

```
export HF_HOME=/YOUR_DESIRED_DIR/
```

#### Download and generate evaluation dataset

The experiments are based on PROX-S dataset, which is used only for testing purpose. To generate the evaluation dataset, please follow the steps below: 

- First, define a `PROX_PATH` to store the dataset and add the `PROX_PATH` to the previously defined `.env` file.
- Download [PROX-S](https://github.com/zkf1997/COINS?tab=readme-ov-file#prox-s-dataset) dataset for semantic interaction labels.
- Since PROX-S is annotated on top of PROX dataset, also download [PROX](https://github.com/mohamedhassanmus/prox?tab=readme-ov-file#prox-dataset) dataset for the scene images.

Unzip and organize the datasets in `PROX_PATH` with the following structure:

```
- PROX/
    - PROX-S/
        - interaction_semantics/
    - qualitative/
        - recordings/
```

Now, you may execute the following script to generate the evaluation dataset:

```
python generate_dataset.py
```

This will create a `eval_set_full.csv` file in the `data/` folder.

### Evaluation

To reproduce the results reported in the paper, we prepared a few bash file in the `scripts/` folder to run the experiments. For example, you may evaluate the GPT-4o model by running the command:

```
bash scripts/run_gpt.sh
```

The log files will be saved under `logs/yyyymmdd_hhmmss` (the folder name indicates the time you start the experiment). After the evaluation, the results will be automatically collected and stored in `logs/result_YOUR_MLLM.csv`.

To visualize the results across different MLLMs and visual representation types, execute the following Python file to plot the results:

```
python plot.py
```

## Maintainers and Contributors

Current maintainer: [Yuchen Liu](yuchen.liu2@de.bosch.com)

Contributor: [Luigi Palmieri](luigi.palmieri@de.bosch.com)

## 3rd Party Licenses

This package depends on the following open-source dataset:

- [PROX-S dataset](https://github.com/zkf1997/COINS?tab=readme-ov-file#prox-s-dataset)

## Citation

```
@article{liu2025context,
  title={Context-Aware Human Behavior Prediction Using Multimodal Large Language Models: Challenges and Insights},
  author={Liu, Yuchen and Lerch, Lino and Palmieri, Luigi and Rudenko, Andrey and Koch, Sebastian and Ropinski, Timo and Aiello, Marco},
  journal={arXiv preprint arXiv:2504.00839},
  year={2025}
}
```
