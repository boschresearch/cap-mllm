# !/bin/bash

# Arguments to be passed to the python command
model="LLaVA-NeXT-Video-34B-DPO-hf"
style=("blind" "img" "seq" "cap")
seed=5

# Loop through the models and execute the command
for s in "${style[@]}"; do
    python main.py -m $model --style $s -s $seed
    python main.py -m $model --style $s -s $seed --autoreg
done
