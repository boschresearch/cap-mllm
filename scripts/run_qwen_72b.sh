# !/bin/bash

# Arguments to be passed to the python command
model="Qwen2-VL-72B-Instruct"
style=("blind" "img" "seq" "cap")
seed=5

# Loop through the models and execute the command
for s in "${style[@]}"; do
    python main.py -m $model --style $s -s $seed
    python main.py -m $model --style $s -s $seed --icl --n-exp 5
    python main.py -m $model --style $s -s $seed --icl --n-exp 10
    python main.py -m $model --style $s -s $seed --icl --n-exp 15
    python main.py -m $model --style $s -s $seed --icl --n-exp 15 --autoreg
done
