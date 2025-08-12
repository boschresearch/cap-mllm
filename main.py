import argparse
from datetime import datetime
from evaluate import compute_accuracy_score, compute_edit_distance, compute_cosine_similarity
import os
import pandas as pd
from pathlib import Path
import random
import time
import utils


DATA_PATH = "data/eval_set_full.csv"
LOG_PATH = "logs/"
SEED = 5
NUM_EXP = 0
HORIZON = 3
NUM_SAMPLES = 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--style",
                        action="store", type=str, dest="style", default="seq",
                        choices=["img", "seq", "cap", "blind"],
                        help="Prediction style")
    parser.add_argument("-m", "--model",
                        action="store", type=str, dest="model", default="gpt-4o",
                        choices=["gpt-4o", "gpt-4o-mini",
                                 "Qwen2-VL-72B-Instruct", "Qwen2-VL-7B-Instruct",
                                 "LLaVA-NeXT-Video-34B-DPO-hf", "LLaVA-NeXT-Video-7B-DPO-hf"],
                        help="Choose Multimodal Large Language Model")
    parser.add_argument("--data-path",
                        action="store", type=str, dest="data_path", default=DATA_PATH,
                        help="Path to dataset")
    parser.add_argument("--log-path",
                        action="store", type=str, dest="log_path", default=LOG_PATH,
                        help="Path to log files")
    parser.add_argument("--log-prompt",
                        action="store_true", dest="log_prompt", default=True,
                        help="Log prompt")
    parser.add_argument("--log-response",
                        action="store_true", dest="log_response", default=True,
                        help="Log response")
    parser.add_argument("--icl",
                        action="store_true", dest="icl", default=False,
                        help="Enable In-Context Learning (ICL)")
    parser.add_argument("--autoreg",
                        action="store_true", dest="autoreg", default=False,
                        help="Enable autoregressive prediction")
    parser.add_argument("-s" "--seed",
                        action="store", type=int, dest="seed", default=SEED,
                        help="Number of seed for repeating the experiment")
    parser.add_argument("--n-exp",
                        action="store", type=int, dest="n_exp", default=NUM_EXP,
                        help="Number of ICL examples")
    parser.add_argument("--horizon",
                        action="store", type=int, dest="horizon", default=HORIZON,
                        choices=[1, 2, 3],
                        help="Prediction horizon (in seconds)")
    parser.add_argument("--n-sample", type=int, dest="n_sample", default=NUM_SAMPLES,
                        help="Randomly sample a smaller size of evaluation dataset (use for debugging)")
    args = parser.parse_args()

    print("Loading model: {}".format(args.model))
    model = utils.load_llm(args.model)

    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S/")
    log_path_root = os.path.join(args.log_path, curr_time)
    log_data_seed = []

    for s in range(args.seed):
        # Load evaluation in In-Context Learning datasets
        eval_set, icl_set = utils.load_dataset(
            args.data_path, icl=args.icl, n_exp=args.n_exp)
        args.n_sample = int(args.n_sample)
        if args.n_sample > 0:
            assert args.n_sample <= len(
                eval_set), "Sample size larger than evaluation dataset!"
            print("Sampling {} examples from evaluation set".format(args.n_sample))
            eval_set = random.sample(eval_set, args.n_sample)
        print("Length of evaluation dataset: {}".format(len(eval_set)))
        print("Length of ICL dataset: {}".format(
            len(icl_set) if icl_set else 0))

        # Generate captions for ICL dataset (if available)
        if args.style == "cap" and icl_set is not None:
            icl_set = utils.generate_icl_caption(icl_set, model)

        log_path_seed = os.path.join(log_path_root, "seed_{:02}".format(s))
        log_data_seq = []

        # Loop through the evaluation dataset
        for i, row in enumerate(eval_set):
            model.reset()

            log_path_seq = os.path.join(log_path_seed, "{:03}/".format(i))
            Path(log_path_seq).mkdir(parents=True, exist_ok=True)

            # Sequence for querying
            hist_2_frame, hist_1_frame, hist_0_frame = row[2], row[5], row[8]
            hist_2_img = utils.encode_image(
                utils.get_prox_path(row[0], hist_2_frame))
            hist_1_img = utils.encode_image(
                utils.get_prox_path(row[0], hist_1_frame))
            hist_0_img = utils.encode_image(
                utils.get_prox_path(row[0], hist_0_frame))
            hist_2_label, hist_1_label, hist_0_label = eval(
                row[3]), eval(row[6]), eval(row[9])
            next_1_label, next_2_label, next_3_label = eval(
                row[12]), eval(row[15]), eval(row[18])

            if args.horizon == 1:
                target_label = next_1_label
            elif args.horizon == 2:
                target_label = next_2_label
            elif args.horizon == 3:
                target_label = next_3_label
            else:
                raise Exception(f"Horizon {args.horizon} is not supported")

            content, prompt = utils.load_prompt(
                model.model_id, args.style, args.horizon, icl_set, args.autoreg,
                hist_2_img, hist_2_label, hist_1_img, hist_1_label, hist_0_img, hist_0_label)
            start = time.time()
            response = model.query(content, prompt)
            resp_time = time.time() - start
            response = utils.format_response(response)
            prediction = response["prediction"]
            print("Response time: {:.3f}s".format(resp_time))
            print("Hist labels: {}, {}, {}".format(
                hist_2_label, hist_1_label, hist_0_label))
            print("Prediction: {}".format(prediction))
            print("Target label: {}".format(target_label))

            # Logging
            if args.log_prompt:
                log_name = f"{log_path_seq}/prom_{args.model}.txt"
                model.log(content, prompt, log_name)
            if args.log_response:
                log_name = f"{log_path_seq}/resp_{args.model}.json"
                model.log_json(response, log_name)

            # Evaluation
            acc_score = compute_accuracy_score(prediction, target_label)
            edit_dist = compute_edit_distance(prediction, target_label)
            cos_sim = compute_cosine_similarity(prediction, target_label)
            print("Accuracy score: {:.3f}".format(acc_score))
            # print("Edit distance: {:.3f}".format(edit_dist))
            print("Cosine similarity: {:.3f}".format(cos_sim))

            log_data_seq.append([i, row[0], acc_score, cos_sim, edit_dist, resp_time,
                                 response.get(
                                     "caption"), prediction, args.horizon,
                                 hist_2_label, hist_1_label, hist_0_label,
                                 next_1_label, next_2_label, next_3_label,
                                 hist_2_frame, hist_1_frame, hist_0_frame, icl_set])
            print("==================== Seed {}/{}, {}/{} Finished ====================".format(
                s+1, args.seed, i+1, len(eval_set)))

        df_seq = pd.DataFrame(
            log_data_seq, columns=["idx", "sequence", "accuracy_score", "cosine_similarity", "edit_distance",
                                   "response_time", "caption", "prediction", "horizon",
                                   "hist_2_label", "hist_1_label", "hist_0_label",
                                   "next_1_label", "next_2_label", "next_3_label",
                                   "hist_2_frame", "hist_1_frame", "hist_0_frame", "icl_dataset"])
        df_seq.to_csv(f"{log_path_seed}/result_seq.csv", index=False)
        print("Seed {}, Avg. accuracy score: {:.3f}".format(
            s+1, df_seq["accuracy_score"].mean()))
        # print("Seed {}, Avg. edit distance: {:.3f}".format(s+1, df["edit_distance"].mean()))
        print("Seed {}, Avg. cosine similarity: {:.3f}".format(
            s+1, df_seq["cosine_similarity"].mean()))

        log_data_seed.append([s, model.model_id, args.style, args.icl, args.n_exp, args.autoreg, args.horizon,
                              df_seq["accuracy_score"].mean(),
                              df_seq["cosine_similarity"].mean(),
                              df_seq["edit_distance"].mean(), df_seq["response_time"].mean()])
    df_seed = pd.DataFrame(
        log_data_seed, columns=["seed", "vlm", "prompt_style", "icl", "n_exp", "autoreg", "horizon",
                                "accuracy_score", "cosine_similarity", "edit_distance", "response_time"])
    df_seed.to_csv(f"{log_path_root}/result_seed.csv", index=False)
    print("Overall avg. accuracy score: {:.3f}".format(
        df_seed["accuracy_score"].mean()))
    print("Overall avg. cosine similarity: {:.3f}".format(
        df_seed["cosine_similarity"].mean()))
    print("Overall avg. response time: {:.3f}s".format(
        df_seed["response_time"].mean()))

    result_dict = {
        "Experiment": curr_time,
        "VLM": args.model,
        "Visual Representation": args.style,
        "ICL": args.n_exp,
        "AutoReg": args.autoreg,
        "Accuracy": df_seed["accuracy_score"].mean(),
        "Cosine": df_seed["cosine_similarity"].mean(),
        "ED": df_seed["edit_distance"].mean()
    }
    utils.save_result(args.model, log_path=args.log_path, result=result_dict)
