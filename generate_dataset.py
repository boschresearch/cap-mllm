import argparse
import pandas as pd
import os
from dotenv import load_dotenv
load_dotenv()
PROX_PATH = os.getenv("PROX_PATH")
DATA_PATH = "data/eval_set_full.csv"
FPS = 30
SEQUENCE_TIME = 5
START_INTERVAL = 1.5


def read_prox_pkl(test_set=False):
    project_folder = os.path.join(PROX_PATH, "PROX-S/interaction_semantics")
    if test_set:
        file = 'test.pkl'
    else:
        file = 'train.pkl'
    data = pd.read_pickle(os.path.join(project_folder, file))
    df = pd.DataFrame(data).drop(columns=["smplx_param"])
    return data, df


def extract_eval_set(sequence_time=SEQUENCE_TIME, start_diff=START_INTERVAL,
                     fps=FPS, data_path=DATA_PATH, test_set=False):
    """
    Extracting the evaluation dataset for behavior prediction from PROX-S interaction labels. 
    """
    prox_labels, _ = read_prox_pkl(test_set)
    pred_dist = sequence_time * fps
    start_dist = int(start_diff * fps)
    data_end = len(prox_labels) - pred_dist
    i = 0
    eval_set = []
    sequence = ''
    frame_mismatch = 0

    while i < data_end:
        hist_2 = prox_labels[i]
        hist_1 = prox_labels[i+fps]
        hist_0 = prox_labels[i+fps*2]
        sequence = hist_2["sequence"]
        next_1 = prox_labels[i+fps*3]
        next_2 = prox_labels[i+fps*4]
        next_3 = prox_labels[i+fps*5]
        if sequence == next_3["sequence"]:
            if next_3["frame_idx"] != hist_2["frame_idx"]+pred_dist:
                frame_mismatch += 1
            else:
                eval_set.append([sequence, hist_2["frame_idx"], hist_2["frame_name"], hist_2["interaction_labels"],
                                 hist_1["frame_idx"], hist_1["frame_name"], hist_1["interaction_labels"],
                                 hist_0["frame_idx"], hist_0["frame_name"], hist_0["interaction_labels"],
                                 next_1["frame_idx"], next_1["frame_name"], next_1["interaction_labels"],
                                 next_2["frame_idx"], next_2["frame_name"], next_2["interaction_labels"],
                                 next_3["frame_idx"], next_3["frame_name"], next_3["interaction_labels"]])
            i = i + start_dist
        else:
            # Find first idx of next seq
            while i < data_end:
                i = i + 1
                if sequence != prox_labels[i]["sequence"]:
                    break
            # Skip first frames of seq (unnatural pose)
            if prox_labels[i]["frame_idx"] == 0:
                i = i + 60

    eval_df = pd.DataFrame(eval_set, columns=["sequence", "hist_2_idx", "hist_2_name", "hist_2_labels",
                                              "hist_1_idx", "hist_1_name", "hist_1_labels",
                                              "hist_0_idx", "hist_0_name", "hist_0_labels",
                                              "next_1_idx", "next_1_name", "next_1_labels",
                                              "next_2_idx", "next_2_name", "next_2_labels",
                                              "next_3_idx", "next_3_name", "next_3_labels"])

    # Export as DataFrame to csv file
    with open(data_path, 'w') as f:
        df_string = eval_df.to_csv(index=False)
        f.write(df_string)

    print("Size of extracted eval set:", len(eval_set),
          "Removed Frame mismatchs:", frame_mismatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract Human Behavior Prediction Dataset from PROX and PROX-S",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--seq-time",
                        action="store", type=int, dest="seq_time", default=SEQUENCE_TIME,
                        help="Time of each data sequence (seconds between input frame and target)")
    parser.add_argument("--start-diff",
                        action="store", type=float, dest="start_diff", default=START_INTERVAL,
                        help="Time difference to the input frame of the next sequence for prediction (overlapping if < seq_time)")
    parser.add_argument("--test_set",
                        action="store_true", dest="test_set", default=False,
                        help="Use PROX-S test set not train")
    parser.add_argument("--data-path",
                        action="store", type=str, dest="data_path", default=DATA_PATH,
                        help="Path to save dataset")
    args = parser.parse_args()

    extract_eval_set(sequence_time=args.seq_time, start_diff=args.start_diff,
                     fps=FPS, data_path=args.data_path, test_set=args.test_set)
