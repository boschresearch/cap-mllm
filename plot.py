import argparse
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import os
import pandas as pd


LOG_PATH = "logs/"
IMAGE_PATH = "images/"


def print_results(log_file: str):
    result_df = pd.read_csv(log_file)
    print("VLM: {}".format(result_df["vlm"][0]))
    print("Visual representation: {}".format(result_df["prompt_style"][0]))
    if result_df["icl"][0]:
        print("Num ICL example: {}".format(result_df["n_exp"][0]))
    if result_df["autoreg"][0]:
        print("AutoReg On")
    print("Accuracy score: {:.3f}".format(result_df["accuracy_score"].mean()))
    print("Cosine similarity: {:.3f}".format(
        result_df["cosine_similarity"].mean()))
    print("Edit distance: {:.3f}".format(result_df["edit_distance"].mean()))
    print("Response time: {:.3f}s".format(result_df["response_time"].mean()))


def count_static_prediction(result_file: str):
    result_df = pd.read_csv(result_file)
    logs_files = result_df["Experiment"]
    for i, log_file in enumerate(logs_files):
        log_seed_path = os.path.join(LOG_PATH, log_file, "result_seed.csv")
        tp, tn, fp, fn = 0, 0, 0, 0
        total = 0
        if os.path.exists(log_seed_path):
            result_seed = pd.read_csv(log_seed_path)
            if "horizon" in result_seed.columns:
                horizon = result_seed["horizon"][0]
            else:
                horizon = 3
            print("VLM: {}".format(result_seed["vlm"][0]))
            print("Visual representation: {}".format(
                result_seed["prompt_style"][0]))
            print("Horizon: {}".format(horizon))
        for j in range(0, 5):
            log_file_path = os.path.join(
                LOG_PATH, log_file, f"seed_{j:02d}", "result_seq.csv")
            if os.path.exists(log_file_path):
                result = pd.read_csv(log_file_path)
                total += len(result["prediction"])
                if horizon == 1:
                    target_list = result["next_1_label"]
                elif horizon == 2:
                    target_list = result["next_2_label"]
                elif horizon == 3:
                    target_list = result["next_3_label"]
                else:
                    raise Exception("Unknown horizon")
                prediction_list = result["prediction"]
                hist_list = result["hist_0_label"]
                for hist, pred, target in zip(hist_list, prediction_list, target_list):
                    if pred == hist:
                        if target == hist:
                            tp += 1
                        else:
                            tn += 1
                    else:
                        if target == hist:
                            fn += 1
                        else:
                            fp += 1
        print(
            "True positive: {:.3f} / True negative: {:.3f}".format(tp/total, tn/total))
        print(
            "False positive: {:.3f} / False negative: {:.3f}".format(fp/total, fn/total))


def icl_bar_plots(log_file: str, selected_cat: list = None):
    result_df = pd.read_csv(log_file)

    vis_types = ['blind', 'img', 'seq', 'cap']
    vis_types_ticks = {'blind': '\n\nBlind', 'img': '\n\nImage',
                       'seq': '\n\nSequence', 'cap': '\n\nCaption'}
    # Map ICL values to category names
    icl_to_category = {
        0: 'Zero-Shot',
        1: 'ICL_1',
        2: 'ICL_2',
        3: 'ICL_3',
        4: 'ICL_4',
        5: 'ICL_5',
        8: 'ICL_8',
        10: 'ICL_10',
        15: 'ICL_15'
    }
    full_categories = list(icl_to_category.values()) + ['ICL_15 +\nAutoReg']
    if selected_cat:
        categories = [cat for cat in selected_cat if cat in full_categories]
        categories = selected_cat
    else:
        categories = full_categories
    vlm = result_df['VLM'].values[0]

    # Create reversed mapping for data filtering
    category_to_icl = {v: k for k, v in icl_to_category.items()}

    fig, ax = plt.subplots(figsize=(16, 4))
    bar_width = 0.35

    plot_data = {}
    for vis_type in vis_types:
        plot_data[vis_type] = {
            'Accuracy': [0] * len(categories),
            'Cosine': [0] * len(categories),
            'ED': [0] * len(categories),
            'Has_Data': [False] * len(categories)
        }
        type_data = result_df[result_df['Visual Representation'] == vis_type]

        # Process each category
        for i, category in enumerate(categories):
            if category == 'ICL_15 +\nAutoReg':
                # Get AutoReg=True data
                autoreg_data = type_data[(type_data['AutoReg'] == True) & (
                    type_data['ICL'] == 15)]
                if not autoreg_data.empty:
                    plot_data[vis_type]['Accuracy'][i] = autoreg_data['Accuracy'].values[0]
                    plot_data[vis_type]['Cosine'][i] = autoreg_data['Cosine'].values[0]
                    plot_data[vis_type]['ED'][i] = autoreg_data['ED'].values[0]
                    plot_data[vis_type]['Has_Data'][i] = True
            else:
                # Get ICL data based on the category
                icl_value = category_to_icl.get(
                    category, 0)  # Default to 0 if not found
                icl_data = type_data[(type_data['ICL'] == icl_value) & (
                    type_data['AutoReg'] == False)]
                if not icl_data.empty:
                    plot_data[vis_type]['Accuracy'][i] = icl_data['Accuracy'].values[0]
                    plot_data[vis_type]['Cosine'][i] = icl_data['Cosine'].values[0]
                    plot_data[vis_type]['ED'][i] = icl_data['ED'].values[0]
                    plot_data[vis_type]['Has_Data'][i] = True

    # Create clusters for each visual representation type
    num_clusters = len(vis_types)
    num_categories = len(categories)
    cluster_width = num_categories * (bar_width * 2 + 0.1)

    # Position of each cluster
    cluster_positions = np.arange(num_clusters) * (cluster_width + 1.5)

    # Colors
    accuracy_color = 'lightgreen'
    cosine_color = 'salmon'
    ed_color = 'skyblue'

    # Create bars and add labels
    for i, vis_type in enumerate(vis_types):
        for j, category in enumerate(categories):
            if plot_data[vis_type]['Has_Data'][j]:
                position = cluster_positions[i] + j * (bar_width * 2 + 0.1)
                acc_color = accuracy_color
                cos_color = cosine_color

                # Cosine similarity bar (in back)
                cosine_bar = ax.bar(position, plot_data[vis_type]['Cosine'][j],
                                    width=bar_width*2, color=cos_color, edgecolor='black', alpha=0.5)

                # Accuracy score bar (in middle)
                accuracy_bar = ax.bar(position, plot_data[vis_type]['Accuracy'][j],
                                      width=bar_width*1.7, color=acc_color, edgecolor='black', alpha=0.7)

                # Edit Distance bar (in front)
                ed_bar = ax.bar(position, plot_data[vis_type]['ED'][j],
                                width=bar_width*1.5, color=ed_color, edgecolor='black', alpha=0.8)

                # Add values on top of the accuracy bar (which is in front)
                ax.annotate(f"{plot_data[vis_type]['Accuracy'][j]:.3f}",
                            xy=(position, plot_data[vis_type]['Accuracy'][j]),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

                # Add ED value if it's higher than accuracy but lower than cosine
                if (plot_data[vis_type]['ED'][j] < plot_data[vis_type]['Accuracy'][j] and
                        plot_data[vis_type]['ED'][j] < plot_data[vis_type]['Cosine'][j]):
                    ax.annotate(f"{plot_data[vis_type]['ED'][j]:.3f}",
                                xy=(position, plot_data[vis_type]['ED'][j]),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8, color='black')

                # Add cosine value slightly below the top of the cosine bar if it's visible
                if plot_data[vis_type]['Cosine'][j] > plot_data[vis_type]['Accuracy'][j]:
                    ax.annotate(f"{plot_data[vis_type]['Cosine'][j]:.3f}",
                                xy=(position,
                                    plot_data[vis_type]['Cosine'][j]),
                                xytext=(0, -15),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8, color='darkred')

    # Add legend
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=accuracy_color,
                      alpha=0.8, edgecolor='black'),
        plt.Rectangle((0, 0), 1, 1, color=cosine_color,
                      alpha=0.5, edgecolor='black'),
        plt.Rectangle((0, 0), 1, 1, color=ed_color,
                      alpha=0.7, edgecolor='black')
    ]
    ax.legend(legend_handles,
              # Updated legend labels
              ['Accuracy Score', 'Cosine Similarity', 'Edit Distance'],
              loc='lower center', fontsize=10, bbox_to_anchor=(0.5, 0),
              ncol=3, frameon=True, fancybox=True, shadow=True)

    # Set cluster labels on x-axis
    ax.set_xticks(cluster_positions + (cluster_width / 2) -
                  (bar_width * 2 + 0.1) / 2)
    ax.set_xticklabels([vis_types_ticks[vt] for vt in vis_types],
                       fontsize=12, fontweight='bold')

    # Add category labels under each cluster
    for i, vis_type in enumerate(vis_types):
        for j, category in enumerate(categories):
            if plot_data[vis_type]['Has_Data'][j]:
                position = cluster_positions[i] + j * (bar_width * 2 + 0.1)
                ax.annotate(category,
                            xy=(position, 0),
                            xytext=(0, -5),
                            textcoords="offset points",
                            ha='center', va='top', fontsize=8, rotation=45)

    # ax.set_title(f'Performance of {vlm} Across Visual Representations',
    #              fontsize=16, fontweight='bold')
    # ax.set_xlabel('Visual Representation', fontsize=14)
    ax.set_ylabel('Value', fontsize=14)
    fig.text(0.01, 0.5, f'{vlm}', fontsize=16, fontweight='bold',
             rotation=90, va='center', ha='center')

    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(10))

    # Adjust layout and add extra bottom padding to prevent overlap
    plt.subplots_adjust(bottom=0.25, left=0.02)
    plt.tight_layout(rect=[0.02, 0, 1, 1])
    fig.savefig(os.path.join(IMAGE_PATH, f"{vlm}.png"), dpi=300)


def icl_bar_plots_llava(log_file: str, img_path: str = IMAGE_PATH):
    result_df = pd.read_csv(log_file)

    vis_types = ['blind', 'img', 'seq', 'cap']
    vis_types_ticks = {'blind': '\n\nBlind', 'img': '\n\nImage',
                       'seq': '\n\nSequence', 'cap': '\n\nCaption'}

    # Map ICL values to category names
    icl_to_category = {
        0: 'Zero-Shot',
        5: 'ICL_5',
        10: 'ICL_10',
        15: 'ICL_15'
    }

    # Define different categories for different visual representations
    categories_by_visrep = {
        'blind': ['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'ICL_15 +\nAutoReg'],
        'img': ['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'Zero-Shot +\nAutoReg'],
        'seq': ['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'Zero-Shot +\nAutoReg'],
        'cap': ['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'Zero-Shot +\nAutoReg']
    }

    # Create reversed mapping for data filtering
    category_to_icl = {v: k for k, v in icl_to_category.items()}

    vlm = result_df['VLM'].values[0]

    fig, ax = plt.subplots(figsize=(16, 4))
    bar_width = 0.35

    plot_data = {}
    for vis_type in vis_types:
        categories = categories_by_visrep[vis_type]
        plot_data[vis_type] = {
            'Accuracy': [0] * len(categories),
            'Cosine': [0] * len(categories),
            'ED': [0] * len(categories),
            'Has_Data': [False] * len(categories),
            'Categories': categories
        }
        type_data = result_df[result_df['Visual Representation'] == vis_type]

        # Process each category
        for i, category in enumerate(categories):
            if category == 'ICL_15 +\nAutoReg':
                # For blind representation: ICL 15 with AutoReg=True
                autoreg_data = type_data[(type_data['AutoReg'] == True) & (
                    type_data['ICL'] == 15)]
                if not autoreg_data.empty:
                    plot_data[vis_type]['Accuracy'][i] = autoreg_data['Accuracy'].values[0]
                    plot_data[vis_type]['Cosine'][i] = autoreg_data['Cosine'].values[0]
                    if 'ED' in autoreg_data.columns:
                        plot_data[vis_type]['ED'][i] = autoreg_data['ED'].values[0]
                    plot_data[vis_type]['Has_Data'][i] = True
            elif category == 'Zero-Shot +\nAutoReg':
                # For img, seq, cap: ICL 0 with AutoReg=True
                autoreg_data = type_data[(type_data['AutoReg'] == True) & (
                    type_data['ICL'] == 0)]
                if not autoreg_data.empty:
                    plot_data[vis_type]['Accuracy'][i] = autoreg_data['Accuracy'].values[0]
                    plot_data[vis_type]['Cosine'][i] = autoreg_data['Cosine'].values[0]
                    if 'ED' in autoreg_data.columns:
                        plot_data[vis_type]['ED'][i] = autoreg_data['ED'].values[0]
                    plot_data[vis_type]['Has_Data'][i] = True
            else:
                # Get ICL data based on the category
                icl_value = category_to_icl.get(
                    category, 0)  # Default to 0 if not found
                icl_data = type_data[(type_data['ICL'] == icl_value) & (
                    type_data['AutoReg'] == False)]
                if not icl_data.empty:
                    plot_data[vis_type]['Accuracy'][i] = icl_data['Accuracy'].values[0]
                    plot_data[vis_type]['Cosine'][i] = icl_data['Cosine'].values[0]
                    if 'ED' in icl_data.columns:
                        plot_data[vis_type]['ED'][i] = icl_data['ED'].values[0]
                    plot_data[vis_type]['Has_Data'][i] = True

    # Create clusters for each visual representation type
    num_clusters = len(vis_types)
    max_categories = max([len(plot_data[vt]['Categories'])
                         for vt in vis_types])
    cluster_width = max_categories * (bar_width * 2 + 0.1)

    # Position of each cluster
    cluster_positions = np.arange(num_clusters) * (cluster_width + 1.5)

    # Colors
    accuracy_color = 'lightgreen'
    cosine_color = 'salmon'
    ed_color = 'skyblue'

    # Create bars and add labels
    for i, vis_type in enumerate(vis_types):
        categories = plot_data[vis_type]['Categories']
        for j, category in enumerate(categories):
            if plot_data[vis_type]['Has_Data'][j]:
                position = cluster_positions[i] + j * (bar_width * 2 + 0.1)

                # Cosine similarity bar (in back)
                cosine_bar = ax.bar(position, plot_data[vis_type]['Cosine'][j],
                                    width=bar_width*2, color=cosine_color, edgecolor='black', alpha=0.5)

                # Accuracy score bar (in middle)
                accuracy_bar = ax.bar(position, plot_data[vis_type]['Accuracy'][j],
                                      width=bar_width*1.7, color=accuracy_color, edgecolor='black', alpha=0.7)

                # Check if ED data exists before plotting
                if 'ED' in result_df.columns:
                    # Edit Distance bar (in front)
                    ed_bar = ax.bar(position, plot_data[vis_type]['ED'][j],
                                    width=bar_width*1.5, color=ed_color, edgecolor='black', alpha=0.8)

                    # Add ED value only if not zero - MODIFIED
                    if plot_data[vis_type]['ED'][j] > 0:
                        ax.annotate(f"{plot_data[vis_type]['ED'][j]:.3f}",
                                    xy=(position,
                                        plot_data[vis_type]['ED'][j]),
                                    xytext=(0, 3),
                                    textcoords="offset points",
                                    ha='center', va='bottom', fontsize=8, color='black')

                # Add accuracy value only if not zero - MODIFIED
                if plot_data[vis_type]['Accuracy'][j] > 0:
                    ax.annotate(f"{plot_data[vis_type]['Accuracy'][j]:.3f}",
                                xy=(position,
                                    plot_data[vis_type]['Accuracy'][j]),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8, color='black')

                # Add cosine value only if not zero - MODIFIED
                if plot_data[vis_type]['Cosine'][j] > 0:
                    ax.annotate(f"{plot_data[vis_type]['Cosine'][j]:.3f}",
                                xy=(position,
                                    plot_data[vis_type]['Cosine'][j]),
                                xytext=(0, -15),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8, color='darkred')

    # Add legend
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=accuracy_color,
                      alpha=0.7, edgecolor='black'),
        plt.Rectangle((0, 0), 1, 1, color=cosine_color,
                      alpha=0.5, edgecolor='black')
    ]
    legend_labels = ['Accuracy Score', 'Cosine Similarity']

    # Add ED to legend only if the column exists
    if 'ED' in result_df.columns:
        legend_handles.append(plt.Rectangle(
            (0, 0), 1, 1, color=ed_color, alpha=0.8, edgecolor='black'))
        legend_labels.append('Edit Distance')

    ax.legend(legend_handles, legend_labels,
              loc='lower center', fontsize=10, bbox_to_anchor=(0.5, 0),
              ncol=3, frameon=True, fancybox=True, shadow=True)

    # Set cluster labels on x-axis
    ax.set_xticks(cluster_positions + (cluster_width / 2) -
                  (bar_width * 2 + 0.1) / 2)
    ax.set_xticklabels([vis_types_ticks[vt] for vt in vis_types],
                       fontsize=12, fontweight='bold')

    # Add category labels under each cluster
    for i, vis_type in enumerate(vis_types):
        categories = plot_data[vis_type]['Categories']
        for j, category in enumerate(categories):
            if plot_data[vis_type]['Has_Data'][j]:
                position = cluster_positions[i] + j * (bar_width * 2 + 0.1)
                ax.annotate(category,
                            xy=(position, 0),
                            xytext=(0, -5),
                            textcoords="offset points",
                            ha='center', va='top', fontsize=8, rotation=45)

    # ax.set_title(f'Performance of {vlm} Across Visual Representations',
    #              fontsize=16, fontweight='bold')
    # ax.set_xlabel('Visual Representation', fontsize=14)
    ax.set_ylabel('Value', fontsize=14)
    fig.text(0.01, 0.5, f'{vlm}', fontsize=16, fontweight='bold',
             rotation=90, va='center', ha='center')

    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(10))

    # Adjust layout and add extra bottom padding to prevent overlap
    plt.subplots_adjust(bottom=0.25, left=0.02)
    plt.tight_layout(rect=[0.02, 0, 1, 1])
    fig.savefig(os.path.join(img_path, f"{vlm}.png"), dpi=300)


if __name__ == "__main__":
    icl_bar_plots(os.path.join(LOG_PATH, "result_gpt-4o.csv"),
                  selected_cat=['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'ICL_15 +\nAutoReg'])
    icl_bar_plots(os.path.join(LOG_PATH, "result_gpt-4o-mini.csv"),
                  selected_cat=['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'ICL_15 +\nAutoReg'])
    icl_bar_plots(os.path.join(LOG_PATH, "result_Qwen2-VL-72B-Instruct.csv"),
                  selected_cat=['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'ICL_15 +\nAutoReg'])
    icl_bar_plots(os.path.join(LOG_PATH, "result_Qwen2-VL-7B-Instruct.csv"),
                  selected_cat=['Zero-Shot', 'ICL_5', 'ICL_10', 'ICL_15', 'ICL_15 +\nAutoReg'])
    icl_bar_plots_llava(os.path.join(
        LOG_PATH, "result_LLaVA-NeXT-Video-34B-DPO-hf.csv"))
    icl_bar_plots_llava(os.path.join(
        LOG_PATH, "result_LLaVA-NeXT-Video-7B-DPO-hf.csv"))
