import editdistance
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertTokenizer, BertModel
import torch


BERT_TOKENIZER = BertTokenizer.from_pretrained('bert-base-uncased')
BERT_MODEL = BertModel.from_pretrained('bert-base-uncased')
BERT_MODEL.eval()  # Set the model to evaluation mode


def compute_accuracy_score(prediction: list, ground_truth: list) -> float:
    """
    Compute an accuracy-like score based on the overlap between prediction and ground truth interaction labels.
    The score is calculated as:
        Accuracy = (2 * |P ∩ G|) / (|P| + |G|)

    :param prediction: List of predicted interaction labels.
    :param ground_truth: List of ground truth interaction labels.
    :return: Accuracy score (0 to 1, where 1 is a perfect match).
    """
    if len(prediction) == 0:
        return 0

    pred_set = set(prediction)
    gt_set = set(ground_truth)
    intersection = len(pred_set & gt_set)
    union = len(pred_set) + len(gt_set)
    if union == 0:
        return 1.0  # Both empty, perfect match

    return (2 * intersection) / union


def compute_edit_distance(prediction: list, ground_truth: list) -> float:
    """
    Compute the edit distance between the predicted interaction labels and the ground truth labels.
    The edit distance is the minimum number of operations (insertions, deletions, substitutions) required
    to transform one list into the other, computed at the character level.

    :param prediction: List of predicted interaction labels.
    :param ground_truth: List of ground truth interaction labels.
    :return: Normalized character-level edit distance (0 to 1, where 0 is perfect match)
    """
    if len(prediction) == 0:
        return 1

    max_len = max(len(prediction), len(ground_truth))
    pred_padded = prediction + [""] * (max_len - len(prediction))
    gt_padded = ground_truth + [""] * (max_len - len(ground_truth))
    total_distance = sum(editdistance.eval(p, g)
                         for p, g in zip(pred_padded, gt_padded))
    max_possible_distance = sum(max(len(p), len(g))
                                for p, g in zip(pred_padded, gt_padded))

    return total_distance / max_possible_distance if max_possible_distance > 0 else 0.0


def get_bert_character_embeddings(text_list: list):
    """
    Get character-level embeddings using BERT for a list of strings.

    :param text_list: List of strings
    :return: Matrix of embeddings where each row corresponds to a string
    """
    all_embeddings = []
    for text in text_list:
        encoded_input = BERT_TOKENIZER(
            text, return_tensors='pt', padding=True, truncation=True)

        with torch.no_grad():
            output = BERT_MODEL(**encoded_input)

        last_hidden_state = output.last_hidden_state
        if last_hidden_state.shape[1] > 2:
            mean_embedding = torch.mean(last_hidden_state[:, 1:-1, :], dim=1)
        else:
            mean_embedding = torch.mean(last_hidden_state, dim=1)

        all_embeddings.append(mean_embedding.numpy().flatten())

    return np.array(all_embeddings)


def compute_cosine_similarity(prediction: list, ground_truth: list) -> float:
    """
    Compute the cosine similarity between predicted interaction labels and ground truth labels using BERT embeddings.
    This helps capture semantic similarity between phrases.

    :param prediction: List of predicted interaction labels.
    :param ground_truth: List of ground truth interaction labels.
    :return: Cosine similarity score (0 to 1, where 1 means identical meaning)
    """
    if len(prediction) == 0:
        return 0

    pred_embeddings = get_bert_character_embeddings(prediction)
    gt_embeddings = get_bert_character_embeddings(ground_truth)

    mean_pred_embedding = np.mean(pred_embeddings, axis=0).reshape(1, -1)
    mean_gt_embedding = np.mean(gt_embeddings, axis=0).reshape(1, -1)

    return cosine_similarity(mean_pred_embedding, mean_gt_embedding)[0][0]
