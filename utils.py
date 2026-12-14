
import os
import random
import numpy as np
import cv2
from tqdm import tqdm
import torch
from sklearn.utils import shuffle
from metrics import precision, recall, F2, dice_score, jac_score
from sklearn.metrics import accuracy_score, confusion_matrix
from skimage.measure import label, regionprops, find_contours
from scipy import ndimage
import numpy as np


""" Seeding the randomness. """
def seeding(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

""" Create a directory """
def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

""" Shuffle the dataset. """
def shuffling(x, y):
    x, y = shuffle(x, y, random_state=42)
    return x, y

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def print_and_save(file_path, data_str):
    print(data_str)
    with open(file_path, "a") as file:
        file.write(data_str)
        file.write("\n")

# def mask_to_border(mask):
#     h, w = mask.shape
#     border = np.zeros((h, w))
#
#     contours = find_contours(mask, 128)
#     for contour in contours:
#         for c in contour:
#             x = int(c[0])
#             y = int(c[1])
#             border[x][y] = 255
#
#     return border

# def mask_to_border(mask):
#     mask = mask.astype(np.bool_)
#     struct = ndimage.generate_binary_structure(2, 2)
#     erode = ndimage.binary_erosion(mask, struct)
#     edges = mask ^ erode
#     return edges * 255.0

def mask_to_border(mask):
    mask = mask > 128
    mask = np.asarray(mask, dtype=np.double)
    gx, gy = np.gradient(mask)
    temp_edge = gy * gy + gx * gx
    temp_edge[temp_edge != 0.0] = 255.0
    kernel = np.ones((2, 2), np.uint8)
    temp_edge = cv2.dilate(temp_edge, kernel, iterations=1)
    temp_edge = np.asarray(temp_edge, dtype=np.uint8)
    
    return temp_edge

def calculate_metrics(y_true, y_pred):
    ## Tensor processing
    y_true = y_true.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()

    y_pred = y_pred > 0.5
    y_pred = y_pred.astype(np.uint8)

    y_true = y_true > 0.5
    y_true = y_true.astype(np.uint8)



    ## Reshape
    y_pred = y_pred.reshape(-1)
    y_true = y_true.reshape(-1)

    ## Score
    score_jaccard = jac_score(y_true, y_pred)
    score_f1 = dice_score(y_true, y_pred)
    score_recall = recall(y_true, y_pred)
    score_precision = precision(y_true, y_pred)
    score_fbeta = F2(y_true, y_pred)
    score_acc = accuracy_score(y_true, y_pred)

    return [score_jaccard, score_f1, score_recall, score_precision, score_acc, score_fbeta]
