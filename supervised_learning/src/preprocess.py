##
## EPITECH PROJECT, 2025
## G-AIA-400-MPL-4-1-cvrie-1
## File description:
## preprocess.py
##

import numpy as np
import os
from sklearn.datasets import make_classification
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter

import cv2


def resize_image(image):
    height, width = image.shape[:2]
    size = min(height, width)
    x = (width - size) // 2
    y = (height - size) // 2

    cropped = image[y:y + size, x:x + size]

    return cv2.resize(cropped, (128, 128))


def grayscale_image(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_image(image):
    return image / 255.0

def hist_equalize(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(image)

    return cl1

def remove_noise(image):
    return cv2.GaussianBlur(image, (3,3), 0)


def preprocess_image(path):
    image = cv2.imread(path)

    image = resize_image(image)
    image = grayscale_image(image)
    image = hist_equalize(image)
    image = remove_noise(image)

    return image

def preprocess_dataset(source_dir, output_dir):

    if (os.path.isdir(output_dir)):
        print("The dataset has already been preprocessed.")
        return
    else:
        print("Preprocessing of the dataset in progress.")
        os.makedirs(output_dir, exist_ok=True)

    for dir_name, _, file_list in os.walk(source_dir):
        for file in file_list:
            if not file.lower().endswith(".jpg"):
                continue

            src_path = os.path.join(dir_name, file)

            rel_dir = os.path.relpath(dir_name, source_dir)
            dst_dir = os.path.join(output_dir, rel_dir)
            os.makedirs(dst_dir, exist_ok=True)

            dst_path = os.path.join(dst_dir, file)
            new_image = preprocess_image(src_path)

            ok = cv2.imwrite(dst_path, new_image)
            if not ok:
                print(f"Impossible de créer le fichier: {dst_path}")
