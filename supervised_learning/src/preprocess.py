##
## EPITECH PROJECT, 2025
## G-AIA-400-MPL-4-1-cvrie-1
## File description:
## preprocess.py
##

import numpy as np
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
    image = normalize_image(image)

    return image
