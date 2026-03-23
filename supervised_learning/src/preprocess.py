##
## EPITECH PROJECT, 2025
## G-AIA-400-MPL-4-1-cvrie-1
## File description:
## preprocess.py
##

import numpy as np
import os

import cv2

def resize_image(image, size=(64, 64)):
    # height, width = image.shape[:2]
    # size = min(height, width)
    # x = (width - size) // 2
    # y = (height - size) // 2

    # cropped = image[y:y + size, x:x + size]

    return cv2.resize(image, size)


def grayscale_image(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_image(image):
    return image.astype(np.float32) / 255.0

def hist_equalize(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl1 = clahe.apply(image)

    return cl1

def remove_noise(image, kernel_size=(3, 3), sigma=0):
    return cv2.GaussianBlur(image, kernel_size, sigma)


def preprocess_image(
    path,
    image_size=(64, 64),
    to_grayscale=False,
    apply_blur=False,
    blur_kernel_size=(3, 3),
    apply_clahe=True,
    clahe_clip_limit=2.0,
    clahe_tile_grid_size=(8, 8),
):
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")

    image = resize_image(image, size=image_size)

    if to_grayscale:
        image = grayscale_image(image)

    if apply_blur:
        image = remove_noise(image, kernel_size=blur_kernel_size)

    if apply_clahe:
        if len(image.shape) == 3:
            image = grayscale_image(image)
        image = hist_equalize(
            image,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid_size,
        )

    return image


def preprocess_dataset(
    source_dir,
    output_dir,
    image_size=(64, 64),
    to_grayscale=True,
    apply_blur=True,
    blur_kernel_size=(3, 3),
    apply_clahe=True,
    clahe_clip_limit=2.0,
    clahe_tile_grid_size=(8, 8),
):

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
            new_image = preprocess_image(
                src_path,
                image_size=image_size,
                to_grayscale=to_grayscale,
                apply_blur=apply_blur,
                blur_kernel_size=blur_kernel_size,
                apply_clahe=apply_clahe,
                clahe_clip_limit=clahe_clip_limit,
                clahe_tile_grid_size=clahe_tile_grid_size,
            )

            ok = cv2.imwrite(dst_path, new_image)
            if not ok:
                print(f"Impossible de créer le fichier: {dst_path}")
