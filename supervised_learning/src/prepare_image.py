import cv2
import numpy as np
from preprocess import normalize_image

def load_images(paths):

    images = []

    for path in paths:
        img = cv2.imread(path)
        if img is None:
            continue

        img = normalize_image(img)
        images.append(img)

    images = np.array(images)

    return images.reshape(images.shape[0], -1)
