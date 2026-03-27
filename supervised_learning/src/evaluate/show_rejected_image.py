import matplotlib.pyplot as plt
import cv2

def show_rejected_images(paths, labels, label_encoder, n=6):
    plt.figure(figsize=(12, 8))

    displayed_count = 0

    for path, label in zip(paths, labels):
        if displayed_count >= n:
            break

        img = cv2.imread(path)
        if img is None:
            print(f"Image introuvable: {path}")
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        displayed_count += 1
        plt.subplot(2, 3, displayed_count)
        plt.imshow(img, cmap="gray")
        plt.title(f"Label: {label_encoder.classes_[label]}")
        plt.axis("off")

    if displayed_count == 0:
        plt.close()
        print("Aucune image rejetee n'a pu etre chargee.")
        return

    plt.tight_layout()
    plt.show()
