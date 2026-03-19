import os
import random
import shutil

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

def split_dataset(source_dir, output_dir):

    if (os.path.isdir(output_dir)):
        print("The dataset has already been split.")
        return
    else:
        print("Split of the dataset in progress.")

    classes = os.listdir(source_dir)

    for cls in classes:
        class_path = os.path.join(source_dir, cls)
        images = os.listdir(class_path)

        random.shuffle(images)

        train_end = int(len(images) * train_ratio)
        val_end = int(len(images) * (train_ratio + val_ratio))

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        for split, split_images in zip(
            ["train", "val", "test"],
            [train_images, val_images, test_images]
        ):
            split_dir = os.path.join(output_dir, split, cls)
            os.makedirs(split_dir, exist_ok=True)

            for img in split_images:
                src = os.path.join(class_path, img)
                dst = os.path.join(split_dir, img)
                shutil.copy(src, dst)
