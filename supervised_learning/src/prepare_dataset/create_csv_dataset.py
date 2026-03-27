import glob
import os
import csv


def create_csv(source_dir, overwrite=False):
    # --- Error Handling --- #
    if not os.path.exists(source_dir):
        print(F"Error: folder '{source_dir}' doesn't exist.")
        exit(84)

    folders = os.listdir(source_dir)
    if len(folders) <= 0:
        print(F"Error: folder '{source_dir}' is empty.")
        exit(84)

    # --- Setup --- #

    data_folders = ['COVID-19', 'Normal', 'Pneumonia-Bacterial', 'Pneumonia-Viral']
    folders = ['train', 'test', 'val']
    header = ['Label', 'Filepath']

    # --- Fill Dataset --- #
    for folder in folders:
        path = source_dir + '/' + folder + '/'
        filepath = path + folder + '_dataset.csv'
        
        # Skip or regenerate CSV depending on overwrite option.
        if os.path.exists(filepath) and not overwrite:
            print(f"Csv file '{filepath}' has already been created.")
            continue
        else:
            print(f"Csv file creation for {path + folder}.")
    
        file = open(filepath, mode='w')
        writer = csv.writer(file)

        writer.writerow(header)

        for data_folder in data_folders:
            dir_path = path + data_folder + '/*.jpg'
            images = glob.glob(dir_path)

            for image in images:
                row = [data_folder, image]
                writer.writerow(row)

        file.close()
