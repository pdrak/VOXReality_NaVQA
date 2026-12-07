import os
import shutil
import glob
import sys
from tqdm import tqdm
import re
import json
import random

def create_dataset(images, auxes, out_img_path, out_json_path):
    if not os.path.exists(out_img_path):
        os.makedirs(out_img_path)

    new_images = []
    for i in tqdm(images, desc="Copying images"):
        d = os.path.join(out_img_path, os.path.basename(i))
        shutil.copy(i, d)
        new_images.append(d)

    if len(images) != len(new_images):
        print("Failed to copy all images. Aborting...")
        sys.exit()

    with open(out_json_path, 'w') as json_file:
        json_data = []
        for i in tqdm(range(len(new_images)), desc="Creating " + out_json):
            with open(auxes[i], 'r') as aux_file:
                content = aux_file.read()
                content = content.replace('\\n', ' ') if remove_newlines else content
                content = content.replace('-.', '-').replace('-',' ') if remove_dashes else content
                content = re.sub(r'\s+', ' ', content).strip()
            for match in re.findall(text_pattern, content, re.DOTALL):
                item = {"image_path": new_images[i], "question": match[0].lower(), "answer": match[1].lower()}
                json_data.append(item)
        
        json.dump(json_data, json_file, indent=2)   

    if not os.stat(out_json_path).st_size > 0:
        print("The ouput file " + out_json_path + " seems empty. Aborting...")
        sys.exit()

raw_dataset = "D:\\Datasets\\Kontopoulos_new\\raw"
out_dataset = "D:\\Datasets\\Kontopoulos_new\\small_dataset"
split_train_validation = True
split_train_ratio = 0.9988
random_split_seed = 0
out_json = "vqa_data.json"
out_img_subfolder = "images"
img_ext = ".png"
aux_ext = ".txt"
Q_begin_symbol = "Q:"
A_begin_symbol = "A:"
text_pattern = rf'{re.escape(Q_begin_symbol)}"(.*?)"\s*{re.escape(A_begin_symbol)}"(.*?)"'

remove_newlines = True
remove_dashes = True

all_img = glob.glob(os.path.join(raw_dataset, "*"+img_ext))
all_aux = []
for i in tqdm(all_img, desc="Validating files"):
    if not os.stat(i).st_size > 0:
        print("The image " + i + " seems corrupted. Aborting...")
        sys.exit()
    
    aux = i.split(".")[0] + aux_ext
    if not os.path.lexists(aux):
        print("The image " + i + " does not have its expected " + aux + " auxilery file. Aborting...")
        sys.exit()
    
    if not os.stat(aux).st_size > 0:
        print("The file " + aux + " seems empty. Aborting...")
        sys.exit()
    
    with open(aux, 'r') as aux_file:
        content = aux_file.read()
        q_count = content.count(Q_begin_symbol)
        a_count = content.count(A_begin_symbol)
    
    if q_count < 1:
        print("The file " + aux + " seems to have no questions (rooms). Aborting...")
        sys.exit()
    
    if q_count != a_count:
        print("The file " + aux + " seems to have an unequal number of questions and answers. Aborting...")
        sys.exit()
    
    all_aux.append(aux)

if not split_train_validation:
    create_dataset(all_img, all_aux, os.path.join(out_dataset, out_img_subfolder), os.path.join(out_dataset, out_json))
    
else:
    indices = list(range(len(all_img)))
    random.seed(random_split_seed)
    random.shuffle(indices)
    split_index = int(split_train_ratio * len(indices))
    train_indices = indices[:split_index]
    validation_indices = indices[split_index:]
    train_img = [all_img[i] for i in train_indices]
    train_aux = [all_aux[i] for i in train_indices]
    validation_img = [all_img[i] for i in validation_indices]
    validation_aux = [all_aux[i] for i in validation_indices]
    
    print(f"Splitting dataset into {len(train_indices)} train and {len(validation_indices)} validation samples...")
    create_dataset(train_img, train_aux, os.path.join(out_dataset, "train", out_img_subfolder), os.path.join(out_dataset, "train", out_json))
    create_dataset(validation_img, validation_aux, os.path.join(out_dataset, "validation", out_img_subfolder), os.path.join(out_dataset, "validation", out_json))
    
print("Succesfully prepared dataset at " + out_dataset + ". If " + out_json + "(s) is(are) still empty, check whether the regular expresion used in text_pattern, captures your intention.")
