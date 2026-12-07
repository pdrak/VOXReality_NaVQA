from core import CustomVQADataset, calculate_bleu, set_seeds
from transformers import BlipProcessor, BlipForQuestionAnswering
import torch
import random
from tqdm import tqdm
from PIL import Image
import math
from service_main import process_answer

json_file = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\vqa_data.json"
image_dir = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\images"
model_path = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\trained_model_new_B_from_scratch\\best"
max_question_length = 4
max_answer_length = 169
#TODO process_the_answer = True # It will also affect the in-training validation so needs some thought.
dataset_coverage = 0.3
optimizations = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seeds(device_optimizations=optimizations)

assert dataset_coverage > 0 and dataset_coverage <= 1.0

model = BlipForQuestionAnswering.from_pretrained(model_path)
processor = BlipProcessor.from_pretrained(model_path)
model.to(device)
model.eval()

dataset = CustomVQADataset(json_file, image_dir, processor, max_question_length, max_answer_length)
num_validation_samples = int(math.ceil(dataset_coverage * len(dataset)))
val_dataset = torch.utils.data.Subset(dataset, random.sample(range(0, len(dataset)), num_validation_samples))

val_images = []
val_questions = []
val_reference_answers = []
for v in tqdm(val_dataset, leave=True, desc="Pre-processing validation dataset"):
    val_images.append(Image.open(v["image_path"]).convert("RGB"))
    val_questions.append(v["question"])
    val_reference_answers.append(v["answer"])

bleu = calculate_bleu(model, processor, val_images, val_questions, val_reference_answers, num_validation_samples, max_question_length, max_answer_length)
print("Finished validation with " + str(num_validation_samples) + " samples.")
print("METRIC BLEU: " + str(round(bleu, 2)))
