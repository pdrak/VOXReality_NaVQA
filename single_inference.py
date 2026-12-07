from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import jellyfish
import sacrebleu
import torch
import time
import json
from core import set_seeds
from service_main import process_answer

sample_id = 2000

json_file = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\vqa_data.json"
model_path = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\trained_model_new_A\\best"
max_question_length = 4
max_answer_length = 169
process_the_answer = True
show_image = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
deterministic_answer = True
optimizations = False
set_seeds(device_optimizations=optimizations)

model = BlipForQuestionAnswering.from_pretrained(model_path)
processor = BlipProcessor.from_pretrained(model_path)
model.to(device)
model.eval()

with open(json_file, "r", encoding="utf-8") as file:
    dataset = json.load(file)
    assert sample_id >= 0 and sample_id < len(dataset)
    image_path = dataset[sample_id]['image_path']
    question = dataset[sample_id]['question'].lower()
    reference_answer = dataset[sample_id]['answer'].lower()

image = Image.open(image_path).convert("RGB")
input = processor(images=image, text=question, return_tensors="pt", padding="max_length", max_length=max_question_length, truncation=True).to(model.device)

t1 = time.time()
with torch.no_grad():
    outputs = model.generate(**input, max_length=max_answer_length, do_sample=False, num_beams=1) if deterministic_answer \
        else model.generate(**input, max_length=max_answer_length, do_sample=True, temperature=0.4, num_beams=4)
answer = processor.decode(outputs[0], skip_special_tokens=True).lower()
t1 = time.time() - t1

if process_the_answer:
    reference_answer = process_answer(question, reference_answer)
    assert reference_answer != "I am so sorry, I am not sure."
    answer = process_answer(question, answer)
    assert answer != "I am so sorry, I am not sure."

if show_image:
    image.show()

print("\nQUESTION: \n" + question)
print("\nREFERENCE ANSWER: \n" + reference_answer)
print("\nPREDICTED ANSWER: \n" + answer)

print("\nTIME TO AUTOREGRESSIVELY GENERATE ANSWER: " + str(round(t1,2)) +"s")
jaro_winkler = round(jellyfish.jaro_winkler_similarity(answer, reference_answer), 2)
print("METRIC JARO-WINKLER SIMILARITY: " + str(jaro_winkler))
levenshtein = jellyfish.levenshtein_distance(answer, reference_answer)
print("METRIC LEVENSHTEIN DISTANCE: " + str(levenshtein))
bleu = round(sacrebleu.corpus_bleu([answer], [[reference_answer]]).score, 2)
print("METRIC BLEU: " + str(bleu) + "\n")
