import json
from transformers import BlipProcessor

json_file = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\train\\vqa_data.json"
model_name = "Salesforce/blip-vqa-base"

processor = BlipProcessor.from_pretrained(model_name)

with open(json_file, "r", encoding="utf-8") as file:
    dataset = json.load(file)

max_question_length = 0
max_answer_length = 0
for entry in dataset:
    question = entry.get("question", "")
    answer = entry.get("answer", "")
    inputs1 = processor(images=None, text=question, return_tensors="pt")
    inputs2 = processor(images=None, text=answer, return_tensors="pt")
    max_question_length = max(max_question_length, inputs1['input_ids'].shape[1])
    max_answer_length = max(max_answer_length, inputs2['input_ids'].shape[1])

print("Maximum token length for questions: " + str(max_question_length))
print("Maximum token length for answers: " + str(max_answer_length))
