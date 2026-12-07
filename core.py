import json
import sacrebleu
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm
import numpy as np
import random
import re

class CustomVQADataset(Dataset):
    def __init__(self, json_file, image_dir, processor, max_question_length, max_answer_length):
        self.data = json.load(open(json_file, "r"))
        self.image_dir = image_dir
        self.processor = processor
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        answer = item["answer"]
        image_path = os.path.join(self.image_dir, item["image_path"])
        image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(images=image, text=question, return_tensors="pt", padding="max_length", max_length=self.max_question_length, truncation=True)
        inputs["labels"] = self.processor.tokenizer(answer, return_tensors="pt", padding="max_length", max_length=self.max_answer_length, truncation=True)["input_ids"]
        inputs = {key: val.squeeze(0) for key, val in inputs.items()}
        
        inputs["question"] = question
        inputs["answer"] = answer
        inputs["image_path"] = image_path
        # inputs contains "attention_mask" by default.
        return inputs

def calculate_bleu(model, processor, val_images, val_questions, val_reference_answers, num_validation_samples, max_question_length, max_answer_length, process_the_answer, epoch=0, num_epochs=1):
    predictions = []
    references = []
    valloop = tqdm(range(num_validation_samples), leave=True)
    for v in valloop:
        img = val_images[v]
        destination = val_questions[v].lower()
        reference_ans = val_reference_answers[v].lower()
        input = processor(images=img, text=destination, return_tensors="pt", padding="max_length", max_length=max_question_length, truncation=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**input, max_length=max_answer_length, do_sample=False, num_beams=1)
        answer = processor.decode(outputs[0], skip_special_tokens=True).lower()
        if process_the_answer:
            answer = process_answer(destination, answer)
            reference_ans = process_answer(destination, reference_ans)
        predictions.append(answer)
        references.append(reference_ans)
        valloop.set_description(f"Validation epoch {epoch + 1}/{num_epochs}")
    return sacrebleu.corpus_bleu(predictions, [references]).score

def collate_fn(batch):
    images, questions, refs = zip(*batch)
    return list(images), list(questions), list(refs)

def calculate_bleu_batched(model, processor, val_images, val_questions, val_reference_answers, max_question_length, max_answer_length, batch_size, epoch=0, num_epochs=1):
    references = []
    predictions = []
    val_questions = [q.lower() for q in val_questions]
    val_reference_answers = [r.lower() for r in val_reference_answers]
    dataset = list(zip(val_images, val_questions, val_reference_answers))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model.eval()
    for img, destination, refs in tqdm(dataloader, desc=f"Validation epoch {epoch + 1}/{num_epochs}"):
        inputs = processor(images=img, text=destination, return_tensors="pt", padding="max_length", max_length=max_question_length, truncation=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=max_answer_length, do_sample=False, num_beams=1)
        decoded_preds = processor.batch_decode(outputs, skip_special_tokens=True)
        decoded_preds = [pred.lower() for pred in decoded_preds]
        references.extend(refs)
        predictions.extend(decoded_preds)
    return sacrebleu.corpus_bleu(predictions, [references]).score

# The model is trained on lower-case (plus other buggy) data. This function is to format the model answer into a better-looking one, reversing training data-specific heuristics.
def process_answer(destination, answer):
    error_msg = "I am so sorry, I am not sure."
    answer = " ".join(answer.split()) # Do not allow starting, trailing or many whitespaces between words.
    if answer.count(":") != 1:
        return error_msg
    answer = answer.replace(" :", ":")
    answer = answer.replace("start by turning around", "start by turning around.")
    answer = answer.replace("start by turning left", "start by turning left.")
    answer = answer.replace("start by turning right", "start by turning right.")
    answer = answer.replace("start by going forward", "start by going forward.")
    if answer.count(destination) != 2:
        return error_msg
    answer = re.sub(r"(^|[.!?:]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), answer) # Capitalize first leters of sentences.
    sentences = re.split(r'(?<=[.!?:])\s+', answer) # Split sentences.
    sentences[0] = f"{sentences[0]}\n" # Add extra newline after the first sentence.
    if sentences[-1].count("You should now be")==1: # If the last sentence is not part of the directions but the summarization 'You should now be...' add an extra newline before it.
        count_stop_idx = len(sentences) - 1
        sentences[-1] = f"\n{sentences[-1]}"
    else:
        count_stop_idx = len(sentences)
    for i in range(1, count_stop_idx):
        sentences[i] = f"{i}. {sentences[i]}"
    answer = "\n".join(sentences) # Add newline between all sentences.
    return answer

def set_seeds(seed=0, device_optimizations=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = device_optimizations # False: disables device-specific optimizations that might be irreproducible.
