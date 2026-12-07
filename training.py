from core import CustomVQADataset, calculate_bleu, set_seeds
import os
from PIL import Image
from torch.utils.data import DataLoader
from transformers import BlipProcessor, BlipForQuestionAnswering, BlipConfig, get_cosine_schedule_with_warmup
import torch
from torch.optim import AdamW
from tqdm import tqdm
import mlflow
import random
import math
import numpy as np
import logging

train_json_file = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\train\\vqa_data.json"
train_image_dir = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\train\\images"
# If 'validation_json_file' or 'validation_image_dir' are 'None', then it uses the trainset for validation. To disable validation, set 'validation_coverage=0' below.
validation_json_file = None #"D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\vqa_data.json"
validation_image_dir = None #"D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\images"
save_model_path = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\scheduler_model_1"
#TODO resume_from = None
save_strategy = 0 # [0: best, 1: last, 2: both, 3: all epochs].
mlflow_session_name = os.path.basename(os.path.normpath(save_model_path))
max_question_length = 4
max_answer_length = 169
model_name = "Salesforce/blip-vqa-base"
pretrained = True
batch_size = 16
learning_rate = 8e-6
weight_decay = 0
use_scheduler = True # Cosine annealing that goes from 'learning_rate' down to eps.
num_epochs = 80 # If use_scheduler=True then it also affects the LR rate of decrease (slope) across epochs due to the use of a cosine annealing scheduler.
warmup_epochs = 0 # Linear warmup that goes from eps to 'learning_rate'.
val_every_n_epochs = 1
train_dataset_coverage = 0.03
validation_coverage = 0.04 # 0: no validation.
process_the_answer = False
stop_metric = 100
optimizations = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

set_seeds(device_optimizations=optimizations)
logging.getLogger("mlflow.utils.git_utils").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

assert train_dataset_coverage > 0 and train_dataset_coverage <= 1.0
assert validation_coverage >= 0 and validation_coverage <= 1.0
assert num_epochs >= warmup_epochs and warmup_epochs >= 0
use_trainset_for_validation = True if validation_json_file == None or validation_image_dir == None else False

if pretrained:
    model = BlipForQuestionAnswering.from_pretrained(model_name)
else:
    config = BlipConfig.from_pretrained(model_name)
    model = BlipForQuestionAnswering(config)
model.to(device)
processor = BlipProcessor.from_pretrained(model_name)

train_dataset = CustomVQADataset(train_json_file, train_image_dir, processor, max_question_length, max_answer_length)
num_train_samples = int(math.ceil(train_dataset_coverage * len(train_dataset)))
train_dataset = torch.utils.data.Subset(train_dataset, random.sample(range(0, len(train_dataset)), num_train_samples))
train_loader = DataLoader(train_dataset, batch_size, shuffle=False)

if use_trainset_for_validation:
    print("Will use train dataset for validation.\n")
    num_validation_samples = int(math.ceil(validation_coverage * len(train_dataset)))
    val_dataset = torch.utils.data.Subset(train_dataset, random.sample(range(0, len(train_dataset)), num_validation_samples))
else:
    print("Will use validation dataset for validation.\n")
    val_dataset = CustomVQADataset(validation_json_file, validation_image_dir, processor, max_question_length, max_answer_length)
    num_validation_samples = int(math.ceil(validation_coverage * len(val_dataset)))

val_images = []
val_questions = []
val_reference_answers = []
for v in tqdm(val_dataset, leave=True, desc="Pre-processing validation dataset"):
    val_images.append(Image.open(v["image_path"]).convert("RGB"))
    val_questions.append(v["question"])
    val_reference_answers.append(v["answer"])

num_steps = int(num_epochs * math.ceil(len(train_dataset) / batch_size))
num_warmup_steps = int(warmup_epochs * math.ceil(len(train_dataset) / batch_size))
optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
if use_scheduler:
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_steps)

mlflow.set_tag('mlflow.runName', mlflow_session_name)
print("\nStarting training with " \
    + str(num_train_samples) + " train samples and " \
    + str(num_validation_samples) + " validation samples for a total of " \
    + str(num_steps) + " steps with " \
    + str(num_warmup_steps) + " steps being warmup.\n")

model.train()
num_step = 0
best = (0, 0)
for epoch in range(num_epochs):
    loop = tqdm(train_loader, leave=True)
    batch_losses = []
    num_batch = len(loop)
    batch_id = 1
    for batch in loop:
        input_ids = batch["input_ids"].to(model.device)
        pixel_values = batch["pixel_values"].to(model.device)
        labels = batch["labels"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        
        optimizer.zero_grad()
        # Model evaluation - loss (non autoregressive).
        loss = model(input_ids=input_ids, pixel_values=pixel_values, labels=labels, attention_mask=attention_mask).loss
        if torch.isfinite(loss).all(): # If a batch has infinite/nan loss it will not contribute to training.
            batch_losses.append(loss.item())
            mlflow.log_metric('batch lr', optimizer.param_groups[0]['lr'], step=num_step + 1)
            mlflow.log_metric('batch loss', loss.item(), step=num_step + 1)
            mlflow.set_tag("batch", str(batch_id) + "/" + str(num_batch))
            mlflow.set_tag("step", str(num_step + 1) + "/" + str(num_steps))
            mlflow.set_tag("epoch", str(epoch + 1) + "/" + str(num_epochs))
            loop.set_description(f"Train epoch {epoch + 1}/{num_epochs}")
            loop.set_postfix(loss=loss.item())
            num_step += 1
            
            # Model updates.
            loss.backward()
            optimizer.step()
            if use_scheduler:
                scheduler.step()
        else:
            print("\nWARNING: Loss at epoch " + str(epoch + 1) + " for batch " + str(batch_id) + "/" + str(num_batch) + " was " + str(loss.item()))
        batch_id += 1

    epoch_loss = float(np.average(batch_losses)) #TODO Weighted average. There will be some inaccuracy if last batch is smaller but should be negligible for large-enough datasets.
    mlflow.log_metric('epoch loss', epoch_loss, step=epoch + 1)
    
    if (epoch + 1) % val_every_n_epochs == 0 and num_validation_samples > 0:
        model.eval()
        # Model evaluation - validation (autoregressive).
        bleu = calculate_bleu(model, processor, val_images, val_questions, val_reference_answers, num_validation_samples, max_question_length, max_answer_length, process_the_answer, epoch, num_epochs)
        model.train()
        mlflow.log_metric('bleu', bleu, step=epoch + 1)
        if bleu > best[0]:
            best = (bleu, epoch + 1)
            mlflow.set_tag("best bleu/epoch", str(round(bleu, 2)) + "/" + str(epoch + 1))
            if save_strategy in [0, 2]:
                best_model_path = os.path.join(save_model_path, "best")
                if not os.path.exists(best_model_path):
                    os.makedirs(best_model_path)
                model.save_pretrained(best_model_path)
                processor.save_pretrained(best_model_path)
                print("New best model found and saved (BLEU: " + str(round(best[0], 2)) + ").")
            if best[0] >= stop_metric:
                break
    
    if save_strategy == 3:
        current_model_path = os.path.join(save_model_path, str(epoch + 1))
        if not os.path.exists(current_model_path):
            os.makedirs(current_model_path)
            model.save_pretrained(current_model_path)
            processor.save_pretrained(current_model_path)
            print("Model saved.")

if save_strategy in [1, 2]:
    last_model_path = os.path.join(save_model_path, "last")
    if not os.path.exists(last_model_path):
        os.makedirs(last_model_path)
        model.save_pretrained(last_model_path)
        processor.save_pretrained(last_model_path)
        print("Last epoch model saved.")

print("\nTraining completed with " + str(num_steps - num_step) + " steps skipped due to bad loss calculation.") if best[0] < stop_metric \
    else print("\nTraining completed early due to achieving \'stop_metric\' validation performance.")
print("Best epoch: " + str(best[1]))
print("Best BLEU: " + str(round(best[0], 2)))
