from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from core import set_seeds, process_answer
from transformers import BlipProcessor, BlipForQuestionAnswering
import torch
import uvicorn
import os
from datetime import datetime
import shutil
from PIL import Image

model_path = "./model"
max_question_length = 4
max_answer_length = 169
deterministic_answer = True
optimizations = True
process_the_answer = True
debug_port = 5044
dumps_folder = "history"
aux_ext = ".txt"
Q_begin_symbol = "Q:"
A_begin_symbol = "A:"
time_rounding_decimals = 2
keyfile = None # None: plain http, "key.pem": https
certfile = None # None: plain http, "cert.pem": https
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model.
model = BlipForQuestionAnswering.from_pretrained(model_path)
processor = BlipProcessor.from_pretrained(model_path)
model.to(device)
model.eval()

# Initiate and setup fastAPI and environment.
set_seeds(device_optimizations=optimizations)
if not os.path.exists(dumps_folder):
    os.makedirs(dumps_folder)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["*"])

@app.get("/")
async def read_root() -> dict:
    return {"message": "Welcome to CERTH's API! \nAppend /docs to the URL to enter the web interface."}

@app.post("/navqa/")
async def create_upload_file(file:UploadFile, question:str):
    t1 = datetime.now()
    
    # Get and save input image.
    date_time = t1.strftime("%Y-%m-%d-%H-%M-%S-%f")
    filename, ext = os.path.splitext(file.filename)
    filename = f"{filename}_{date_time}{ext}"
    image_path = os.path.join(dumps_folder, filename)
    with open(image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    image = Image.open(image_path).convert("RGB")
    
    # Infer model.
    question = " ".join(question.split()).lower() # Do not allow starting, trailing or many whitespaces between words.
    input = processor(images=image, text=question, return_tensors="pt", padding="max_length", max_length=max_question_length, truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**input, max_length=max_answer_length, do_sample=False, num_beams=1) if deterministic_answer \
            else model.generate(**input, max_length=max_answer_length, do_sample=True, temperature=0.4, num_beams=4)
    answer = processor.decode(outputs[0], skip_special_tokens=True).lower()
    answer = process_answer(question, answer) if process_the_answer else answer

    # Save and return answer.
    aux_path = os.path.splitext(image_path)[0] + aux_ext
    with open(aux_path, "w") as f:
        f.write(Q_begin_symbol + "\"" + question + "\"" + " " + A_begin_symbol + "\"" + answer.lower() + "\"\n")
    
    print(answer)
    return ({"Inference_time_sec": round((datetime.now()-t1).total_seconds(), time_rounding_decimals), "Directions": answer})

# For debugging.
if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=debug_port, ssl_keyfile=keyfile, ssl_certfile=certfile)
