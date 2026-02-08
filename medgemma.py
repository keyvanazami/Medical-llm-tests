from transformers import pipeline
from PIL import Image
import requests
import torch
import os
import time

try:
    from dotenv import load_dotenv
except ImportError:  # Fallback if python-dotenv isn't installed
    load_dotenv = None

if load_dotenv:
    load_dotenv()

# Read Hugging Face token from environment
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN is not set. Add it to .env or your environment variables.")

# Login to Hugging Face
from huggingface_hub import login
login(token=HF_TOKEN)

print("Loading model...")
start_time = time.time()
pipe = pipeline(
    "image-text-to-text",
    model="google/medgemma-4b-it",
    torch_dtype=torch.bfloat16,
    device="cuda",
    use_fast=True,
)
load_time = time.time() - start_time
print(f"Model loaded in {load_time:.2f} seconds\n")

messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "You are a helpful medical assistant."}]
    },
    {
        "role": "user",
        "content": [{"type": "text", "text": "How do you differentiate bacterial from viral pneumonia?"}]
    }
]

#output = pipe(text=messages, max_new_tokens=200)
#print(output[0]["generated_text"][-1]["content"])

print("Now processing an image input...")

# Image attribution: Stillwaterising, CC0, via Wikimedia Commons
#image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
image_url = 'KeyvanXray.JPEG'
print(f"Downloading image {image_url}...")
download_start = time.time()
#image = Image.open(requests.get(image_url, headers={"User-Agent": "example"}, stream=True).raw)
image = Image.open("KeyvanXray.JPEG")  # or full path
download_time = time.time() - download_start
print(f"Image downloaded in {download_time:.2f} seconds\n")

messages = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "You are an expert radiologist."}]
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this X-ray"},
            {"type": "image", "image": image}
        ]
    }
]

print("Running inference...")
inference_start = time.time()
output = pipe(text=messages, max_new_tokens=500)
inference_time = time.time() - inference_start
print(f"Inference completed in {inference_time:.2f} seconds\n")
print("Result:")
print(output[0]["generated_text"][-1]["content"])
print(f"\n--- Total time: {load_time + download_time + inference_time:.2f} seconds ---")
