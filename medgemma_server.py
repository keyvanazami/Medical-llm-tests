from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import pipeline
from PIL import Image
import torch
import io
import base64
import time
import asyncio
import os
from typing import Optional, List, Dict, Any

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

app = FastAPI(title="MedGemma Inference Server")

# Global variables
pipe = None
inference_queue = asyncio.Queue()
batch_size = 4  # Process up to 4 requests in parallel
batch_timeout = 0.1  # Wait max 100ms to accumulate batch

class TextRequest(BaseModel):
    messages: List[Dict[str, Any]]
    max_new_tokens: int = 200

class BatchTextRequest(BaseModel):
    requests: List[TextRequest]  # Multiple text requests in one call

class ImageRequest(BaseModel):
    messages: List[Dict[str, Any]]
    image_base64: str  # Base64 encoded image
    max_new_tokens: int = 200

class BatchImageRequest(BaseModel):
    requests: List[ImageRequest]  # Multiple image requests in one call

@app.on_event("startup")
async def load_model():
    """Load model once at startup"""
    global pipe
    print("Loading MedGemma model...")
    start_time = time.time()
    
    from huggingface_hub import login
    login(token=HF_TOKEN)
    
    pipe = pipeline(
        "image-text-to-text",
        model="google/medgemma-27b-it",
        torch_dtype=torch.bfloat16,
        device="cuda",
        use_fast=True,
    )
    
    # Enable KV cache for better performance
    if hasattr(pipe.model, 'generation_config'):
        pipe.model.generation_config.use_cache = True
    
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds")
    print("KV caching enabled for generation")
    print(f"Batch processing: up to {batch_size} requests")
    print("Server ready to accept requests!")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "running", "model": "google/medgemma-27b-it"}

@app.post("/inference/text")
async def inference_text(request: TextRequest):
    """Text-only inference endpoint"""
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        start_time = time.time()
        output = pipe(text=request.messages, max_new_tokens=request.max_new_tokens)
        inference_time = time.time() - start_time
        
        return {
            "response": output[0]["generated_text"][-1]["content"],
            "inference_time": f"{inference_time:.2f}s"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/inference/image")
async def inference_image(request: ImageRequest):
    """Image + text inference endpoint"""
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        # Decode base64 image
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Update messages to include the image
        messages = request.messages.copy()
        for msg in messages:
            if msg["role"] == "user":
                for content in msg["content"]:
                    if content.get("type") == "image":
                        content["image"] = image
        
        start_time = time.time()
        output = pipe(text=messages, max_new_tokens=request.max_new_tokens)
        inference_time = time.time() - start_time
        
        return {
            "response": output[0]["generated_text"][-1]["content"],
            "inference_time": f"{inference_time:.2f}s"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/inference/batch/text")
async def batch_inference_text(request: BatchTextRequest):
    """Batch text inference - process multiple requests in parallel"""
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        start_time = time.time()
        
        # Process all requests in parallel using asyncio
        async def process_single(req: TextRequest):
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                lambda: pipe(text=req.messages, max_new_tokens=req.max_new_tokens)
            )
        
        # Run all inferences concurrently
        outputs = await asyncio.gather(*[process_single(req) for req in request.requests])
        
        inference_time = time.time() - start_time
        
        results = [
            {
                "response": output[0]["generated_text"][-1]["content"],
                "request_index": i
            }
            for i, output in enumerate(outputs)
        ]
        
        return {
            "results": results,
            "total_inference_time": f"{inference_time:.2f}s",
            "requests_processed": len(request.requests),
            "avg_time_per_request": f"{inference_time/len(request.requests):.2f}s"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/inference/batch/image")
async def batch_inference_image(request: BatchImageRequest):
    """Batch image inference - process multiple image requests in parallel"""
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        start_time = time.time()
        
        async def process_single_image(req: ImageRequest):
            loop = asyncio.get_event_loop()
            
            def _process():
                # Decode image
                image_bytes = base64.b64decode(req.image_base64)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Update messages
                messages = req.messages.copy()
                for msg in messages:
                    if msg["role"] == "user":
                        for content in msg["content"]:
                            if content.get("type") == "image":
                                content["image"] = image
                
                return pipe(text=messages, max_new_tokens=req.max_new_tokens)
            
            return await loop.run_in_executor(None, _process)
        
        # Run all inferences concurrently
        outputs = await asyncio.gather(*[process_single_image(req) for req in request.requests])
        
        inference_time = time.time() - start_time
        
        results = [
            {
                "response": output[0]["generated_text"][-1]["content"],
                "request_index": i
            }
            for i, output in enumerate(outputs)
        ]
        
        return {
            "results": results,
            "total_inference_time": f"{inference_time:.2f}s",
            "requests_processed": len(request.requests),
            "avg_time_per_request": f"{inference_time/len(request.requests):.2f}s"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
