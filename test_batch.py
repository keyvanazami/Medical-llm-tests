import requests
import base64
from PIL import Image
import io
import time

# Server URL
BASE_URL = "http://localhost:8000"

def test_batch_text():
    """Test batch text inference"""
    print("=" * 70)
    print("Testing Batch Text Inference")
    print("=" * 70)
    
    # Create multiple text requests
    requests_data = {
        "requests": [
            {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
                    {"role": "user", "content": [{"type": "text", "text": "What are the symptoms of pneumonia?"}]}
                ],
                "max_new_tokens": 100
            },
            {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
                    {"role": "user", "content": [{"type": "text", "text": "How is diabetes diagnosed?"}]}
                ],
                "max_new_tokens": 100
            },
            {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
                    {"role": "user", "content": [{"type": "text", "text": "What is hypertension?"}]}
                ],
                "max_new_tokens": 100
            }
        ]
    }
    
    start = time.time()
    response = requests.post(f"{BASE_URL}/inference/batch/text", json=requests_data)
    elapsed = time.time() - start
    
    result = response.json()
    print(f"\nProcessed {result['requests_processed']} requests")
    print(f"Total time: {result['total_inference_time']}")
    print(f"Average time per request: {result['avg_time_per_request']}")
    print(f"Wall clock time: {elapsed:.2f}s\n")
    
    for item in result['results']:
        print(f"Request {item['request_index']}:")
        print(f"  {item['response'][:200]}...\n")

def test_sequential_vs_batch():
    """Compare sequential vs batch processing"""
    print("=" * 70)
    print("Comparing Sequential vs Batch Processing")
    print("=" * 70)
    
    questions = [
        "What are common causes of chest pain?",
        "How do you treat a fever?",
        "What is the normal blood pressure range?"
    ]
    
    # Sequential processing
    print("\n1. Sequential Processing:")
    sequential_start = time.time()
    for i, question in enumerate(questions):
        req = {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
                {"role": "user", "content": [{"type": "text", "text": question}]}
            ],
            "max_new_tokens": 80
        }
        response = requests.post(f"{BASE_URL}/inference/text", json=req)
        result = response.json()
        print(f"  Request {i+1}: {result['inference_time']}")
    sequential_time = time.time() - sequential_start
    print(f"  Total sequential time: {sequential_time:.2f}s")
    
    # Batch processing
    print("\n2. Batch Processing:")
    batch_start = time.time()
    batch_req = {
        "requests": [
            {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
                    {"role": "user", "content": [{"type": "text", "text": q}]}
                ],
                "max_new_tokens": 80
            }
            for q in questions
        ]
    }
    response = requests.post(f"{BASE_URL}/inference/batch/text", json=batch_req)
    batch_time = time.time() - batch_start
    result = response.json()
    print(f"  Total batch time: {result['total_inference_time']}")
    print(f"  Wall clock time: {batch_time:.2f}s")
    
    print(f"\n{'='*70}")
    print(f"Speedup: {sequential_time/batch_time:.2f}x faster with batching")
    print(f"{'='*70}")

def test_batch_images():
    """Test batch image inference with different X-rays"""
    print("\n" + "=" * 70)
    print("Testing Batch Image Inference")
    print("=" * 70)
    
    # For demo, we'll use the same image multiple times with different questions
    image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
    img_response = requests.get(image_url, headers={"User-Agent": "example"})
    image = Image.open(io.BytesIO(img_response.content))
    
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    image_base64 = base64.b64encode(buffered.getvalue()).decode()
    
    questions = [
        "Describe this X-ray in one sentence.",
        "Are there any abnormalities visible?",
        "What anatomical structures can you identify?"
    ]
    
    batch_req = {
        "requests": [
            {
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "You are an expert radiologist."}]},
                    {"role": "user", "content": [
                        {"type": "text", "text": q},
                        {"type": "image"}
                    ]}
                ],
                "image_base64": image_base64,
                "max_new_tokens": 100
            }
            for q in questions
        ]
    }
    
    start = time.time()
    response = requests.post(f"{BASE_URL}/inference/batch/image", json=batch_req)
    elapsed = time.time() - start
    
    result = response.json()
    print(f"\nProcessed {result['requests_processed']} image requests")
    print(f"Total time: {result['total_inference_time']}")
    print(f"Average time per request: {result['avg_time_per_request']}\n")
    
    for i, item in enumerate(result['results']):
        print(f"Question {i+1}: {questions[i]}")
        print(f"Response: {item['response']}\n")

if __name__ == "__main__":
    # Check server health
    health = requests.get(f"{BASE_URL}/")
    print(f"Server status: {health.json()}\n")
    
    # Run tests
    test_batch_text()
    test_sequential_vs_batch()
    test_batch_images()
