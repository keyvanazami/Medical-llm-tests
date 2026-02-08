import requests
import base64
from PIL import Image
import io

# Server URL
BASE_URL = "http://localhost:8000"

def encode_image(image_url):
    """Download and encode image to base64"""
    img_response = requests.get(image_url, headers={"User-Agent": "example"})
    image = Image.open(io.BytesIO(img_response.content))
    
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def test_image_with_caching():
    """Test image inference with caching enabled"""
    print("=" * 70)
    print("Test 1: First request (should process image)")
    print("=" * 70)
    
    image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
    image_base64 = encode_image(image_url)
    
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are an expert radiologist."}]
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this X-ray"},
                {"type": "image"}
            ]
        }
    ]
    
    response = requests.post(
        f"{BASE_URL}/inference/image",
        json={
            "messages": messages,
            "image_base64": image_base64,
            "max_new_tokens": 200,
            "use_cache": True
        }
    )
    
    result = response.json()
    print(f"Response: {result['response']}")
    print(f"Inference time: {result['inference_time']}")
    print(f"Image ID: {result['image_id']}")
    print(f"Cache hit: {result['cache_hit']}")
    
    image_id = result['image_id']
    
    print("\n" + "=" * 70)
    print("Test 2: Same image, different question (using session API)")
    print("=" * 70)
    
    # Ask multiple questions about the same cached image
    questions = [
        "Are there any abnormalities visible?",
        "What is the quality of this X-ray?",
        "Can you identify the anatomical structures?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\nQuestion {i}: {question}")
        response = requests.post(
            f"{BASE_URL}/inference/image_session",
            json={
                "image_id": image_id,
                "query": question,
                "max_new_tokens": 150
            }
        )
        
        result = response.json()
        print(f"Response: {result['response']}")
        print(f"Inference time: {result['inference_time']}")
    
    print("\n" + "=" * 70)
    print("Test 3: Same image via regular endpoint (should hit cache)")
    print("=" * 70)
    
    response = requests.post(
        f"{BASE_URL}/inference/image",
        json={
            "messages": messages,
            "image_base64": image_base64,
            "max_new_tokens": 200,
            "use_cache": True
        }
    )
    
    result = response.json()
    print(f"Cache hit: {result['cache_hit']} (should be True)")
    print(f"Inference time: {result['inference_time']}")

def check_cache_status():
    """Check cache status"""
    response = requests.get(f"{BASE_URL}/cache/status")
    result = response.json()
    print("\nCache Status:")
    print(f"  Cached images: {result['cached_images']}")
    print(f"  Image IDs: {result['image_ids']}")

if __name__ == "__main__":
    # Check server health
    health = requests.get(f"{BASE_URL}/")
    print(f"Server status: {health.json()}\n")
    
    # Run caching test
    test_image_with_caching()
    
    # Check cache
    check_cache_status()
