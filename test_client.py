import requests
import base64
from PIL import Image
import io

# Server URL
BASE_URL = "http://localhost:8000"

def test_text_inference():
    """Test text-only inference"""
    print("Testing text inference...")
    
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
    
    response = requests.post(
        f"{BASE_URL}/inference/text",
        json={"messages": messages, "max_new_tokens": 200}
    )
    
    result = response.json()
    print(f"Response: {result['response']}")
    print(f"Inference time: {result['inference_time']}\n")

def test_image_inference():
    """Test image inference"""
    print("Testing image inference...")
    
    # Download and encode image
    image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
    img_response = requests.get(image_url, headers={"User-Agent": "example"})
    image = Image.open(io.BytesIO(img_response.content))
    
    # Convert to base64
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    image_base64 = base64.b64encode(buffered.getvalue()).decode()
    
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are an expert radiologist."}]
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this X-ray"},
                {"type": "image"}  # Image will be added by server
            ]
        }
    ]
    
    response = requests.post(
        f"{BASE_URL}/inference/image",
        json={
            "messages": messages,
            "image_base64": image_base64,
            "max_new_tokens": 200
        }
    )
    
    result = response.json()
    print(f"Response: {result['response']}")
    print(f"Inference time: {result['inference_time']}\n")

if __name__ == "__main__":
    # Check server health
    health = requests.get(f"{BASE_URL}/")
    print(f"Server status: {health.json()}\n")
    
    # Run tests
    # test_text_inference()
    test_image_inference()
