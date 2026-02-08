# MedGemma Inference Server

A FastAPI-based inference server for Google's MedGemma-27b medical AI model with support for text and image inputs.

## Features

- 🚀 **Fast inference server** - Load model once, handle multiple requests
- 🖼️ **Multi-modal support** - Text-only and image+text queries
- 📦 **Batch processing** - Process multiple requests in parallel
- ⚡ **KV caching** - Optimized token generation
- 🔥 **CUDA support** - GPU-accelerated inference

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA support
- Hugging Face account and token

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/medgemma-server.git
cd medgemma-server
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121
pip install transformers pillow requests fastapi uvicorn[standard] huggingface_hub python-dotenv
```

4. Create a .env file and set your Hugging Face token:
```bash
HF_TOKEN=your_huggingface_token
```

## Usage

### Start the server:
```bash
python medgemma_server.py
```

Server will be available at `http://localhost:8000`

### API Endpoints

- `GET /` - Health check
- `POST /inference/text` - Single text query
- `POST /inference/image` - Single image+text query
- `POST /inference/batch/text` - Batch text queries
- `POST /inference/batch/image` - Batch image queries

### Example: Single text query
```python
import requests

response = requests.post("http://localhost:8000/inference/text", json={
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful medical assistant."}]},
        {"role": "user", "content": [{"type": "text", "text": "What are symptoms of pneumonia?"}]}
    ],
    "max_new_tokens": 200
})

print(response.json())
```

### Example: Image analysis
```python
import requests
import base64
from PIL import Image
import io

# Load and encode image
image = Image.open("xray.jpg")
buffered = io.BytesIO()
image.save(buffered, format="PNG")
image_base64 = base64.b64encode(buffered.getvalue()).decode()

response = requests.post("http://localhost:8000/inference/image", json={
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "You are an expert radiologist."}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this X-ray"},
            {"type": "image"}
        ]}
    ],
    "image_base64": image_base64,
    "max_new_tokens": 200
})

print(response.json())
```

## Test Scripts

- `test_client.py` - Basic functionality tests
- `test_batch.py` - Batch processing and performance comparison
- `test_cache.py` - Caching functionality (deprecated)
- `medgemma.py` - Standalone script example

## Performance

- Model loading: ~30-60 seconds (one-time)
- Text inference: ~2-5 seconds per request
- Image inference: ~3-7 seconds per request
- Batch processing: 1.5-2x speedup for parallel requests

## License

MIT

## Acknowledgments

- Model: [google/medgemma-27b-it](https://huggingface.co/google/medgemma-27b-it)
