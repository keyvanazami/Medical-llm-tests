from PIL import Image
import requests
import io
import os

def load_image(path_or_url):
    """Load image from local path or URL"""
    if path_or_url.startswith(('http://', 'https://')):
        # It's a URL, download it
        response = requests.get(path_or_url, headers={"User-Agent": "example"}, stream=True)
        return Image.open(io.BytesIO(response.content))
    else:
        # It's a local file
        # Remove file:// prefix if present
        if path_or_url.startswith('file://'):
            path_or_url = path_or_url.replace('file:///', '').replace('file://', '')
        
        # Handle both forward and backward slashes
        if not os.path.exists(path_or_url):
            raise FileNotFoundError(f"Image file not found: {path_or_url}")
        
        return Image.open(path_or_url)

# Example usage:
# Local file
image = load_image("KeyvanXray.JPEG")
# or
image = load_image(r"C:\Users\o\Documents\Dev\KeyvanXray.JPEG")

# URL
image = load_image("https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png")
