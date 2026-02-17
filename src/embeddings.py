import os
from pathlib import Path
from PIL import Image
import torch
import open_clip
import toml
from src.config import IMAGE_DIR, CLIP_MODEL, CLIP_PRETRAINED,COLLECTION

# Load settings
config = toml.load("config/settings.toml")
IMAGE_DIR = config["data"]["image_dir"]

# Load model
model, _, preprocess = open_clip.create_model_and_transforms(
    config["models"]["clip_model"],
    pretrained=config["models"]["clip_pretrained"]
)
model.eval()

def compute_embedding(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_image(image)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze().cpu().numpy()  # returns numpy array

def compute_text_embedding(text):
    with torch.no_grad():
        tokens = open_clip.tokenize([text])
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze().cpu().numpy()
    
def get_all_image_paths(image_dir):
    """Recursively fetch all images from subfolders"""
    image_paths = []
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                image_paths.append(os.path.join(root, file))
    return image_paths

