# src/config.py
import toml

config = toml.load("config/settings.toml")

# Qdrant
COLLECTION = config["qdrant"]["collection"]
HOST = config["qdrant"]["host"]
PORT = config["qdrant"]["port"]

# Images
IMAGE_DIR = config["data"]["image_dir"]

# CLIP model
CLIP_MODEL = config["models"]["clip_model"]
CLIP_PRETRAINED = config["models"]["clip_pretrained"]