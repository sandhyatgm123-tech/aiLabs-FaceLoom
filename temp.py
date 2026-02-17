import os
from PIL import Image
import torch
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
import open_clip

# ---------- CONFIG ----------
COLLECTION = "lfw_faces"
IMAGE_DIR = "data/lfw_images"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

VECTOR_SIZE = 512
BATCH_SIZE = 100

# ---------- INIT QDRANT ----------
client = QdrantClient(host="localhost", port=6333)

# ---------- LOAD CLIP MODEL ----------
model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, CLIP_PRETRAINED)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

# ---------- WALK THROUGH ALL IMAGES ----------
points = []
idx = 0
for root, dirs, files in os.walk(IMAGE_DIR):
    for file in files:
        img_path = os.path.join(root, file)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Skipping {file}: {e}")
            continue

        # Encode image
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            img_emb = model.encode_image(image_tensor)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            vector = img_emb.squeeze().cpu().numpy().tolist()

        # Create point
        point = PointStruct(id=idx, vector=vector, payload={"path": img_path})
        points.append(point)
        idx += 1

        # Upsert in batches
        if len(points) >= BATCH_SIZE:
            client.upsert(collection_name=COLLECTION, points=points)
            points = []

# Upsert remaining points
if points:
    client.upsert(collection_name=COLLECTION, points=points)

print(f"All images from {IMAGE_DIR} have been indexed into '{COLLECTION}'!")