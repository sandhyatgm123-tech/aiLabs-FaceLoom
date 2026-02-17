from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client.http.models import PointStruct
import os
from uuid import uuid4
from src.config import COLLECTION, IMAGE_DIR,HOST, PORT
from src.embeddings import compute_embedding,get_all_image_paths 
from tqdm import tqdm
from pathlib import Path


def get_client():
    return QdrantClient(host=HOST, port=PORT)

def initialize_qdrant(client, vector_size: int):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )

def index_images(client, collection_name=COLLECTION, image_dir=IMAGE_DIR, batch_size=200):
    """
    Index all images into Qdrant with:
      - Live terminal progress bar
      - Batch upsert (avoids 32 MB payload limit)
      - Skip indexing if already done
    """
    # Flag file to indicate indexing is complete
    state_dir = Path("state")
    state_dir.mkdir(exist_ok=True)
    flag_file = state_dir / "index_built.flag"

    if flag_file.exists():
        print("[INFO] Indexing already done. Skipping this step.")
        return

    # 1️⃣ Collect images
    print(f"[INFO] Collecting images from {image_dir}...")
    image_paths = get_all_image_paths(image_dir)
    print(f"[INFO] Found {len(image_paths)} images to index.")

    if not image_paths:
        print("[WARN] No images found to index.")
        return

    def next_id():
        return str(uuid4())

    # 2️⃣ Compute embeddings and batch upsert
    print("[INFO] Computing embeddings and upserting in batches...")
    batch_points = []
    for img_path in tqdm(image_paths, desc="Indexing images", unit="img"):
        try:
            vector = compute_embedding(img_path)
        except Exception as e:
            print(f"[WARN] Failed to embed {img_path}: {e}")
            continue
        batch_points.append({
            "id": next_id(),
            "vector": vector.tolist() if hasattr(vector, "tolist") else vector,
            "payload": {"path": img_path}
        })

        # Upsert when batch is full
        if len(batch_points) >= batch_size:
            client.upsert(collection_name=collection_name, points=batch_points)
            batch_points = []

    # Upsert any remaining points
    if batch_points:
        client.upsert(collection_name=collection_name, points=batch_points)

    # 3️⃣ Write flag file to skip next time
    flag_file.write_text("built")
    print(f"[SUCCESS] Indexed {len(image_paths)} images into '{collection_name}'.")

    