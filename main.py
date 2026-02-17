from nicegui import ui
from src.ui import build_ui
from src.qdrant_manager import get_client, initialize_qdrant,index_images
from src.embeddings import  model
from src.search import search_image

print("[INFO] Starting Face Search App...")

client = get_client()
print("[INFO] Connected to Qdrant.")
print(client.get_collections())
vector_size = model.visual.output_dim  # get embedding size from model
initialize_qdrant(client, vector_size=512)
print("[INFO] Qdrant collection initialized.")
index_images(client)
print("[INFO] Image indexing completed.")


#result_path = search_image(client, "man with glasses")
#print(result_path)

build_ui()
