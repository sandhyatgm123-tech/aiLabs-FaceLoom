from nicegui import ui
from src.qdrant_manager import get_client
from src.embeddings import model,compute_text_embedding
from src.search import search_image

def build_ui():
    """Builds the NiceGUI face search interface and runs the app."""
    print("[INFO] Starting Face Search App...")

    # 1️⃣ Initialize Qdrant client
    client = get_client()
    print("[INFO] Connected to Qdrant.")

    # 2️⃣ Build the UI
    ui.label("Face Search App").style("font-size: 24px; font-weight: bold; margin-bottom: 20px;")
    query_input = ui.input("Enter search query").style("width:400px")
    result_image = ui.image("").style("width:300px; margin-top:20px;")  # placeholder for results

    # 3️⃣ Search button callback
    def on_search():
        query = query_input.value.strip()
        if not query:
            ui.notify("Please enter a search query.")
            return

        print(f"[INFO] Searching for: '{query}'")
        query_vector = compute_text_embedding(query)
        result = search_image(client, query)
        if result:
            image_path = result
            result_image.set_source(image_path)
        else:
            result_image.set_source('./data/lfw_images/missing-person.webp')
            print("[INFO] No matches found.")

    ui.button("Search", on_click=on_search).style("margin-top:10px")

    print("[INFO] NiceGUI UI running...")
    ui.run(title="Face Search App", native=True)