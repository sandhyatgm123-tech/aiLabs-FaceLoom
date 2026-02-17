import open_clip
import torch
import toml
from src.qdrant_manager import COLLECTION
from qdrant_client.http.models import SearchRequest
from qdrant_client.models import Filter, SearchParams

config = toml.load("config/settings.toml")

model, _, _ = open_clip.create_model_and_transforms(
    config["models"]["clip_model"],
    pretrained=config["models"]["clip_pretrained"]
)
model.eval()

def search_image(client, query: str, top: int = 1):
    """
    Search Qdrant collection for closest matches to a text query.
    Returns top result payload (e.g., image path)
    """
    
    tokens = open_clip.tokenize([query])
    with torch.no_grad():
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        vector = text_emb.squeeze().cpu().numpy().tolist()  # list of floats

    request = SearchRequest(
        vector=vector,
        limit=top,
        with_payload=True
    )
    print("-------------------------------------------")
    print(COLLECTION)
    collections = client.http.collections_api.get_collections()
    print(collections)
    print("Collections on server:")
    for col in collections.result:  # each col might be a tuple or dict
        # if it's a tuple, the first element is the name
        if isinstance(col, tuple):
            print("-", col[0])
        # if it's a dict
        elif isinstance(col, dict):
            print("-", col.get("name"))
    print("-------------------------------------------")
    result = client.http.points_api.search_points(collection_name=COLLECTION, search_request=request)

    # result is an InlineResponse20015 object
    # hits are in result.result
    #hits = getattr(result, "result", [])
    hits = result.result
    print(f"Number of hits: {len(hits)}")
    if not hits:
        raise ValueError("No hits found in Qdrant")
    
    first_hit = hits[0]
    # Try both object and dict access
    payload = {}
    if hasattr(first_hit, "payload"):
        payload = getattr(first_hit, "payload", {})
    elif isinstance(first_hit, dict) and "payload" in first_hit:
        payload = first_hit["payload"]

    # Make sure 'path' exists
    image_path = payload.get("path")
    if not image_path:
        raise ValueError("No 'path' field found in payload")

    return image_path   