from config_reader import get_config
from embedding_client import EmbeddingClient
from pathlib import Path
from dotenv import load_dotenv
import json
from embedding_service import build_embeddings
DOCUMENTS_PATH = Path(__file__).resolve().parent / "documents.json"
      
def main() -> None:
    load_dotenv()
    config = None
    try:
        config = get_config()
    except Exception as err:
        print(f"Something went wrong in loading configs. Error: {err}")
        return

    embedding_client = EmbeddingClient(config)
    document_data = None
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        document_data = json.load(file)

    documents_with_embeddings = []
    try:
        documents_with_embeddings = build_embeddings(document_data, embedding_client)
    except Exception as err:
        raise Exception(f"Something went wrong in building embeddings")
    
    

    for document in documents_with_embeddings:
        log = {
            "documentId": document["id"],
            "embeddingDimension": len(document["embedding"]),
            "few vectors": document["embedding"][:4]
        }

        # f.write(json.dumps(log)+'\n')
        print(log)
    
if __name__ == "__main__":
    main()
