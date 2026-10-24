from config_reader import get_config
from embedding_client import EmbeddingClient
from pathlib import Path
from dotenv import load_dotenv
import json

DOCUMENTS_PATH = Path(__file__).resolve().parent / "documents.json"
def build_embeddings(document_data, embedding_client):
    
    documents_with_embeddings = []
    
    for document in document_data:
        if document["text"] is not None and len(document["text"]) > 0:
            embeddings = None
            try:
                print("inside buildEmbeddings, input_text:",[document["text"]])
                embeddings = embedding_client.get_embeddings([document["text"]])
            except Exception as err:
                print(f"Something went wrong in fetching embdeddings of document: {document["id"]}. Error: {err}")
                raise Exception(f"Something went wrong in fetching the embedding for document: {document["id"]}. Error: {err}")
            if embeddings is not None and isinstance(embeddings, list) and all(isinstance(x, float) for x in embeddings) and len(embeddings) > 0:
                documents_with_embeddings.append({
                    "id": document["id"],
                    "title": document["title"],
                    "text": document["text"],
                    "category": document["category"],
                    "embedding": embeddings,
                })
            else:
                print(f"embeddings for this document's text field came out empty or null")
        else :
            print(f"text field for document id: {document["id"]} is either empty or null")

    return documents_with_embeddings
        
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
