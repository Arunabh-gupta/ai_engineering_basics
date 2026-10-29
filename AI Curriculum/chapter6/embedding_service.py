import numbers
from vector_store import all_records
def validate_embedding(vector: list[float]):

    if vector is None:
        raise ValueError("Input vector cannot be none")

    if isinstance(vector, list) == False:
        raise ValueError("Input vector should be a list")

    if all(isinstance(x, numbers.Number) and x is not None for x in vector) == False:
        raise ValueError("Input vector cannot contain non numeric values")

def validate_dimensions(vector: list[float]):
    if vector is None or len(vector) == 0:
        raise ValueError("vectors cannot be null or empty")
    dimension = len(vector)
    for v in all_records():
        if len(v.embedding) != dimension:
            print(f"Inside validate_dimensions, len(v): {len(v["embedding"])}, len(query_vector): {dimension}")
            raise ValueError("Dimensions of the vectors are not consistent")

def get_query_embedding(query: str, embedding_client) -> list[float]:
    if query is None: 
        raise ValueError("Input query cannot be none")

    query.strip()
    if query == "":
        raise ValueError("Input query cannot be empty or blank string")

    query_emeddings = None

    try:
        query_emeddings = embedding_client.get_embeddings(query)
    except:
        raise Exception(f"Something went wrong in fetching the embeddings of the query")

    validate_embedding(query_emeddings)
    validate_dimensions(query_emeddings)

    return query_emeddings
    
def build_embeddings(document_data, embedding_client):
    
    documents_with_embeddings = []
    
    for document in document_data:
        if document["text"] is not None and len(document["text"]) > 0:
            embeddings = None
            try:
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
  