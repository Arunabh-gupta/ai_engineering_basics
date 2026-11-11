import numbers
from redis_store.redis_service import get_all
from models.Record import Record
from models.Chunk import Chunk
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
    for v in get_all():
        if len(v.embedding) != dimension:
            raise ValueError("Dimensions of the vectors are not consistent")

def get_query_embedding(query: str, embedding_client) -> list[float]:
    if query is None: 
        raise ValueError("Input query cannot be none")

    query = query.strip()
    if query == "":
        raise ValueError("Input query cannot be empty or blank string")

    query_emeddings = None

    try:
        query_emeddings = embedding_client.get_embeddings([query])
    except Exception as error:
        raise RuntimeError("Something went wrong fetching the query embedding") from error

    validate_embedding(query_emeddings)
    validate_dimensions(query_emeddings)

    return query_emeddings
    
def build_embeddings(document_chunks: list[Chunk], embedding_client):
    
    records = []
    
    for chunk, ind in document_chunks:
        if chunk.chunk_text and chunk.chunk_text.strip():
            embeddings = None
            try:
                embeddings = embedding_client.get_embeddings([chunk.chunk_text])
            except Exception as err:
                raise RuntimeError(
                    f"Something went wrong fetching the embedding for chunk: {chunk.chunk_id}"
                ) from err
            if embeddings is not None and isinstance(embeddings, list) and all(isinstance(x, float) for x in embeddings) and len(embeddings) > 0:
                new_record = Record(document_id=chunk.document_id,
                                    chunk_id=chunk.chunk_id,
                                    text=chunk.chunk_text,
                                    metadata={
                                        "text_length":len(chunk.chunk_text),
                                        "embedding_length":len(embeddings),
                                    },
                                    embedding=embeddings
                                    )
                records.append(new_record)
            else:
                print(f"embeddings for this chunk came out empty or null")
        else:
            print(f"text field for chunk: {chunk.chunk_id} is either empty or null")

    return records
  
