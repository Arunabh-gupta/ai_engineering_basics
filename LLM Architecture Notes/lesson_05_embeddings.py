import math
from functools import cmp_to_key
from enum import Enum
class similarity_type(Enum):
    EUCLIDEAN_DISTANCE = "euclidean_distance",
    COSINE_SIMILARITY = "cosine_similarity"


EMBEDDINGS = {
    "python": [0.95, 0.15],
    "java": [0.90, 0.20],
    "golang": [0.92, 0.12],
    "fastapi": [0.91, 0.30],
    "spring": [0.88, 0.28],

    "cat": [0.12, 0.95],
    "dog": [0.18, 0.92],

    "pizza": [0.45, 0.10],
    "burger": [0.42, 0.12],
}
def euclidean_distance(
    vec1: list[float],
    vec2: list[float]
) -> float:
    res = math.sqrt((vec1[0]-vec2[0])**2 + (vec1[1]-vec2[1])**2)
    return res

def cosine_similarity(
    vec1: list[float],
    vec2: list[float]
) -> float:
    w1 = math.sqrt(vec1[0]**2 + vec1[1]**2)
    w2 = math.sqrt(vec2[0]**2 + vec2[1]**2)

    res = (vec1[0]*vec2[0] + vec1[1]*vec2[1])/(w1*w2)
    return res

def custom_compare(a:tuple[str, float], b:tuple[str, float]) -> int:
    if a[1] < b[1]:
        return -1
    if a[1] > b[1]:
        return 1
    return 0

def most_similar(
    word: str,
    top_k: int = 3, 
    type: similarity_type = similarity_type.EUCLIDEAN_DISTANCE
) -> list[tuple[str, float]]:

    distances : list[tuple[str, float]] = []
    if word not in EMBEDDINGS:
        return "Word does not exist in embeddings"

    distance_method = euclidean_distance if type == similarity_type.EUCLIDEAN_DISTANCE else cosine_similarity
    word_embedding = EMBEDDINGS[word]
    for token, embedding in EMBEDDINGS.items():
        distances.append(tuple((token,distance_method(embedding, word_embedding))))

    distances.sort(key=cmp_to_key(custom_compare))
    return distances[:top_k]

def semantic_search(
    word: list[float],
    top_k: int = 2,
    type: similarity_type = similarity_type.EUCLIDEAN_DISTANCE
) -> list[str]:
    distances : list[tuple[int, float]] = []

    distance_method = euclidean_distance if type == similarity_type.EUCLIDEAN_DISTANCE else cosine_similarity

    query_embedding = EMBEDDINGS[word]
    for token_id, embedding in DOCUMENT_EMBEDDINGS.items():
        distances.append(tuple((token_id, distance_method(embedding, query_embedding))))

    distances.sort(key=cmp_to_key(custom_compare))

    results = []
    for item in distances[:top_k]:
        results.append(DOCUMENTS[item[0]])
    return results

def another_custom_compare(a: tuple[str, str, float], b: tuple[str, str, float]):
    if a[2] > b[2]:
        return 1
    elif a[2] < b[2]: 
        return -1
    else:
        return 0
def find_closest_two_words() -> list[str]:
    distances : list[tuple[str, str, float]] = []
    embeddings_list = list(EMBEDDINGS.items())

    for i in range(len(embeddings_list)):
        for j in range(i+1, len(embeddings_list)):
            dis = euclidean_distance(embeddings_list[i][1], embeddings_list[j][1])
            distances.append(tuple((embeddings_list[i][0], embeddings_list[j][0], dis)))

    distances.sort(key=cmp_to_key(another_custom_compare))

    return list([distances[0][0], distances[0][1]])


DOCUMENTS = {
    1: "Python backend engineer with FastAPI",
    2: "Java Spring Boot microservices",
    3: "Dog training guide",
    4: "Italian pizza recipes"
}

DOCUMENT_EMBEDDINGS = {
    1: [0.93, 0.18],
    2: [0.89, 0.23],
    3: [0.15, 0.91],
    4: [0.44, 0.11],
}

query = [0.94, 0.16]


print("========================================")
print("Most similar words")
print("========================================")

print("Using euclidian distance comparison")
most_similar_words = most_similar("python", 3)
for item in most_similar_words:
    print(item[0])
print("========================================")
print("Using cosine similarity comparison")
most_similar_words = most_similar("python", 3, similarity_type.COSINE_SIMILARITY)
for item in most_similar_words:
    print(item[0])
print("========================================")
print("Semantic search")

print(query)

print("Results")
results = semantic_search("python", 2)
for res in results:
    print(res)

print("========================================")
print("Closest words in the embeddings")

result = find_closest_two_words()
for res in result:
    print(res)

print("========================================")


