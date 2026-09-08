import math

def softmax(scores: list[float]) -> list[float]:
    updated_scores = []
    exp_scores = []
    max_score = max(scores)
    for score in scores:
        exp_scores.append(math.exp(score - max_score))
    total_sum = sum(exp_scores)
    for value in exp_scores:
        updated_score = value/total_sum
        updated_scores.append(updated_score/total_sum)

    return updated_scores

query_constant_vector = [-0.25, 0.25]
key_constant_vector = [-0.6, 0.5]
value_constant_vector = [0.75, -0.47]
embedding_constant_vector = [0.23, -0.23]

def generate_embedding(word: str) -> list[float]:
    embedding = []
    for val in embedding_constant_vector:
        embedding.append(val*len(word))

    return embedding

def generate_query(embedding: list[float]) -> list[float]:
    query = list((embedding[0]*query_constant_vector[0], embedding[1]*query_constant_vector[1]))
    return query
def generate_key(embedding: list[float]) -> list[float]:
    key = list((embedding[0]*key_constant_vector[0], embedding[1]*key_constant_vector[1]))
    return key
def generate_value(embedding: list[float]) -> list[float]:
    value = list((embedding[0]*value_constant_vector[0], embedding[1]*value_constant_vector[1]))
    return value

class Token:
    def __init__(
        self,
        word,
        query,
        key,
        value
    ):
        self.word = word
        self.query = query
        self.key = key
        self.value = value

def similarity(query: list[float], key: list[float]):
    return query[0]*key[0] + query[1]*key[1]

def attention_scores(token: Token, sentence:str) -> dict[str, float]:
    words = sentence.split()
    attention_scores = {}
    for word in words:
        if token.word != word:
            score = similarity(token.query, generate_key(generate_embedding(word)))
            attention_scores[word] = score

    return attention_scores

def get_new_embedding(token: Token, attentions: dict[str, float], sentence:str) -> list[float]:
    updated_embedding = list((0,0))
    words = sentence.split()
    for word in words:
        value = generate_value(generate_embedding(word))
        updated_embedding[0] += attentions[word] * value[0]
        updated_embedding[1] += attentions[word] * value[1]

    return updated_embedding

words = ["The", "Bank", "Approved", "My", "Loan"]
sentence = "The Bank Approved My Loan"
tokens = {}
for word in words:
    embedding = generate_embedding(word)
    token = Token(word, generate_query(embedding), generate_key(embedding), generate_value(embedding))
    tokens[word] = token
    # print(token.__dict__)




scores = attention_scores(tokens["Bank"], sentence)
words = list(scores.keys())
values = list(scores.values())

probabilities = softmax(values)

for word, probability in zip(words, probabilities):
    print(word, probability)

