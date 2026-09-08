class Token:
    def __init__(
        self,
        word,
        heads
    ):
        self.word = word
        self.heads = heads

query_constant_vector = [-0.25, 0.25]
key_constant_vector = [-0.6, 0.5]
value_constant_vector = [0.75, -0.47]
embedding_constant_vector = [0.23, -0.23]

def generate_embedding(word: str) -> list[float]:
    embedding = []
    for val in embedding_constant_vector:
        embedding.append(val*len(word))

    return embedding

def generate_query(embedding: list[float], query_constant_vector: list[float]) -> list[float]:
    query = list((embedding[0]*query_constant_vector[0], embedding[1]*query_constant_vector[1]))
    return query

def generate_key(embedding: list[float], key_constant_vector: list[float]) -> list[float]:
    key = list((embedding[0]*key_constant_vector[0], embedding[1]*key_constant_vector[1]))
    return key

def generate_value(embedding: list[float], value_constant_vector: list[float]) -> list[float]:
    value = list((embedding[0]*value_constant_vector[0], embedding[1]*value_constant_vector[1]))
    return value

def generate_query_head1(embedding: list[float])->dict[str, list[float]]:
    query_constant_vector = [-0.25, 0.25]
    key_constant_vector = [-0.6, 0.5]
    value_constant_vector = [0.75, -0.47]

    query = generate_query(embedding, query_constant_vector)
    key = generate_query(embedding, key_constant_vector)
    value = generate_query(embedding, value_constant_vector)
    return {
        "query": query,
        "key": key,
        "value": value
    }

def generate_query_head2(embedding: list[float])->dict[str, list[float]]:
    query_constant_vector = [-0.35, 0.15]
    key_constant_vector = [-0.76, 0.21]
    value_constant_vector = [0.39, -0.56]

    query = generate_query(embedding, query_constant_vector)
    key = generate_key(embedding, key_constant_vector)
    value = generate_value(embedding, value_constant_vector)
    return {
        "query": query,
        "key": key,
        "value": value
    }

def similarity(query: list[float], key: list[float]):
    return query[0]*key[0] + query[1]*key[1]

def attention_scores(input_token: Token, tokens: list[Token], query_head_ind: int) -> dict[str, float]:
    attention_scores = {}
    input_token_query_head = input_token.heads[query_head_ind]
    for token in tokens:
            score = similarity(input_token_query_head["query"], token.heads[query_head_ind]["key"])
            attention_scores[token.word] = score

    return attention_scores

def get_new_embedding(attentions: dict[str, float], tokens: list[Token], query_head_ind: int) -> list[float]:
    updated_embedding = list((0,0))
    for token in tokens:
        value = token.heads[query_head_ind]["value"]
        updated_embedding[0] += attentions[token.word] * value[0]
        updated_embedding[1] += attentions[token.word] * value[1]

    return updated_embedding

words = ["The", "Bank", "Approved", "My", "Loan"]
sentence = "The Bank Approved My Loan"
tokens = {}
for word in words:
    embedding = generate_embedding(word)
    head1 = generate_query_head1(generate_embedding(word))
    head2 = generate_query_head2(generate_embedding(word))
    token = Token(word, list((head1, head2)))
    tokens[word] = token

# token
scores_1 = attention_scores(tokens["Bank"], list(tokens.values()), 0)
scores_2 = attention_scores(tokens["Bank"], list(tokens.values()), 1)
print(scores_1)
print(scores_2)

new_embedding_1 = get_new_embedding(scores_1, list(tokens.values()), 0)
new_embedding_2 = get_new_embedding(scores_1, list(tokens.values()), 1)

print(new_embedding_1)
print(new_embedding_2)

final_embedding = new_embedding_1 + new_embedding_2
print(final_embedding)