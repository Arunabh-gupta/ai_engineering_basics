def tokenize(text: str) -> list[str]:
    text = text.lower()
    punctuations = ['.', ',', '!', '?', ':', ';', '(', ')', '[', ']', '{' ,'}','=']
    tokens = []
    currentWord = []
    for char in text:
        if char.isalnum():
            currentWord.append(char)
        else:
            if char not in punctuations:
                currentWord.append(char)
            else:
                if currentWord:
                    tokens.append("".join(currentWord))
                    currentWord.clear()
                if char in punctuations:
                    tokens.append(char)

    if currentWord:
        tokens.append("".join(currentWord))

    return tokens
    
def build_vocabulary(tokens: list[str]) -> dict[str, int]:
    vocab : dict[str, int] = {}
    id = 0
    for token in tokens:
        if token not in vocab:
            vocab[token] = id
            id += 1

    return vocab

def encode(
    tokens: list[str],
    vocabulary: dict[str, int]
) -> list[int]:
    token_ids : list[int] = []
    for token in tokens:
        token_ids.append(vocabulary[token])

    return token_ids

def decode(
    token_ids: list[int],
    vocabulary: dict[str, int]
) -> list[str]:
    tokens : list[str] = []
    for id in token_ids:
        for key, value in vocabulary.items():
            if value == id:
                tokens.append(key)

    return tokens


message = "user = db.get_user(id=123)"
tokens = tokenize(message)
vocabulary = build_vocabulary(tokens)
token_ids = encode(tokens, vocabulary)
decodings = decode(token_ids, vocabulary)
print(tokens)
print(vocabulary)
print(token_ids)
print(decodings)