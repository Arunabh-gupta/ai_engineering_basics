tokens = [
    "the",
    "bank",
    "approved",
    "my",
    "loan"
]

ATTENTION = {

    "the": {
        "the": 0.70,
        "bank": 0.10,
        "approved": 0.08,
        "my": 0.07,
        "loan": 0.05,
    },

    "bank": {
        "the": 0.02,
        "bank": 0.40,
        "approved": 0.18,
        "my": 0.05,
        "loan": 0.35,
    },

    "approved": {
        "the": 0.03,
        "bank": 0.32,
        "approved": 0.20,
        "my": 0.05,
        "loan": 0.40,
    },

    "my": {
        "the": 0.03,
        "bank": 0.10,
        "approved": 0.07,
        "my": 0.75,
        "loan": 0.08,
    },

    "loan": {
        "the": 0.05,
        "bank": 0.25,
        "approved": 0.30,
        "my": 0.05,
        "loan": 0.35,
    }
}

def get_attention(
    token: str
):
    return ATTENTION[token]

def most_attended_word(token):
    attention_map = get_attention(token)

    most_attended_word = ""
    max_attention = 0
    for word, attention in attention_map.items():
        if attention > max_attention:
            most_attended_word = word
            max_attention = attention

    return most_attended_word


print(most_attended_word("approved"))
