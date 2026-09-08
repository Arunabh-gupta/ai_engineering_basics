def attention_score(message: str, important_terms: list[str]) -> dict:
    words = message.lower().replace(".", "").replace(",", "").split()

    scores = {}
    for word in words:
        if word in important_terms:
            scores[word] = 1.0
        else:
            scores[word] = 0.1

    return scores

def support_reply(category: str) -> str:
    if category == "billing":
        return "There seems to be a billing issue and we have informed the team to resolve this asap"
    if category == "login":
        return "There seems to be a login issue and we have informed the team to resolve this asap"
    if category == "technical":
        return "There seems to be a technical issue and we have informed the team to resolve this asap"

    return "This is some general issue and team has been informed about this. They are working their best to resolve this issue"


def classify_with_attention_sim(message: str) -> dict:
    category_terms = {
        "billing": ["payment", "charged", "card", "bank", "money", "debited"],
        "login": ["login", "password", "otp", "account"],
        "technical": ["app", "website", "slow", "crash", "error"],
    }

    category_scores = {}

    for category, terms in category_terms.items():
        word_scores = attention_score(message, terms)
        category_scores[category] = sum(word_scores.values())

    best_category = max(category_scores, key=category_scores.get)
    confidence = category_scores[best_category]/sum(category_scores.values())
    return {
        "category": "Needs human review" if confidence < 0.5  else best_category,
        "confidence": confidence, 
        "scores": category_scores,
    }


examples = [
    "Money left my bank but the order was not confirmed",
    "The password reset link expired",
    "The website is very slow today",
]

for example in examples:
    print("Message:", example)
    print(classify_with_attention_sim(example))
    print()