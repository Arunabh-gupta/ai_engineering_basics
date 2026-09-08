def classify_ticket(message: str) -> dict:
    text = message.lower()

    billing_keywords = ["payment", "charged", "refund", "invoice", "deducted", "card"]
    login_keywords = ["login", "password", "otp", "account", "signin"]
    delivery_keywords = ["delivery", "shipment", "package", "tracking", "courier"]
    technical_issue = ["crash", "forever", "slow", "error"]
    # if any(word in text for word in billing_keywords):
    #     return "billing_issue"

    # if any(word in text for word in login_keywords):
    #     return "login_issue"

    # if any(word in text for word in delivery_keywords):
    #     return "delivery_issue"
    
    # if any(word in text for word in technical_issue):
    #     return "technical_issue"
    # return "general_support"

    matchCount = 0
    for word in billing_keywords:
        if word in text:
            matchCount+=1
    if matchCount > 0 :
        return {
            "confidence": matchCount/len(billing_keywords),
            "category": "billing"
        }
    for word in login_keywords:
        if word in text:
            matchCount+=1
    if matchCount > 0 :
        return {
            "confidence": matchCount/len(login_keywords),
            "category": "login"
        }
    for word in delivery_keywords:
        if word in text:
            matchCount+=1
    if matchCount > 0 :
        return {
            "confidence": matchCount/len(delivery_keywords),
            "category": "delivery"
        }
    for word in technical_issue:
        if word in text:
            matchCount+=1
    if matchCount > 0 :
        return {
            "confidence": matchCount/len(technical_issue),
            "category": "technical_issue"
        }

    return {
        "confidence": 0.0,
        "category": "general_support"
    }
examples = [
    "My card was charged twice",
    "I cannot login with my password",
    "Where is my package?",
    "The app is very slow today",
    "Money left my bank but order is not confirmed",
]
for example in examples:
    print(example, "=>", classify_ticket(example))