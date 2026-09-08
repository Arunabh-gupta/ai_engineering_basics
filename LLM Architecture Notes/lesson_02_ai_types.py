def classify_with_rules(message: str) -> dict:
    # support atleast 3 categories: billing, login, technical
    text = message.lower()
    if "payment" in text or "charged" in text or "card" in text:
        return {"category": "billing", "method": "rules"}
    if "otp" in text or "password" in text or "username" in text:
        return {"category": "login", "method": "rules"}
    if "page" in text or "website" in text:
        return {"category": "technical", "method": "rules"}
    return {"category": "general", "method": "rules"}

def classify_with_scores(message: str) -> dict:
    text = message.lower()
    billing_score = 0
    login_score = 0
    technical_score = 0

    billing_patterns = ["payment", "charged", "card", "money", "bank", "deducted"]
    login_patterns = ["login", "password", "otp", "signin", "account"]
    technical_patterns = ["page", "website", "customer support", "browsing"]

    for word in billing_patterns:
        if word in text:
            billing_score += 1

    for word in login_patterns:
        if word in text:
            login_score += 1

    for word in technical_patterns:
        if word in text:
            technical_score += 1

    if billing_score > login_score and billing_score > technical_score:
        return {
            "category": "billing",
            "confidence": billing_score / len(billing_patterns),
            "method": "classify_with_scores"
        }

    if login_score > billing_score and login_score > technical_score:
        return {
            "category": "login",
            "confidence": login_score / len(login_patterns),
            "method": "classify_with_scores"
        }

    if technical_score > billing_score and technical_score > login_score:
        return {
            "category": "technical",
            "confidence": technical_score / len(technical_patterns),
            "method": "classify_with_scores"
        }

    return {
        "category": "general",
        "confidence": 0.0,
        "method": "fake_ml_scoring"
    }


def generate_support_reply(message: str) -> dict:
    classification = classify_with_scores(message)

    if classification["category"] == "billing":
        reply = "It looks like a billing issue. Please share your transaction ID so we can verify the payment."
    elif classification["category"] == "login":
        reply = "It looks like a login issue. Please try resetting your password or request a new OTP."
    elif classification["category"] == "technical":
        reply = "It looks like a technical issue on our website. Please wait for some time as our engineers are working to fix it asap."
    else:
        reply = "Thanks for reaching out. Our support team will review your request."
    return {
        "category": classification["category"],
        "confidence": classification["confidence"],
        "needs_human_review": classification["confidence"] < 0.30,
        "draft_reply": reply,
    }


examples = [
    "My card was charged twice",
    "Money left my bank but order is not confirmed",
    "I cannot login with my password",
    "The app is slow today",
    "The website is running very slow today"
]

for example in examples:
    print("Message:", example)
    print("Rules:", classify_with_rules(example))
    print("Scoring:", classify_with_scores(example))
    print("Generated:", generate_support_reply(example))
    print()