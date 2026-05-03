from flask import Flask, render_template, request, jsonify, session
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from difflib import get_close_matches

app = Flask(__name__)
app.secret_key = "barangay_chatbot_secret_key"

# Training data: (sample message, intent)
training_data = [
    # Greetings
    ("hello", "greeting"),
    ("hi", "greeting"),
    ("good morning", "greeting"),
    ("good afternoon", "greeting"),
    ("hey", "greeting"),

    # Inquiry
    ("inquire", "inquiry"),
    ("inquiry", "inquiry"),
    ("i want to inquire", "inquiry"),
    ("i want to ask", "inquiry"),
    ("can i inquire", "inquiry"),
    ("where can i inquire", "inquiry"),
    ("how to inquire", "inquiry"),
    ("i have an inquiry", "inquiry"),
    ("i have a question", "inquiry"),

    # Barangay Clearance
    ("what are the requirements for barangay clearance", "clearance"),
    ("how to get barangay clearance", "clearance"),
    ("requirements for clearance", "clearance"),
    ("barangay clearance requirements", "clearance"),
    ("what do i need for barangay clearance", "clearance"),
    ("where can i get barangay clearance", "clearance"),
    ("clearance application", "clearance"),

    # Barangay Clearance Validity
    ("how long is barangay clearance valid", "clearance_validity"),
    ("how long is a barangay clearance valid", "clearance_validity"),
    ("barangay clearance validity", "clearance_validity"),
    ("validity of barangay clearance", "clearance_validity"),
    ("when does barangay clearance expire", "clearance_validity"),
    ("expiration of barangay clearance", "clearance_validity"),
    ("how many months is barangay clearance valid", "clearance_validity"),

    # Barangay Certificate
    ("what are the requirements for barangay certificate", "certificate"),
    ("how to get barangay certificate", "certificate"),
    ("requirements for barangay certificate", "certificate"),
    ("barangay certificate requirements", "certificate"),
    ("what do i need for barangay certificate", "certificate"),
    ("where can i get barangay certificate", "certificate"),
    ("certificate application", "certificate"),
    ("barangay certification requirements", "certificate"),
    ("how to request barangay certification", "certificate"),

    # Barangay Blotter
    ("how to blotter", "blotter"),
    ("how to file a blotter", "blotter"),
    ("how can i file a blotter", "blotter"),
    ("barangay blotter", "blotter"),
    ("file a barangay blotter", "blotter"),
    ("requirements for blotter", "blotter"),
    ("what do i need for blotter", "blotter"),
    ("i want to report an incident", "blotter"),
    ("report incident", "blotter"),
    ("report an incident", "blotter"),
    ("incident report", "blotter"),
    ("how to report incident in barangay", "blotter"),

    # Schedule / Office Hours
    ("what is the office schedule", "schedule"),
    ("when is the barangay open", "schedule"),
    ("office hours", "schedule"),
    ("office hrs", "schedule"),
    ("office hour", "schedule"),
    ("what time does the office open", "schedule"),
    ("barangay office schedule", "schedule"),
    ("what time does the office close", "schedule"),
    ("is the barangay open today", "schedule"),

    # Announcements
    ("what are the announcements", "announcements"),
    ("barangay announcements", "announcements"),
    ("latest announcements", "announcements"),
    ("any announcement", "announcements"),
    ("new announcement", "announcements"),
    ("updates from barangay", "announcements"),

    # Services
    ("what services are available", "services"),
    ("barangay services", "services"),
    ("available services", "services"),
    ("what services does the barangay offer", "services"),
    ("what can i request in barangay", "services"),
    ("list of barangay services", "services"),
    
     # Payment / Fees
    ("how much is the payment", "payment"),
    ("how much is the fee", "payment"),
    ("how much to pay", "payment"),
    ("clearance fee", "payment"),
    ("certificate fee", "payment"),
    ("blotter fee", "payment"),
     ("how much", "payment"),

    # Thanks
    ("thank you", "thanks"),
    ("thanks", "thanks"),
    ("thank you so much", "thanks"),
    ("thank", "thanks"),
    ("thx", "thanks"),
    ("ty", "thanks"),

    # Goodbye
    ("bye", "goodbye"),
    ("goodbye", "goodbye"),
    ("see you", "goodbye"),

    # Okay
    ("okay", "okay"),
    ("ok", "okay"),
]

# Responses for each intent
responses = {
    "greeting": "Hello! Welcome to the Barangay Chatbot. How can I help you?",

    "inquiry": (
        "You can inquire about barangay clearance, barangay certificate, barangay blotter, "
        "schedule, services, and announcements. Please type your question so I can assist you."
    ),

    "clearance": (
        "The requirements for barangay clearance are:<br>"
        "1. Valid ID<br>"
        "2. Proof of residence<br>"
        "3. Payment of the required fee"
    ),

    "clearance_validity": (
        "A Barangay Clearance is typically valid for six months to one year. "
        "However, many institutions prefer a clearance issued within the last 3 to 6 months."
    ),

    "certificate": (
        "The requirements for barangay certificate are:<br>"
        "1. Valid ID<br>"
        "2. Proof of residence<br>"
        "3. Purpose of request<br>"
        "Additional requirements may be needed depending on the type of certificate."
    ),

    "blotter": (
        "To file a barangay blotter, you may visit the barangay office and report the incident.<br>"
        "Please bring a valid ID and provide the complete details of the incident, such as:<br>"
        "1. Date and time of the incident<br>"
        "2. Location of the incident<br>"
        "3. Persons involved<br>"
        "4. Clear statement of what happened"
    ),

    "requirements": (
        "You asked about requirements. Please choose one:<br><br>"
        "1. Barangay Clearance Requirements<br>"
        "2. Barangay Certificate Requirements<br>"
        "3. Barangay Blotter Requirements<br><br>"
        "Please type <b>1</b>, <b>2</b>, or <b>3</b>."
    ),

    "schedule": "The barangay office is open from Monday to Friday, 8:00 AM to 5:00 PM.",

    "announcements": (
        "Current barangay announcements are available at the barangay office or "
        "official posting channels."
    ),

    "services": (
        "The barangay offers services such as barangay clearance, barangay certificate, "
        "barangay blotter, certification, announcements, and other public assistance."
    ),
    
    "payment": (
        "Here are the usual fees:<br><br>"
        "• Clearance: ₱50–₱100<br>"
        "• Certificate: ₱30–₱80<br>"
        "• Blotter: FREE"
    ),

    "okay": "Okay! If you have any more questions, feel free to ask.",
    "thanks": "You're welcome!",
    "goodbye": "Goodbye! Have a nice day.",
    
    "payment_clearance": "Barangay Clearance fee is ₱50–₱100.",
    "payment_certificate": "Barangay Certificate fee is ₱30–₱80.",
    "payment_blotter": "Barangay blotter is FREE."
    
        
}

# Suggested questions
suggestion_questions = {
    "inquiry": "How can I inquire about barangay services?",
    "clearance": "What are the requirements for barangay clearance?",
    "clearance_validity": "How long is a Barangay Clearance valid?",
    "certificate": "What are the requirements for barangay certificate?",
    "blotter": "How to file a barangay blotter?",
    "schedule": "Office hours?",
    "announcements": "What are the announcements?",
    "services": "What services are available?"
}

fallback_response = (
    "Sorry, I did not understand your question. "
    "Please rephrase it. I can help with clearance, certificate, blotter, inquiry, schedule, services, and announcements, or you can visit the barangay hall for further assistance."
)

# Prepare training data
texts = [item[0] for item in training_data]
labels = [item[1] for item in training_data]

# Convert text into numeric features using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Train Naive Bayes model
nb_model = MultinomialNB()
nb_model.fit(X, labels)

# Train Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X, labels)


def clear_pending():
    session.pop("pending_intent", None)
    session.pop("pending_options", None)


def get_suggestions(user_input):
    user_input = user_input.lower().strip()

    if user_input == "what":
        session["pending_options"] = {
            "1": "inquiry",
            "2": "clearance",
            "3": "clearance_validity",
            "4": "certificate",
            "5": "blotter",
            "6": "schedule",
            "7": "announcements",
            "8": "services"
        }

        return (
            "Sorry, I did not understand what you mean. Please choose one:<br><br>"
            "1. How can I inquire about barangay services?<br>"
            "2. What are the requirements for barangay clearance?<br>"
            "3. How long is a Barangay Clearance valid?<br>"
            "4. What are the requirements for barangay certificate?<br>"
            "5. How to file a barangay blotter?<br>"
            "6. Office hours?<br>"
            "7. What are the announcements?<br>"
            "8. What services are available?<br><br>"
        )

    return None


def get_keyword_intent(user_input):
    user_input = user_input.lower()
    
        # ✅ PAYMENT (NEW - VERY IMPORTANT)
    if "payment" in user_input or "fee" in user_input or "how much" in user_input or "how much to pay" in user_input or "how much is the fee" in user_input or "how much is the payment" in user_input:
        last_intent = session.get("last_intent")

        if last_intent == "clearance":
            return "payment_clearance"

        if last_intent == "certificate":
            return "payment_certificate"

        if last_intent == "blotter":
            return "payment_blotter"

        return "payment"

    # Inquiry
    if "inquire" in user_input or "inquiry" in user_input or "question" in user_input:
        return "inquiry"

    # Blotter
    if (
        "blotter" in user_input
        or "incident report" in user_input
        or "report incident" in user_input
        or "report an incident" in user_input
    ):
        return "blotter"

    # Clearance validity
    if (
        ("how long" in user_input and "clearance" in user_input)
        or ("validity" in user_input and "clearance" in user_input)
        or ("expire" in user_input and "clearance" in user_input)
        or ("expiration" in user_input and "clearance" in user_input)
        or ("months" in user_input and "clearance" in user_input)
    ):
        return "clearance_validity"

    # General requirements
    if "requirement" in user_input or "requirements" in user_input:
        if "certificate" in user_input or "certification" in user_input:
            return "certificate"

        if "clearance" in user_input:
            return "clearance"

        if "blotter" in user_input:
            return "blotter"

        session["pending_options"] = {
            "1": "clearance",
            "2": "certificate",
            "3": "blotter"
        }

        return "requirements"

    if "certificate" in user_input or "certification" in user_input:
        return "certificate"

    if "clearance" in user_input:
        return "clearance"

    if (
        "schedule" in user_input
        or "office hour" in user_input
        or "office hours" in user_input
        or "office hrs" in user_input
        or "open" in user_input
        or "close" in user_input
    ):
        return "schedule"

    if (
        "announcement" in user_input
        or "announcements" in user_input
        or "update" in user_input
        or "updates" in user_input
    ):
        return "announcements"

    if "service" in user_input or "services" in user_input:
        return "services"

    return None


def get_typo_suggestion(user_input):
    user_input = user_input.lower().strip()

    possible_questions = [
        text.lower() for text, intent in training_data
        if intent not in ["greeting", "thanks", "goodbye", "okay"]
    ]

    matches = get_close_matches(
        user_input,
        possible_questions,
        n=1,
        cutoff=0.70
    )

    if matches and user_input != matches[0]:
        matched_question = matches[0]

        matched_intent = None
        for text, intent in training_data:
            if text.lower() == matched_question:
                matched_intent = intent
                break

        if matched_intent:
            session["pending_intent"] = matched_intent

            return (
                "Sorry, I did not understand your question clearly. "
                "Did you mean:<br><br>"
                f"<b>{matched_question.capitalize()}?</b>"
            )

    return None


def get_bot_reply(user_input):
    user_input = user_input.lower().strip()

    greetings = ["hello", "hi", "hey", "good morning", "good afternoon"]
    thanks_words = ["thanks", "thank you", "thank you so much", "thank", "thx", "ty"]
    goodbye_words = ["bye", "goodbye", "see you"]
    okay_words = ["okay", "ok", "oki", "okie", "alright", "sige"]
    yes_words = ["yes", "yeah", "yup", "oo", "opo"]
    no_words = ["no", "nope", "hindi"]

    # If bot gave multiple choices, user must choose number
    pending_options = session.get("pending_options")
    if pending_options:
        if user_input in pending_options:
            selected_intent = pending_options[user_input]
            clear_pending()
            return responses.get(selected_intent, fallback_response)

        if user_input in yes_words:
            return "Please choose a number from the options shown."

        if user_input in no_words:
            clear_pending()
            return "Okay. Please rephrase your question so I can understand it better."

    # If bot gave one suggestion, yes should continue
    pending_intent = session.get("pending_intent")
    if pending_intent:
        if user_input in yes_words:
            selected_intent = pending_intent
            clear_pending()
            return responses.get(selected_intent, fallback_response)

        if user_input in no_words:
            clear_pending()
            return "Okay. Please rephrase your question so I can understand it better."

    # Direct checks
    if user_input in greetings:
        clear_pending()
        return responses["greeting"]

    if user_input in thanks_words:
        clear_pending()
        return responses["thanks"]

    if user_input in goodbye_words:
        clear_pending()
        return responses["goodbye"]

    if user_input in okay_words:
        clear_pending()
        return responses["okay"]

    # If input is too short and not valid direct word
    if len(user_input) < 3:
        return fallback_response

    # Suggest questions if user typed only "what"
    suggestion_reply = get_suggestions(user_input)
    if suggestion_reply:
        return suggestion_reply

    user_vector = vectorizer.transform([user_input])

    # If user typed random text like "asd"
    if user_vector.nnz == 0:
        return fallback_response

    # Keyword-based direct response
    keyword_intent = get_keyword_intent(user_input)
    if keyword_intent:
        session["last_intent"] = keyword_intent  # ✅ ADD THIS
    if keyword_intent != "requirements":
        clear_pending()
    return responses.get(keyword_intent, fallback_response)

    # Naive Bayes prediction
    probabilities = nb_model.predict_proba(user_vector)[0]
    max_probability = max(probabilities)
    nb_intent = nb_model.predict(user_vector)[0]

    # If confidence is low, check typo suggestion
    if max_probability < 0.35:
        typo_reply = get_typo_suggestion(user_input)

        if typo_reply:
            return typo_reply

    # If confidence is too low and no suggestion is found
    if max_probability < 0.25:
        return fallback_response

    # Decision Tree prediction
    dt_intent = dt_model.predict(user_vector)[0]

    if nb_intent == dt_intent:
        final_intent = nb_intent
    else:
        final_intent = nb_intent

    session["last_intent"] = final_intent  # ✅ ADD THIS
    clear_pending()
    return responses.get(final_intent, fallback_response)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"reply": "Please type a message first."})

    bot_reply = get_bot_reply(user_message)
    return jsonify({"reply": bot_reply})


if __name__ == "__main__":
    app.run(debug=True)