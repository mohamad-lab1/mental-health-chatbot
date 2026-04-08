"""
respond.py — Maps detected emotion intent to empathetic responses.
This is the chatbot's "output layer" — the part the user sees in the demo.
"""

import random

# Response templates per emotion category
# Multiple options per emotion → chatbot feels less robotic
RESPONSES = {
    # Positive emotions
    "joyful": [
        "That's wonderful to hear! It sounds like things are going really well for you.",
        "I love that! Joy like that is worth holding onto.",
        "You deserve to feel this way. What's making you feel so good?",
    ],
    "excited": [
        "That energy is contagious! What's got you so excited?",
        "That's amazing — tell me more about what's happening!",
        "It sounds like something really great is on the horizon for you.",
    ],
    "proud": [
        "You should absolutely feel proud. That takes real effort.",
        "That's a real achievement. Give yourself credit for it.",
        "Moments like these are worth celebrating. Well done.",
    ],
    "grateful": [
        "Gratitude is such a powerful feeling. What are you grateful for?",
        "It's beautiful that you can find things to appreciate right now.",
        "That sense of thankfulness says a lot about you.",
    ],
    "hopeful": [
        "Hope is so important. Hold onto that feeling.",
        "It sounds like you can see a light ahead — that matters a lot.",
        "That hopefulness will carry you further than you know.",
    ],
    "content": [
        "There's real value in feeling content. Not everything needs to be exciting.",
        "That kind of peace is something many people search for. Cherish it.",
        "It sounds like you're in a good place right now.",
    ],

    # Difficult emotions
    "anxious": [
        "It sounds like you're carrying a lot right now. Anxiety like that is exhausting. You don't have to face this alone.",
        "That kind of worry can be really overwhelming. Take it one breath at a time.",
        "I hear you. Feeling anxious is hard — is there something specific weighing on you?",
    ],
    "sad": [
        "I'm really sorry you're feeling this way. Sadness is hard to sit with.",
        "It's okay to feel sad. You don't have to pretend everything is fine.",
        "I'm here with you in this. What's been bringing you down?",
    ],
    "devastated": [
        "That sounds incredibly painful. I'm so sorry you're going through this.",
        "Feeling devastated is one of the hardest things. Please know you're not alone.",
        "I can hear how much pain you're in. It's okay to let yourself feel this.",
    ],
    "lonely": [
        "Loneliness can feel so heavy. I'm glad you're talking about it.",
        "You reaching out right now takes courage. You're not as alone as you feel.",
        "That feeling of isolation is really hard. What's been making you feel this way?",
    ],
    "afraid": [
        "Fear is a real and valid feeling. What's making you feel afraid?",
        "It's okay to be scared. What matters is you're not facing it silently.",
        "I'm here. Fear can feel so isolating — what's going on?",
    ],
    "angry": [
        "It sounds like something really got to you. Anger usually means something important was crossed.",
        "That frustration makes sense. Do you want to talk about what happened?",
        "I hear that you're angry. Let it out — what's going on?",
    ],
    "disgusted": [
        "That sounds really upsetting. It's okay to feel strongly about things that cross your values.",
        "Some things genuinely deserve that reaction. What happened?",
        "Your feelings make sense. Want to talk through what's bothering you?",
    ],
    "furious": [
        "That level of anger tells me something serious happened. I'm listening.",
        "You have every right to feel this way. What's going on?",
        "Let it out — I'm here. What's got you feeling this strongly?",
    ],
    "terrified": [
        "That sounds really frightening. You don't have to face this fear alone.",
        "I'm so sorry you're feeling this scared. What's happening?",
        "Being terrified is exhausting. I'm here — tell me what's going on.",
    ],
    "embarrassed": [
        "Embarrassment can feel so big in the moment. I promise it fades.",
        "Whatever happened, it doesn't define you. Everyone has moments like this.",
        "I hear you. What happened?",
    ],
    "ashamed": [
        "Shame is one of the heaviest feelings there is. You don't have to carry it alone.",
        "Whatever you're going through, you deserve compassion — especially from yourself.",
        "I'm here, without judgment. What's making you feel this way?",
    ],
    "guilty": [
        "Guilt shows you care. But it's important not to let it consume you.",
        "Whatever happened, you deserve a chance to move forward. What's on your mind?",
        "I hear you. Guilt is heavy — let's talk about it.",
    ],
    "jealous": [
        "Jealousy is something everyone feels. It often points to something we really want.",
        "That feeling makes sense. What's been triggering it?",
        "It's okay to feel this way. Jealousy usually says more about our own desires than anything else.",
    ],
    "disappointed": [
        "Disappointment really stings, especially when you had high hopes.",
        "I'm sorry it didn't go the way you wanted. What happened?",
        "That kind of letdown is hard. Give yourself time to sit with it.",
    ],
    "surprised": [
        "Surprises can really catch us off guard! What happened?",
        "That sounds unexpected — in a good or bad way?",
        "Tell me more — what surprised you?",
    ],
    "nostalgic": [
        "Nostalgia is such a bittersweet feeling. What memory came up for you?",
        "There's something beautiful about looking back. What are you remembering?",
        "Those memories clearly mean a lot to you. Tell me about them.",
    ],
    "caring": [
        "It's clear how much you care. That kind of empathy is a real gift.",
        "Your compassion for others really comes through.",
        "Caring so deeply takes a lot out of you. How are *you* doing?",
    ],
    "faithful": [
        "That kind of commitment is admirable. What keeps you going?",
        "Your dedication really shows. That's not easy to maintain.",
        "It sounds like this means a lot to you. Tell me more.",
    ],
    "trusting": [
        "Trust is such an important foundation. It sounds like you have that here.",
        "That kind of openness takes courage. I'm glad you feel safe.",
        "What's making you feel like you can trust in this situation?",
    ],
    "anticipating": [
        "That anticipation can feel electric! What's coming up?",
        "Something good is on the way — what are you looking forward to?",
        "That kind of excited waiting is its own kind of joy. What's ahead?",
    ],
}

# Fallback for any emotion not explicitly in the map
DEFAULT_RESPONSES = [
    "Thank you for sharing that with me. How are you feeling right now?",
    "I hear you. Whatever you're going through, you don't have to face it alone.",
    "That sounds significant. Do you want to talk more about it?",
]


def get_response(emotion_label: str) -> str:
    """Return a random empathetic response for the given emotion label."""
    options = RESPONSES.get(emotion_label.lower(), DEFAULT_RESPONSES)
    return random.choice(options)


def get_confidence_label(confidence: float) -> str:
    """Convert a confidence score to a human-readable label."""
    if confidence >= 0.85:
        return "very confident"
    elif confidence >= 0.65:
        return "fairly confident"
    elif confidence >= 0.45:
        return "somewhat uncertain"
    else:
        return "uncertain"


if __name__ == "__main__":
    print(get_response("anxious"))
    print(get_response("joyful"))
    print(get_response("devastated"))
