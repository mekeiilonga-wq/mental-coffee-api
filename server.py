from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import random
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import uvicorn

# Download required NLTK resources
nltk.download('vader_lexicon')

# Initialize Sentiment Analyzer
sia = SentimentIntensityAnalyzer()

# Load KJV Bible (Fix for Nested Structure)
def load_bible():
    try:
        with open("kjv.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        if "books" not in data:
            raise ValueError("Invalid JSON structure: Missing 'books' key.")

        verses = []
        for book in data["books"]:
            for chapter in book["chapters"]:
                for verse in chapter["verses"]:
                    verses.append({
                        "book": book["name"],
                        "chapter": chapter["chapter"],
                        "verse": verse["verse"],
                        "text": verse["text"]
                    })

        print(f"✅ Loaded {len(verses)} verses from KJV Bible.")
        return verses

    except Exception as e:
        print(f"❌ Error loading KJV Bible: {e}")
        return []  # Return an empty list if loading fails

bible = load_bible()

# FastAPI app
app = FastAPI()

# Request Model
class InputData(BaseModel):
    text: str

# Function to get random verses
def get_verses(category):
    categories = {
        "positive": ["love", "joy", "peace", "hope"],
        "neutral": ["wisdom", "guidance"],
        "negative": ["comfort", "faith", "strength"]
    }
    chosen_category = categories.get(category, ["wisdom"])

    verses = [verse for verse in bible if any(word in verse["text"].lower() for word in chosen_category)]

    if not verses:
        return ["No matching verses found."]

    return random.sample(verses, min(3, len(verses)))

@app.get("/")
def root():
    return {"message": "Mental Coffee API is running!"}

# Sentiment Analysis Route with Error Handling
@app.post("/analyze")
async def analyze_sentiment(input_data: InputData):
    try:
        # Validate input
        if not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Input text cannot be empty.")

        sentiment_score = sia.polarity_scores(input_data.text)["compound"]

        if sentiment_score >= 0.3:
            sentiment = "positive"
        elif sentiment_score <= -0.3:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        verses = get_verses(sentiment)
        
        return {"sentiment": sentiment, "verses": [v["text"] if isinstance(v, dict) else v for v in verses]}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
