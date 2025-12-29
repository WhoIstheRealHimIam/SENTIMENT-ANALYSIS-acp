from transformers import pipeline


sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def analyse_sentiment(user_text):
    output = sentiment_model(user_text)[0]
    sentiment = output["label"]
    confidence = output["score"]
    print(f"Sentiment found! : {sentiment} | Confidence = {confidence:.4f}")

if __name__ == "__main__":
    user_input = input("enter any text;  ")
    analyse_sentiment(user_input)
