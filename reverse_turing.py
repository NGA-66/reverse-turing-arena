import csv, os, random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA_FILE = "answers.csv"   # player answers get saved here

PROMPTS = ["Describe your morning.", "What is your favourite food?",
           "How was your last exam?", "What do you do when you are bored?",
           "Tell me about your city.", "Why do you like music?"]

# Starter examples only. Replace with real AI and real human answers.
BOT = [
 "My morning typically begins with a refreshing routine that helps me feel energized.",
 "I really enjoy a variety of foods, as each cuisine offers unique and delightful flavors.",
 "The exam was a valuable learning experience that highlighted areas for improvement.",
 "When I am bored, I like to explore new hobbies, such as reading or learning a skill.",
 "My city is a vibrant place that offers a rich blend of culture and modern amenities.",
 "Music is a powerful medium that evokes emotions and fosters a sense of connection.",
 "Great question! There are several factors to consider when answering this.",
 "Overall, it was a rewarding experience that I would certainly recommend to others.",
 "Additionally, it is important to maintain a balanced and healthy lifestyle.",
 "As someone who values growth, I find this activity both enjoyable and enriching.",
 "In conclusion, this provides numerous benefits for personal well-being.",
 "I appreciate the opportunity to reflect on this topic in a thoughtful manner."]
HUMAN = [
 "woke up late lol, skipped breakfast and ran to class",
 "biryani. no debate",
 "dont even ask, i blanked on the last two questions",
 "scroll reels till my thumb hurts",
 "its ok i guess, too hot and the traffic is mad",
 "idk it just makes the bus ride less boring",
 "snoozed the alarm like 5 times",
 "maggi at 2am hits different",
 "paper was easy but i messed up the time",
 "mostly i sleep or bug my brother",
 "nothing much to do here tbh",
 "cuz silence is weird when im studying"]

def load_saved():
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE, newline="", encoding="utf-8") as f:
        return [row[1] for row in csv.reader(f)]

def train():
    human = HUMAN + load_saved()
    texts = BOT + human
    labels = [1] * len(BOT) + [0] * len(human)
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False),
        LogisticRegression(C=10, class_weight="balanced"))
    model.fit(texts, labels)
    return model

def bot_score(model, text):
    return round(model.predict_proba([text])[0][1] * 100)

def play():
    model = train()
    board = []
    name = input("Your name: ")
    while True:
        prompt = random.choice(PROMPTS)
        print("\nSound like a BOT:", prompt)
        answer = input("> (type q to quit) ").strip()
        if answer.lower() == "q":
            break
        if len(answer.split()) < 5:
            print("Write at least 5 words.")
            continue
        score = bot_score(model, answer)
        print("Bot score:", score, "%")
        board.append((score, name, answer))
        board.sort(reverse=True)
        print("\n--- Leaderboard ---")
        for s, n, a in board[:5]:
            print(s, "%", n, "-", a[:40])
        with open(DATA_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([prompt, answer])

if __name__ == "__main__":
    play()
