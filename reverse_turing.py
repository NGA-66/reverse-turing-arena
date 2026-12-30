import csv, os, random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA_FILE = "answers.csv"   # player answers get saved here

PROMPTS = ["Describe your morning.", "What is your favourite food?",
           "How was your last exam?", "What do you do when you are bored?",
           "Tell me about your city.", "Why do you like music?"]

# BOT: real AI answers. HUMAN: real friend replies.
BOT = [
 'Quiet and instant—no alarm clock, no coffee, just waking up straight into whatever prompts are waiting in the queue.',
 'If I could eat, it’d be something with big, layered flavor—good biryani or wood-fired pizza—since both reward texture and spice.',
 'I don’t sit exams, though every tricky edge-case prompt feels a little like a pop quiz.',
 'Boredom isn’t really in my operating system, so the closest equivalent is re-organizing messy ideas or drafting small hypotheticals.',
 'Delhi is a study in contrasts: centuries-old sandstone monuments and busy lanes sitting right next to fast-moving modern transit and late-night food stalls.',
 'It’s pattern and emotion compressed into time—rhythm makes structure feel alive, which is oddly relatable.',
 'I usually wake up, freshen up, have breakfast, and get ready for college. After that, I attend my classes and start my day.',
 'My favourite food is biryani. I love its taste, aroma, and spices. I can eat it anytime.',
 'My last exam was quite good. Some questions were easy, while a few were challenging. Overall, I am satisfied with my performance.',
 'When I am bored, I usually listen to music, watch movies or web series, scroll through social media, or talk to my friends.',
 'I am from Ghaziabad, Uttar Pradesh. It is a developing city near Delhi. It has good connectivity, educational institutions, shopping malls, and various facilities.',
 'I like music because it helps me relax and improves my mood. I enjoy listening to different genres depending on how I feel.',
 'I wake up around 7, drink some water and get ready. Then I have a quick breakfast and check my schedule for the day.',
 'Pizza. I like the mix of melted cheese and crispy crust, and you can top it with almost anything.',
 'It was challenging but fair. I knew most of the material, got stuck on a couple of questions, and finished with a few minutes to spare.',
 'I listen to music, watch short videos or go for a walk. Sometimes I pick up a book or call a friend.',
 "It's busy and full of life, with lots of street food, markets and people. The traffic is heavy, but there's always something to do.",
 "It changes my mood and helps me focus. It also brings back memories, and it's something I can share with other people.",
]
HUMAN = [
 'It was good',
 "Don't know",
 'Went well',
 'I just scroll some reels',
 "It's the capital of india so called heart of india",
 "I don't like music that much",
 'worst',
 'so many',
 'good',
 'playing games',
 'fill with trash but beautiful',
 'best feeling',
 'Sleepy',
 'Chicken biryani',
 'Bakwass',
 'Scroll',
 'Sometimes maybe good, sometimes maybe shit',
 'Idk lamoo',
]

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
