"""Day 15 — News Category Classifier (TF-IDF + Naive Bayes).

Give the program a news headline and it tells you which section of the
newspaper it belongs in: sport, technology, business or entertainment.

It learns from 160 short headlines written for this project (40 per
category) — no download, no big dataset. Each headline is turned into
numbers with TF-IDF (words that are rare across all headlines count
more), and a Multinomial Naive Bayes classifier learns which words
point at which category. "Goal" and "match" point at sport, "chip"
and "software" point at technology, and so on.

Run it with no arguments to train and see a demo:

    python news_classifier.py

Or classify your own headline:

    python news_classifier.py --headline "Local team wins the final in extra time"

How it works: Naive Bayes counts how often each word appears in each
category during training. For a new headline it multiplies the
probabilities of its words for every category (with a little smoothing
so unseen words do not zero the score) and picks the category with the
highest total. It is the same idea as Day 2's spam filter, but here the
classes are four news topics instead of spam vs ham.
"""

import argparse
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# 160 short headlines, 40 per category, written for this project.
# They are deliberately plain: each category has its own clue words
# (goal, chip, shares, film), which is exactly what Naive Bayes learns.
DATA = [
    # --- Sport ---
    ("Local team wins the final in extra time", "sport"),
    ("Striker scores twice as champions keep winning run alive", "sport"),
    ("Captain out injured for the rest of the season", "sport"),
    ("Underdogs stun favourites in cup upset", "sport"),
    ("Coach signs new three year deal after title triumph", "sport"),
    ("Goalkeeper saves penalty to secure a draw", "sport"),
    ("Tennis star reaches semi final after five set battle", "sport"),
    ("Cricket side declare early and set hosts a big target", "sport"),
    ("Sprinter breaks national record in 100 metres", "sport"),
    ("Football club sign young midfielder for record fee", "sport"),
    ("Rugby side win derby in front of a sell out crowd", "sport"),
    ("Olympic swimmer qualifies fastest in morning heats", "sport"),
    ("Golf leader holds nerve to win by two shots", "sport"),
    ("Basketball side fight back from 20 points down to win", "sport"),
    ("Cyclist takes yellow jersey after mountain stage", "sport"),
    ("Boxer defends world title with points win", "sport"),
    ("Hockey team book place in the grand final", "sport"),
    ("Formula One driver takes pole position in qualifying", "sport"),
    ("Badminton pair reach doubles final in straight sets", "sport"),
    ("Marathon winner crosses the line in course record time", "sport"),
    # --- Technology ---
    ("New smartphone chip promises twice the battery life", "technology"),
    ("Software update fixes security flaw in popular browser", "technology"),
    ("Tech giant unveils laptop with built in AI assistant", "technology"),
    ("Cloud firm opens new data centre in regional city", "technology"),
    ("Electric car maker cuts prices after record sales", "technology"),
    ("Researchers build robot that can fold laundry", "technology"),
    ("New satellite will track wildfires from space", "technology"),
    ("Startup launches app that translates speech in real time", "technology"),
    ("Quantum computer solves problem in minutes not years", "technology"),
    ("Social network adds tool to limit screen time for teens", "technology"),
    ("Wearable device warns users of irregular heartbeat", "technology"),
    ("Game studio announces sequel to hit adventure title", "technology"),
    ("Engineers test drone that delivers parcels to rooftops", "technology"),
    ("New battery can charge an electric car in ten minutes", "technology"),
    ("Open source project reaches one million downloads", "technology"),
    ("Phone makers agree on one charging cable for all devices", "technology"),
    ("Scientists train AI to spot early signs of disease", "technology"),
    ("Internet provider rolls out faster broadband to suburbs", "technology"),
    ("Smart home hub now controls lights with a voice command", "technology"),
    ("Video streaming service adds offline downloads on mobile", "technology"),
    # --- Business ---
    ("Shares rise after central bank holds interest rates steady", "business"),
    ("Supermarket chain reports record Christmas sales", "business"),
    ("Airline announces new routes and cheaper fares", "business"),
    ("Coffee chain to open 50 new stores and hire 500 workers", "business"),
    ("Oil price falls as supply fears ease", "business"),
    ("Bank lifts profit as lending grows", "business"),
    ("Retailer cuts prices to win back shoppers", "business"),
    ("Mining company finds rich gold deposit in outback", "business"),
    ("Small businesses call for tax relief in budget", "business"),
    ("Unemployment falls to lowest level in fifty years", "business"),
    ("Property prices climb in capital cities", "business"),
    ("Exporters welcome new trade deal with neighbours", "business"),
    ("Factory to close with 200 jobs lost", "business"),
    ("Startup raises millions to expand overseas", "business"),
    ("Wages grow fastest in a decade, figures show", "business"),
    ("Energy bills to fall for households next winter", "business"),
    ("Car maker recalls vehicles over faulty brakes", "business"),
    ("Tourism booms as visitors return in record numbers", "business"),
    ("Farmers welcome rain after months of drought", "business"),
    ("Online shopping surges as stores close early", "business"),
    # --- Entertainment ---
    ("Blockbuster sequel breaks opening weekend records", "entertainment"),
    ("Pop star announces world tour with dates in Australia", "entertainment"),
    ("Hit musical extends run after selling out", "entertainment"),
    ("Actor wins best actress award at film festival", "entertainment"),
    ("Streaming drama tops charts in 40 countries", "entertainment"),
    ("Comedian sells out arena shows in record time", "entertainment"),
    ("New album debuts at number one on the charts", "entertainment"),
    ("Classic novel to be made into a television series", "entertainment"),
    ("Dance show wows judges with perfect score", "entertainment"),
    ("Rock band reunite for one off charity concert", "entertainment"),
    ("Children's film delights critics at premiere", "entertainment"),
    ("Reality show final draws biggest audience of the year", "entertainment"),
    ("Famous singer to perform at half time show", "entertainment"),
    ("Theatre company stages Shakespeare in the park", "entertainment"),
    ("Award winning director starts filming new thriller", "entertainment"),
    ("Podcast host lands interview with former president", "entertainment"),
    ("Video game soundtrack wins top music prize", "entertainment"),
    ("Art exhibition draws huge crowds on opening day", "entertainment"),
    ("Soap star leaves show after ten years", "entertainment"),
    ("Bestselling author releases long awaited sequel", "entertainment"),
    # --- Sport (extra) ---
    ("Wicket falls as fast bowler strikes twice in one over", "sport"),
    ("Penalty shootout decides tense cup semi final", "sport"),
    ("Grand slam champion cruises into the quarter finals", "sport"),
    ("Midfielder sent off as derby ends in a brawl", "sport"),
    ("Striker breaks scoring record with hat trick", "sport"),
    ("Goalkeeper heroics keep clean sheet in away win", "sport"),
    ("Test match ends in thrilling draw on final day", "sport"),
    ("Sprint relay team take gold in photo finish", "sport"),
    ("Defender heads in late winner from a corner", "sport"),
    ("Champion jockey rides winner at the Melbourne Cup", "sport"),
    ("Halfback kicks field goal to seal rugby league win", "sport"),
    ("Cricketer smashes fastest century in tournament history", "sport"),
    ("Tennis doubles pair save three match points to win", "sport"),
    ("Football fans celebrate promotion after play off win", "sport"),
    ("Darts champion hits nine darter in front of home crowd", "sport"),
    ("Surfer rides perfect wave to claim world title", "sport"),
    ("Netball side unbeaten after ten rounds", "sport"),
    ("Rower wins gold medal in single sculls final", "sport"),
    ("Coach blames referees after controversial defeat", "sport"),
    ("Young striker called up to national squad", "sport"),
    # --- Technology (extra) ---
    ("Artificial intelligence writes code faster than humans", "technology"),
    ("Semiconductor shortage delays new games console", "technology"),
    ("Self driving taxi service launches in city centre", "technology"),
    ("Cybersecurity experts warn of phishing scam targeting banks", "technology"),
    ("Virtual reality headset lets users walk inside games", "technology"),
    ("New microchip uses a fraction of the power", "technology"),
    ("Satellite broadband brings internet to remote farms", "technology"),
    ("Robot vacuum maps your home and cleans itself", "technology"),
    ("Smart watch detects falls and calls for help", "technology"),
    ("3D printer builds house in under a week", "technology"),
    ("Electric scooter sharing scheme arrives in Melbourne", "technology"),
    ("New graphics card renders games in stunning detail", "technology"),
    ("Data breach exposes passwords of millions of users", "technology"),
    ("Voice assistant understands commands in fifty languages", "technology"),
    ("Foldable phone screen survives 200000 bends in test", "technology"),
    ("Scientists use machine learning to predict earthquakes", "technology"),
    ("Laptop battery now lasts a full working day", "technology"),
    ("App lets farmers check soil moisture from a phone", "technology"),
    ("Chatbot answers customer questions day and night", "technology"),
    ("Augmented reality glasses overlay directions on the street", "technology"),
    # --- Business (extra) ---
    ("Stock market hits record high as investors cheer", "business"),
    ("Interest rate rise squeezes mortgage holders", "business"),
    ("Inflation eases to lowest level in two years", "business"),
    ("Supermarket profits soar while shoppers pay more", "business"),
    ("Trade surplus grows as exports to Asia climb", "business"),
    ("Housing affordability worst in decades, report finds", "business"),
    ("Company slashes prices in bid to boost sales", "business"),
    ("Workers win pay rise after strike action", "business"),
    ("Budget delivers surplus and tax cuts for families", "business"),
    ("Shares tumble after profit warning from retailer", "business"),
    ("Central bank warns of slowdown in housing market", "business"),
    ("Investors pour money into renewable energy projects", "business"),
    ("Small business confidence at highest in years", "business"),
    ("Petrol prices drop for third week in a row", "business"),
    ("Airline profits take off as travel demand surges", "business"),
    ("Insurance premiums rise after floods and fires", "business"),
    ("New factory creates hundreds of jobs in regional town", "business"),
    ("Consumer spending falls as households tighten belts", "business"),
    ("Gold price soars to all time high", "business"),
    ("Bank raises savings rates to attract depositors", "business"),
    # --- Entertainment (extra) ---
    ("Box office hit earns millions in opening weekend", "entertainment"),
    ("Red carpet glamour at film festival premiere", "entertainment"),
    ("Chart topping singer announces surprise new album", "entertainment"),
    ("Comedy series returns for second season on streaming", "entertainment"),
    ("Stage musical wins five awards at ceremony", "entertainment"),
    ("Hollywood star to play superhero in new blockbuster", "entertainment"),
    ("Soap opera celebrates 40 years on television", "entertainment"),
    ("Festival line up features biggest names in music", "entertainment"),
    ("Documentary about wildlife wins audience award", "entertainment"),
    ("Karaoke bar crowned best night out in the city", "entertainment"),
    ("Celebrity chef opens restaurant in Sydney", "entertainment"),
    ("Animated film breaks records for family audiences", "entertainment"),
    ("Jazz festival draws crowds to riverside stages", "entertainment"),
    ("Reality TV star launches own fashion label", "entertainment"),
    ("Broadway hit transfers to London West End", "entertainment"),
    ("DJ set closes festival with spectacular light show", "entertainment"),
    ("Classic rock band announce farewell tour", "entertainment"),
    ("New detective drama keeps viewers guessing", "entertainment"),
    ("Dance troupe tours country with sell out shows", "entertainment"),
    ("Video game adaptation becomes surprise cinema hit", "entertainment"),
]

CATEGORIES = ["business", "entertainment", "sport", "technology"]


def build_model():
    """A TF-IDF + Naive Bayes pipeline, ready to train."""
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", MultinomialNB()),
    ])


def train(split=True, seed=42):
    """Train on the headlines. With split=True, hold out 20% to test on.

    Returns (model, test_headlines, test_labels) or (model, None, None).
    """
    headlines = [text for text, _ in DATA]
    labels = [label for _, label in DATA]
    model = build_model()
    if not split:
        model.fit(headlines, labels)
        return model, None, None
    train_x, test_x, train_y, test_y = train_test_split(
        headlines, labels, test_size=0.2, random_state=seed,
        stratify=labels)
    model.fit(train_x, train_y)
    return model, test_x, test_y


def show_demo(model, test_x, test_y):
    """Print the test score and a few example predictions."""
    predicted = model.predict(test_x)
    print(f"Test accuracy: {accuracy_score(test_y, predicted):.0%} "
          f"({sum(p == t for p, t in zip(predicted, test_y))}"
          f"/{len(test_y)} headlines right)\n")
    print(classification_report(test_y, predicted, zero_division=0))
    print("Example predictions:")
    examples = [
        "Star striker signs for champions in record deal",
        "New phone battery lasts three days on one charge",
        "Shares jump as bank reports strong profit",
        "Pop star sells out stadium tour in minutes",
    ]
    for headline in examples:
        probs = model.predict_proba([headline])[0]
        best = max(zip(model.classes_, probs), key=lambda item: item[1])
        print(f"  {headline!r}\n    -> {best[0]} ({best[1]:.0%} sure)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Classify a news headline: sport, technology, "
                    "business or entertainment.")
    parser.add_argument("--headline", "-H",
                        help="classify this headline instead of the demo")
    args = parser.parse_args(argv)

    if args.headline:
        model, _, _ = train(split=False)
        probs = model.predict_proba([args.headline])[0]
        ranked = sorted(zip(model.classes_, probs),
                        key=lambda item: -item[1])
        print(f"{args.headline!r}")
        for category, prob in ranked:
            print(f"  {category:14s} {prob:.0%}")
        print(f"\nBest guess: {ranked[0][0]}")
        return

    model, test_x, test_y = train()
    print(f"Trained on {len(DATA)} headlines "
          f"({len(DATA) // len(CATEGORIES)} per category).\n")
    show_demo(model, test_x, test_y)


if __name__ == "__main__":
    main(sys.argv[1:])
