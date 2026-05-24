import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

dataset = pd.read_csv('assets/clean_inaug_speeches.csv')
nltk.download('vader_lexicon')
analyzer = SentimentIntensityAnalyzer()

def get_sentiment_scores(text):
    return analyzer.polarity_scores(text)

sentiments = dataset['text'].apply(get_sentiment_scores)

dataset['sentiment_compound'] = sentiments.apply(lambda score: score['compound'])
dataset['sentiment_negative'] = sentiments.apply(lambda score: score['neg'])
dataset['sentiment_neutral'] = sentiments.apply(lambda score: score['neu'])
dataset['sentiment_positive'] = sentiments.apply(lambda score: score['pos'])

def get_tonality(compound):
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    else:
        return "neutral"

dataset['tonality'] = dataset['sentiment_compound'].apply(get_tonality)

colors = {
    "positive": "#3C3B6E",  # bleu
    "negative": "#B22234",  # rouge
    "neutral": "#A9A9A9"    # gris
}

bar_colors = dataset['tonality'].map(colors)

# Label affiché sur l'axe Y
dataset['label'] = dataset['Name'] + " - " + dataset['Date'].astype(str)

# Taille dynamique selon le nombre de discours
fig_height = max(10, len(dataset) * 0.35)

plt.figure(figsize=(14, fig_height), facecolor="#000000")
ax = plt.gca()
ax.set_facecolor("#000000")

plt.bar(
    dataset['label'],
    dataset['sentiment_compound'],
    color=bar_colors
)

# Ligne centrale neutre
plt.axvline(0, color="white", linewidth=1)

# Seuils VADER
plt.axvline(0.05, color="gray", linestyle="--", linewidth=1)
plt.axvline(-0.05, color="gray", linestyle="--", linewidth=1)

plt.xlabel("Score compound VADER", color="white")

plt.title(
    "Tonalité de chaque discours inaugural\n",
    color="white",
    pad=20,
    fontsize=16
)

plt.xticks(color="white")
plt.yticks(color="white", fontsize=8)

legend_elements = [
    Patch(facecolor="#3C3B6E", label="Positive"),
    Patch(facecolor="#A9A9A9", label="Neutre"),
    Patch(facecolor="#B22234", label="Négative")
]

plt.savefig(
    "assets/tonality_by_speech.png",
    facecolor="#000000",
    dpi=300
)

plt.show()