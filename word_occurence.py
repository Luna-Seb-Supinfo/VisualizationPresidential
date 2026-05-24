import pandas as pd
import ast
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

dataset = pd.read_csv('assets/clean_inaug_speeches.csv')

def convert_to_list(value):
    if isinstance(value, list):
        return value
    
    if pd.isna(value):
        return []
    
    try:
        return ast.literal_eval(value)
    except:
        return []

lemms = dataset['lemms'].apply(convert_to_list) # On transforme en liste pour pouvoir manipuler
all_words = [lemm.lower() for lemms in lemms for lemm in lemms] # On récupère tous les mots

print('Détermination des mots les plus présents')
word_frequencies = Counter(all_words)


wordcloud = WordCloud(
    width=1500, # Pour éviter que ça soit flou
    height=1000,
    max_words=150,
    collocations=False,
    colormap="Accent",
    margin=5,
    min_font_size=10
).generate_from_frequencies(word_frequencies)

plt.figure(figsize=(8, 6), facecolor="#000000")
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Nuage des mots les plus fréquents et significatifs\n dans les discours inauguraux", pad=30, color="white", fontsize=16)
plt.show()