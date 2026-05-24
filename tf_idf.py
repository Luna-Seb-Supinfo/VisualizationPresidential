import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt

dataset = pd.read_csv('assets/clean_inaug_speeches.csv')

# A changer pour modifier le graphe
index_discours_a = 0
index_discours_b = 57
top_words = 15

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
corpus = lemms.apply(lambda lemms: " ".join(lemms))

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

words = vectorizer.get_feature_names_out()
tfidf_matrix = X.toarray()

score_discours_a = tfidf_matrix[index_discours_a]
score_discours_b = tfidf_matrix[index_discours_b]
avg_tfidf = score_discours_b + score_discours_a

common_words_mask = (score_discours_a > 0) & (score_discours_b > 0)
common_indices = np.where(common_words_mask)[0]

# Indices
indices_a = avg_tfidf.argsort()[:top_words]
indices_b = avg_tfidf.argsort()[-top_words:]
selected_indices = common_indices[
    np.argsort(avg_tfidf[common_indices])[-top_words:]
]

selected_indices = selected_indices[np.argsort(avg_tfidf[selected_indices])]

selected_words = words[selected_indices]
scores_a = score_discours_a[selected_indices]
scores_b = score_discours_b[selected_indices]

x = np.arange(len(selected_words))

nom_discours_a = dataset.iloc[index_discours_a]["Name"]
nom_discours_b = dataset.iloc[index_discours_b]["Name"]

plt.figure(figsize=(12, 6), facecolor="#000000")
plt.bar(
    x,
    scores_b,
    label=f"{nom_discours_b}",
    color='#B22234'
)

plt.bar(
    x,
    -scores_a,
    color='#00b4d8',
    label=f"{nom_discours_a}"
)

plt.axhline(0, color="white", linewidth=1)
plt.xticks(
    x,
    words[selected_indices],
    rotation=45,
    ha="right",
    color="white"
)

plt.xlabel("Mots", color="white")
plt.ylabel("Score TF-IDF moyen", color="white")
plt.title(
    f"Opposition TF-IDF entre le discours de {nom_discours_a} et {nom_discours_b}",
    color="white",
    pad=20
)

plt.legend(
    facecolor="#000000",
    edgecolor="white",
    labelcolor="white"
)

ax = plt.gca()
ax.set_facecolor("#000000")
plt.show()