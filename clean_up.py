import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

dataset = pd.read_csv('assets/inaug_speeches.csv')

print('Nettoyage des données...')
dataset = dataset.drop_duplicates()
dataset['text'] = dataset['text'].str.replace("\uFFFD", "") # On supprime les caractères non reconnus : "�"
dataset['text'] = dataset['text'].str.replace("\u00A0", "", regex=False) # On supprime les espaces invisibles rajoutés
dataset['text'] = dataset['text'].str.replace(r"[\x00-\x1F\x7F-\x9F]", "", regex=True) # On supprime les caractères de contrôles qu'on trouve dans le texte
dataset['text'] = dataset['text'].str.replace(r"<\s*U\+[0-9A-Fa-f]+\s*>", "", regex=True) # On supprime les caractères Unicode bizarre dans le texte
dataset['text'] = dataset['text'].str.replace(r"[\t\n\r]+", "", regex=True) # On supprime les tabulations et saut de lignes qui ne servent pas à l'analyse dans le texte
dataset['text'] = dataset['text'].str.replace(r" +", " ", regex=True) # On supprime les espaces trop nombreux en un seul

print('Suppression des données nulles...')
missing_data = dataset[dataset.isnull().any(axis=1)]
dataset = dataset.dropna(subset=['text'])

print('Tokenisation des discours...')
nltk.download('punkt_tab')
dataset['tokens'] = dataset['text'].apply(word_tokenize)


print("Suppression des stop words...")
default_stopwords = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if",
    "in", "into", "is", "it", "no", "not", "of", "on", "or", "such",
    "that", "the", "their", "then", "there", "these", "they", "this",
    "to", "was", "will", "with", "which",
    # Pronons
    "we", "our", "us", "i", "me", "my", "you", "your", "he", "him",
    "his", "she", "her", "hers", "them", "its", "were", "been", "being",
    "have", "has", "had", "do", "does", "did", "shall", "would", "could",
    "should", "may", "might", "must", "can", "one", "any", "all", "more",
    "most", "other", "some", "many", "much", "each", "every", "both",
    "here", "now", "only", "very", "upon", "before", "after", "because",
    "without", "within", "among", "through", "over", "under", "out",
    "up", "down", "so", "than"
}
dataset['tokens'] = dataset['tokens'].apply(
    lambda tokens: [
        token for token in tokens
        if token.isalpha() and token.lower() not in default_stopwords
    ]
)


print('Lemmatisation des tokens...')
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()
dataset['lemms'] = dataset['tokens'].apply(
    lambda tokens: [lemmatizer.lemmatize(token) for token in tokens if token.isalpha()] # On retire les chiffres car ils ne servent pas pour l'analyse
)


print('Tagging des tokens lemmatisés...')
def pos_speech_tagger(word):
    if word.istitle():
        return (word, "NNP") # Nom propre
    elif len(word) > 3:
        return (word, "NN") # Nom
    else:
        return (word, "UNK") # Inconnu

dataset['pos_tags'] = dataset['tokens'].apply(
    lambda tokens: [pos_speech_tagger(word) for word in tokens]
)


print('Création du CSV nettoyé et traité...')
dataset.to_csv('assets/clean_inaug_speeches.csv', index=False)
print('Création terminée !')