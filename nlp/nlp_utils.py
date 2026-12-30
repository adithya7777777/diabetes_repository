
import re
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Initialize NLP tools
tokenizer = TreebankWordTokenizer()
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# 1. Text preprocessing
def preprocess_text(text):

    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Tokenization
    tokens = tokenizer.tokenize(text)

    processed_tokens = []

    for word in tokens:

        # Stopword removal
        if word not in stop_words and word.isalpha():

            # Lemmatization
            word = lemmatizer.lemmatize(word)

            processed_tokens.append(word)

    return " ".join(processed_tokens)


# 2. Stemming
def apply_stemming(text):

    tokens = tokenizer.tokenize(text.lower())

    return [
        stemmer.stem(word)
        for word in tokens
        if word.isalpha()
    ]


# 3. Tokenization
def tokenize_text(text):

    return tokenizer.tokenize(text)


# 4. TF-IDF and cosine similarity
def find_best_match(user_query, questions):

    processed_questions = [
        preprocess_text(question)
        for question in questions
    ]

    processed_query = preprocess_text(user_query)

    if not processed_query.strip():
        return None, 0

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    try:

        question_vectors = vectorizer.fit_transform(
            processed_questions
        )

        query_vector = vectorizer.transform(
            [processed_query]
        )

        similarities = cosine_similarity(
            query_vector,
            question_vectors
        )[0]

        best_index = similarities.argmax()
        best_score = similarities[best_index]

        return best_index, best_score

    except ValueError:

        return None, 0
