import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# تحميل البيانات
movies = pd.read_csv("movies.csv")

# تنظيف الـ genres
movies["genres"] = movies["genres"].str.replace("|", " ")

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["genres"])

# حساب التشابه
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# إنشاء index للأفلام
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()


def get_content_recommendations(title, top_n=10):

    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:top_n+1]

    movie_indices = [i[0] for i in sim_scores]

    return movies[["title", "genres"]].iloc[movie_indices]


# اختبار
print(get_content_recommendations("Toy Story (1995)"))