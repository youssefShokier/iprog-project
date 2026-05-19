import pandas as pd

from surprise import Dataset
from surprise import Reader
from surprise import SVD

from surprise.model_selection import train_test_split
from surprise.accuracy import rmse, mae
from sklearn.metrics import precision_score, recall_score, f1_score

# تحميل البيانات
ratings = pd.read_csv("ratings.csv")

# تجهيز البيانات
reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)

# تقسيم البيانات
trainset, testset = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)

# إنشاء الموديل
model = SVD()

# التدريب
model.fit(trainset)

# التنبؤ
predictions = model.test(testset)

# التقييم
print("RMSE:")
rmse(predictions)

print("MAE:")
mae(predictions)

# Precision / Recall / F1 for like/dislike classification
threshold = 4.0

y_true = [1 if true_r >= threshold else 0 for (_, _, true_r) in testset]
y_pred = [1 if pred.est >= threshold else 0 for pred in predictions]

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1-Score: {f1:.3f}")

# مثال توقع
user_id = 1
movie_id = 10

pred = model.predict(user_id, movie_id)

print(f"Predicted Rating: {pred.est}")