import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. 데이터 불러오기
DATA_PATH = "data/hotel_bookings.csv"

data = pd.read_csv(DATA_PATH)

print("데이터 크기:", data.shape)
print("\n===== 데이터 변수 목록 =====")
print(data.columns.tolist())

# 2. 사용할 변수 선정
features = [
    "hotel",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "lead_time",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "customer_type",
    "is_repeated_guest"
]
target = "adr"

data = data[features + [target]].copy()

data[target] = pd.to_numeric(data[target], errors="coerce")
data = data.dropna(subset=[target])
data = data[data[target] > 0]

# ADR 상위 1% 이상치 확인 및 제거 실험
adr_limit = data["adr"].quantile(0.99)

data = data[data["adr"] <= adr_limit].copy()

print("\n===== 이상치 처리 결과 =====")
print("ADR 상위 1% 기준:", adr_limit)
print("이상치 처리 후 데이터 크기:", data.shape)

# 기존 데이터 분석
print("\n===== ADR 데이터 분석 =====")
print(data["adr"].describe())

print("\n===== ADR 주요 분위수 =====")
print(data["adr"].quantile([0.5, 0.75, 0.90, 0.95, 0.99]))

# 3. 입력 데이터와 정답 데이터 분리
X = data[features]
y = data[target]

numeric_features = [
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "lead_time",
    "is_repeated_guest"
]

categorical_features = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "customer_type"
]


# 4. 데이터 전처리
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 5. 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# 6. 머신러닝 모델 비교

models = {
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
}


# Random Forest 전용 GridSearchCV 설정
random_forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

random_forest_param_grid = {
    "regressor__n_estimators": [100, 200],
    "regressor__max_depth": [10],
    "regressor__min_samples_split": [2, 5]
}

kf = KFold(n_splits=3, shuffle=True, random_state=42)

random_forest_search = GridSearchCV(
    estimator=random_forest_pipeline,
    param_grid=random_forest_param_grid,
    cv=kf,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

print("\n===== Random Forest 하이퍼파라미터 튜닝 시작 =====")
random_forest_search.fit(X_train, y_train)

print("최적 파라미터:", random_forest_search.best_params_)
print("최적 교차검증 RMSE:", round(-random_forest_search.best_score_, 2))

# 7. 모델 학습 및 성능 비교
results = {
    "Random Forest": {
        "model": random_forest_search.best_estimator_,
        "cv_model": random_forest_search
    }
}

print("\n===== 모델 성능 비교 시작 =====")

for name, regressor in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    pipeline.fit(X_train, y_train)
    results[name] = {"model": pipeline}

for name in results:
    pipeline = results[name]["model"]
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results[name].update({
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n[{name}]")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R²:", round(r2, 4))


# 8. 가장 성능이 좋은 모델 선택
best_name = max(results, key=lambda name: results[name]["R2"])
model = results[best_name]["model"]

print("\n===== 최종 모델 선택 =====")
print("선택된 모델:", best_name)





# 9. 최종 모델 평가 결과 출력
best_result = results[best_name]

print("\n===== 최종 모델 평가 결과 =====")
print("선택된 모델:", best_name)
print("MAE:", round(best_result["MAE"], 2))
print("RMSE:", round(best_result["RMSE"], 2))
print("R²:", round(best_result["R2"], 4))

# 모델 저장
os.makedirs("models", exist_ok=True)

model_data = {
    "model": model,
    "reference_average_price": float(y_train.mean())
}

joblib.dump(model_data, "models/hotel_price_model.pkl")

print("\n모델 저장 완료!")
print("저장 위치: models/hotel_price_model.pkl")