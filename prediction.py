import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import pandas as pd
loan=pd.read_csv("C:/Users/use/Desktop/filesss/newloan.csv")
x=loan.drop(columns="default")
y=loan["default"]
pipeline=Pipeline([
    ('random',RandomForestClassifier(random_state=42,class_weight="balanced",max_depth=3,min_samples_leaf=9
                                     ,min_samples_split=3)),
])
pipeline.fit(x,y)
joblib.dump(pipeline,"model.pkl")
print("model is ready")