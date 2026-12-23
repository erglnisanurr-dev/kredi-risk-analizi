"""credit_data.csv dosyasından paylaşılacak veri dosyalarını üretir."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

df = pd.read_csv("credit_data.csv")
df[df.isna().any(axis=1)].to_csv("eksik_degerli_satirlar.csv", index=False)
pd.DataFrame({"eksik_sayisi": df.isna().sum(), "yuzde": (df.isna().mean() * 100).round(2)}).to_csv(
    "eksik_deger_ozeti.csv", index_label="sutun")

X, y = df.drop(columns="Status"), df["Status"].eq("bad").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
num = X.select_dtypes("number").columns.tolist()
cat = X.columns.difference(num).tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
])
prep.fit(X_train)  # yalnızca eğitim verisinden öğrenilir
cols = [c.split("__")[1] for c in prep.get_feature_names_out()]
for name, Xp, yp in [("egitim", X_train, y_train), ("test", X_test, y_test)]:
    out = pd.DataFrame(prep.transform(Xp), columns=cols)
    out["bad"] = yp.values
    assert not out.isna().any().any()
    out.to_csv(f"{name}_islenmis.csv", index=False)
    print(name, out.shape)
