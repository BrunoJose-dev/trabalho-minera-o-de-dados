import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

# ===============================
# CLASSIFICAÇÃO
# ===============================

print("===== CLASSIFICAÇÃO =====")

dados = load_breast_cancer()
X = dados.data
y = dados.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Modelo normal
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
acc_normal = accuracy_score(y_test, pred)

print("Precisão com todos atributos:", round(acc_normal,4))

# Seleção de atributos
selector = SelectKBest(score_func=f_classif, k=10)

X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

modelo.fit(X_train_sel, y_train)

pred2 = modelo.predict(X_test_sel)
acc_sel = accuracy_score(y_test, pred2)

print("Precisão com seleção:", round(acc_sel,4))

print("Atributos mantidos:")
print(selector.get_support(indices=True))


# ===============================
# REGRESSÃO
# ===============================

print("\n===== REGRESSÃO =====")

dados2 = load_diabetes()
X = dados2.data
y = dados2.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Modelo normal
reg = LinearRegression()
reg.fit(X_train, y_train)

pred = reg.predict(X_test)

rmse_normal = np.sqrt(mean_squared_error(y_test, pred))
r2_normal = r2_score(y_test, pred)

print("RMSE normal:", round(rmse_normal,4))
print("R2 normal:", round(r2_normal,4))

# Seleção de atributos
selector2 = SelectKBest(score_func=f_regression, k=5)

X_train_sel = selector2.fit_transform(X_train, y_train)
X_test_sel = selector2.transform(X_test)

reg.fit(X_train_sel, y_train)

pred2 = reg.predict(X_test_sel)

rmse_sel = np.sqrt(mean_squared_error(y_test, pred2))
r2_sel = r2_score(y_test, pred2)

print("RMSE com seleção:", round(rmse_sel,4))
print("R2 com seleção:", round(r2_sel,4))

print("Atributos mantidos:")
print(selector2.get_support(indices=True))