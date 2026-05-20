import pandas as pd
import joblib

model = joblib.load("modelo_co2.pkl")

scaler = joblib.load("scaler.pkl")

colunas_treino = joblib.load("colunas.pkl")

engine = float(input("Engine Size: "))

cylinders = int(input("Cylinders: "))

transmission = input("Transmission: ")

fueltype = input("Fuel Type: ")

city = float(input("Fuel Consumption City: "))

hwy = float(input("Fuel Consumption Highway: "))

comb = float(input("Fuel Consumption Combined: "))

comb_mpg = float(input("Fuel Consumption MPG: "))


# ========================

novo_carro = pd.DataFrame([{
    "ENGINESIZE": engine,
    "CYLINDERS": cylinders,
    "TRANSMISSION": transmission,
    "FUELTYPE": fueltype,
    "FUELCONSUMPTION_CITY": city,
    "FUELCONSUMPTION_HWY": hwy,
    "FUELCONSUMPTION_COMB": comb,
    "FUELCONSUMPTION_COMB_MPG": comb_mpg
}])

# =========================

novo_carro = pd.get_dummies(novo_carro)

# =========================

novo_carro = novo_carro.reindex(
    columns=colunas_treino,
    fill_value=0
)

novo_carro = scaler.transform(novo_carro)

resultado = model.predict(novo_carro)

print("\nCO2 previsto:")
print(resultado[0])