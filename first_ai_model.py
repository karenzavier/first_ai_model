import pandas as pd
from sklearn.linear_model import LinearRegression

# 1️⃣ Create a simple dataset
data = {
    "size": [500, 800, 1000, 1200, 1500],   # house sizes
    "price": [150000, 200000, 250000, 300000, 350000]  # prices
}

df = pd.DataFrame(data)

# 2️⃣ Define input (X) and output (y)
X = df[["size"]]
y = df["price"]

# 3️⃣ Create and train the AI model
model = LinearRegression()
model.fit(X, y)

# 4️⃣ Make a prediction
prediction = model.predict([[1100]])
print("Predicted price:", prediction)