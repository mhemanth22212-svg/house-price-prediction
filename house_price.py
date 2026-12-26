
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# --------------------------------
# 1. DATASET
# --------------------------------

sizes = np.array([
    [500], [700], [900], [1100],
    [1300], [1500], [1700], [1900]
])

prices = np.array([20, 28, 36, 44, 52, 60, 68, 76])

# --------------------------------
# 2. SPLIT DATASET
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    sizes, prices, test_size=0.25, random_state=42
)

# --------------------------------
# 3. TRAIN MODEL
# --------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# --------------------------------
# 4. MODEL EVALUATION
# --------------------------------

test_predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_predictions)

# --------------------------------
# 5. USER INPUT
# --------------------------------

print("\n================================")
print("     HOUSE PRICE PREDICTION")
print("================================")

try:
    house_size = float(input("Enter house size (sq ft): "))

    if house_size <= 0:
        print("Error: Enter a positive house size.")

    else:
        # --------------------------------
        # 6. PREDICTION
        # --------------------------------

        new_house = np.array([[house_size]])
        prediction = model.predict(new_house)[0]

        print("\n========== RESULTS ==========")
        print(f"House Size       : {house_size:.0f} sq ft")
        print(f"Predicted Price  : ₹{prediction:.2f} Lakhs")

        print("\n====== MODEL PERFORMANCE ======")
        print(f"MAE              : {mae:.2f} Lakhs")
        print(f"MSE              : {mse:.2f}")
        print(f"RMSE             : {rmse:.2f} Lakhs")
        print(f"R2 Score         : {r2:.2f}")

        # --------------------------------
        # 7. VISUALIZATION
        # --------------------------------

        plt.figure(figsize=(9, 6))

        plt.scatter(
            sizes, prices,
            color="blue",
            label="Actual Prices",
            s=70
        )

        # Prediction line
        line_sizes = np.linspace(
            sizes.min(), sizes.max(), 100
        ).reshape(-1, 1)

        line_prices = model.predict(line_sizes)

        plt.plot(
            line_sizes, line_prices,
            color="red",
            linewidth=2,
            label="Regression Line"
        )

        # New prediction
        plt.scatter(
            house_size, prediction,
            color="green",
            marker="*",
            s=250,
            label="New Prediction"
        )

        plt.xlabel("House Size (sq ft)")
        plt.ylabel("House Price (Lakhs)")
        plt.title("House Price Prediction System")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

except ValueError:
    print("Invalid input! Please enter a numeric value.")
