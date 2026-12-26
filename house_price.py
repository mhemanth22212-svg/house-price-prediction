
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1. Dataset
sizes = np.array([
    [500], [700], [900],
    [1100], [1300], [1500], [1700], [1900]
])

prices = np.array([20, 28, 36, 44, 52, 60, 68, 76])

# 2. Create and train model
model = LinearRegression()
model.fit(sizes, prices)

# 3. Model evaluation
predicted_prices = model.predict(sizes)

mae = mean_absolute_error(prices, predicted_prices)
accuracy = r2_score(prices, predicted_prices)

# 4. Get user input
print("\n🏠 HOUSE PRICE PREDICTION SYSTEM")
print("--------------------------------")

house_size = float(input("Enter house size (sq ft): "))

if house_size <= 0:
    print("Please enter a valid house size.")

else:
    # 5. Predict house price
    new_house = np.array([[house_size]])
    prediction = model.predict(new_house)[0]

    print("\n📊 PREDICTION RESULT")
    print("--------------------------------")
    print(f"House Size       : {house_size:.0f} sq ft")
print(f"Predicted Price  : ₹{prediction:.2f} Lakhs")
    print(f"Mean Absolute Error: {mae:.2f} Lakhs")
    print(f"R² Score         : {accuracy:.2f}")

    # 6. Visualization
    plt.scatter(sizes, prices, label="Actual Prices")
    plt.plot(sizes, predicted_prices,
             label="Prediction Line")

    plt.scatter(house_size, prediction,
                marker="*", s=200,
                label="New Prediction")

    plt.xlabel("House Size (sq ft)")
    plt.ylabel("Price (Lakhs)")
    plt.title("House Price Prediction")
    plt.legend()
    plt.grid(True)
    plt.show()
