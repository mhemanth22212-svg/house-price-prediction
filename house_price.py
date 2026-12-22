
from sklearn.linear_model import LinearRegression

# House sizes in square feet
sizes = [[500], [700], [900], [1100], [1300], [1500]]

# House prices in lakhs
prices = [20, 28, 36, 44, 52, 60]

# Create model
model = LinearRegression()

# Train model
model.fit(sizes, prices)

# Predict price for a 1200 sq ft house
new_house = [[1200]]

prediction = model.predict(new_house)

print("House Size:", 1200, "sq ft")
print("Predicted Price:", prediction[0], "Lakhs")
