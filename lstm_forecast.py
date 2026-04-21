import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# -------- LOAD DATA --------

data = pd.read_csv("data/Plant_1_Generation_Data.csv")

# Convert DATE_TIME to datetime
data["DATE_TIME"] = pd.to_datetime(data["DATE_TIME"], dayfirst=True)

# Sort by time
data = data.sort_values("DATE_TIME")

# Keep only AC_POWER
solar_data = data[["DATE_TIME", "AC_POWER"]]

print(solar_data.head())

# -------- RESAMPLE TO HOURLY DATA --------

# Set DATE_TIME as index
solar_data.set_index("DATE_TIME", inplace=True)

# Convert 15-min data to hourly average
solar_hourly = solar_data.resample("h").mean()

# Fill missing values with 0
solar_hourly.fillna(0, inplace=True)

print("\nHourly Data Sample:")
print(solar_hourly.head())


# -------- NORMALIZATION --------

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(solar_hourly)

print("\nScaled Data Sample:")
print(scaled_data[:5])

# -------- CREATE LSTM SEQUENCES --------

sequence_length = 24  # use past 24 hours

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)

# -------- TRAIN TEST SPLIT --------

train_size = int(len(X) * 0.8)

X_train = X[:train_size]
y_train = y[:train_size]

X_test = X[train_size:]
y_test = y[train_size:]

print("\nTraining samples:", X_train.shape)
print("Testing samples:", X_test.shape)


# -------- BUILD LSTM MODEL --------

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential()
model.add(LSTM(50, return_sequences=False, input_shape=(24, 1)))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

print("\nTraining Model...")

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)

# -------- MAKE PREDICTIONS --------

predictions = model.predict(X_test)

# Inverse transform (convert back to real power values)
predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test)

# -------- CALCULATE ERROR --------

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
mae = mean_absolute_error(y_test_actual, predictions)

print("\nRMSE:", rmse)
print("MAE:", mae)


# -------- PLOT RESULTS --------

plt.figure()
plt.plot(y_test_actual, label="Actual")
plt.plot(predictions, label="Predicted")
plt.title("LSTM Solar Power Forecast")
plt.xlabel("Time")
plt.ylabel("AC Power")
plt.legend()
plt.show()

# -------- SAVE MODEL --------
model.save("solar_lstm_model")
print("LSTM Model Saved Successfully")