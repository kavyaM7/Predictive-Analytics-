import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import numpy as np

# Load data
df = pd.read_csv('data.csv', parse_dates=['date'])
df['t'] = np.arange(len(df))

# Train model
X = df[['t']]
y = df['value']
model = LinearRegression()
model.fit(X, y)

# Predict future
future_t = np.arange(len(df), len(df)+3).reshape(-1,1)
future_pred = model.predict(future_t)

# Evaluate
train_pred = model.predict(X)
mae = mean_absolute_error(y, train_pred)
print("MAE:", mae)

# Plot
plt.plot(df['date'], y, label='Actual')
plt.plot(df['date'], train_pred, label='Predicted')
plt.legend()
plt.show()

print("Future Predictions:", future_pred)
