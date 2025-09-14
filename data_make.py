import numpy as np
import pandas as pd

np.random.seed(0)
N = 5000
slope_angle = np.random.uniform(10, 70, N)            # degrees
rock_size = np.random.uniform(0.1, 3.0, N)            # m
moisture = np.random.uniform(0, 200, N)               # mm rainfall last 72h
vibration = np.random.normal(0, 1, N)                 # sensor vibration
crack_width = np.random.uniform(0, 50, N)             # mm

# Risk scoring (artificial rule for simulation)
score = (
    0.03*(slope_angle-10) +
    0.5*rock_size +
    0.01*moisture +
    0.5*np.maximum(0, crack_width-10) +
    0.8*np.maximum(0, vibration-1)
)
prob = 1 / (1 + np.exp(-(score-3)))  # sigmoid to scale 0..1
label = (prob > 0.5).astype(int)

df = pd.DataFrame({
    'slope_angle': slope_angle,
    'rock_size': rock_size,
    'moisture': moisture,
    'vibration': vibration,
    'crack_width': crack_width,
    'label': label
})

df.to_csv('rockfall_simulated.csv', index=False)
print("✅ Saved rockfall_simulated.csv with", len(df), "rows")
