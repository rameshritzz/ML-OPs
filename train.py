import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 1. Dummy Data (House Size vs Price)
# In real life, you would pull this from a database or S3
data = {'size': [500, 1000, 1500, 2000, 2500],
        'price': [50, 100, 150, 200, 250]}
df = pd.DataFrame(data)

# 2. Train the Model
X = df[['size']]
y = df['price']
model = LinearRegression()
model.fit(X, y)

# 3. Save the Artifact
# This .pkl file is your "Build Artifact" (equivalent to a .jar or binary)
joblib.dump(model, 'model.pkl')
print("Model trained and saved to model.pkl")