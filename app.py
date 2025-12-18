from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI()

# 1. Load the Model at Startup
# We load it once here so we don't reload it for every single request (performance)
model = joblib.load('model.pkl')

# Define the expected input format
class House(BaseModel):
    size: float

@app.post("/predict")
def predict_price(house: House):
    # 2. Use the model to make a prediction
    # Reshape is just a math requirement for this specific library
    prediction = model.predict([[house.size]])
    return {"predicted_price": prediction[0]}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)