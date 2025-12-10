import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
import streamlit as st

model = load_model(r'C:\Users\aditk\OneDrive\Desktop\code\TNP\Stock Market Prediction\Stock Predictions Model.keras')

st.header('Stock Price Prediction App')
stock = st.text_input('Enter Stock Symbol', 'AAPL')

start = '2015-01-01'
end = '2025-12-10'


data = yf.download(stock, start, end)

st.subheader('Stock Data')
st.write(data)

data_train = pd.DataFrame(data['Close'][0: int(len(data)*0.80)])
data_test = pd.DataFrame(data['Close'][int(len(data)*0.80): int(len(data))])

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0,1))

pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
data_test_scale = scaler.fit_transform(data_test)

st.subheader('Price vs MA50')
ma_50_days = data['Close'].rolling(window=50).mean()
fig1 = plt.figure(figsize=(12,6))
plt.plot(ma_50_days, label='50-Day Moving Average', color='red')
plt.plot(data['Close'], label='Closing Price', color='green')
plt.show()
st.pyplot(fig1)

st.subheader(' Price vs MA50 vs MA100')
ma_100_days = data['Close'].rolling(window=100).mean()
fig2 = plt.figure(figsize=(12,6))
plt.plot(ma_50_days, label='50-Day Moving Average', color='red')
plt.plot(ma_100_days, label='100-Day Moving Average', color='blue')
plt.plot(data['Close'], label='Closing Price', color='green')
plt.show()
st.pyplot(fig2)

st.subheader(' Price vs MA50 vs MA100 vs MA200')
ma_200_days = data['Close'].rolling(window=200).mean()
fig3 = plt.figure(figsize=(12,6))
plt.plot(ma_50_days, label='50-Day Moving Average', color='red')
plt.plot(ma_100_days, label='100-Day Moving Average', color='blue')
plt.plot(ma_200_days, label='200-Day Moving Average', color='black')
plt.plot(data['Close'], label='Closing Price', color='green')
plt.show()
st.pyplot(fig3)


x = []
y = []
for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i, 0])
    y.append(data_test_scale[i, 0])

x, y = np.array(x), np.array(y)

predict = model.predict(x)

scale = 1/scaler.scale_
predict = predict * scale
y = y * scale

st.subheader(' Original vs Predicted ')
fig4 = plt.figure(figsize=(12,6))
plt.plot(predict, label='Original Price', color='red')
plt.plot(y, label='Predicted Price', color='green')
plt.xlabel('Time')
plt.ylabel('Price')
plt.show()
st.pyplot(fig4)


