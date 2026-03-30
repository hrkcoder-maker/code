import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten
from tensorflow.keras.utils import to_categorical

# Load dataset
data = pd.read_csv("stainless.csv")

# Encode
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# Split
X = data.iloc[:, :-1].values
y = data.iloc[:, -1]

# Convert target
y = pd.cut(y, bins=3, labels=[0,1,2])
y = to_categorical(y)

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for CNN
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Build CNN
model = Sequential()
model.add(Conv1D(32, kernel_size=2, activation='relu', input_shape=(X.shape[1],1)))
model.add(Flatten())
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='softmax'))

# Compile
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=20, batch_size=16)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("CNN Accuracy:", acc)