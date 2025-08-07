import numpy as np
import matplotlib.pyplot as plt
import csv

#Read the file

X = []
Y = []

with open("data.csv", "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        X.append(float(row["size"]))
        Y.append(float(row["price"]))

#Convert to numpy arrays and reshape
X = np.array(X).reshape(-1, 1)
Y = np.array(Y).reshape(-1, 1)

#Initialize model parameters 
w = 0.0
b = 0.0

learning_rate = 0.0000001
epochs = 1000


for epoch in range(epochs):
    #1 predict
    y_pred = w * X + b

    #Calculate error
    error = y_pred - Y

    #Compute gradients
    dw = (2 / len(X)) * np.sum(error * X) 
    db = (2 / len(X)) * np.sum(error)

    #Update weights
    w -= learning_rate * dw
    b -= learning_rate * db

    if epoch % 100 == 0:
        loss = np.mean(error ** 2)
        print(f"Epoch {epoch}: Loss={loss:.2f}, w={w:.2f}, b={b:.2f}")


y_final_pred = w * X + b

print(f"w: {w}, b: {b}")

new_example = w * 2750 + b
print(new_example)

plt.figure(figsize=(8, 6))
plt.scatter(X, Y, color='blue', label='Data points')
plt.plot(X, y_final_pred, color='red', label='Learned line')
plt.xlabel('House size (x)')
plt.ylabel('House pricce (y)')
plt.title('Linear regression fit')
plt.legend()
plt.grid(True)
plt.show()