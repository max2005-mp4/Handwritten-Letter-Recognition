import neural_network as nn
import numpy as np
import matplotlib.pyplot as plt

# Training parameters
learning_rate = 0.1
epochs = 20
batch_size = 100


try:
    weights=np.load("data/updated_weights.npz")
    choice=input("Weights matrix already existing: do you want to load it? [y/n]: ")
    if choice=="y":
        W_list=[weights["W1"],
                weights["W2"],
                weights["W3"]]
        b_list=[weights["b1"],
                weights["b2"],
                weights["b3"]]
        try:    
            previous_accuracy=weights["Previous_accuracy"]
        except KeyError:
            previous_accuracy = 0
    else:
        raise FileNotFoundError
    
except FileNotFoundError:
    W1 = np.random.randn(128, 784).astype(np.float32) * np.sqrt(2/(784+128))
    W2 = np.random.randn(64, 128).astype(np.float32) * np.sqrt(2/(128+64))
    W3 = np.random.randn(26, 64).astype(np.float32) * np.sqrt(2/(26+64))
    W_list = [W1, W2, W3]

    b1 = np.zeros((128, 1), dtype=np.float32)
    b2 = np.zeros((64, 1), dtype=np.float32)
    b3 = np.zeros((26, 1), dtype=np.float32)
    b_list = [b1, b2, b3]
    
    previous_accuracy=0


data = np.load("data/dataset_prepared.npz")
X_train = data["X_train"]
Y_train = data["Y_train"]
X_val = data["X_val"]
Y_val = data["Y_val"]

def train(X_train, Y_train, X_val, Y_val, W_list, b_list, learning_rate, epochs, batch_size, previous_accuracy):

    cost_list = []
    cost_val_list = []
    accuracy_list = []
    accuracy_val_list = []

    for epoch in range(epochs):

        # Shuffling images
        indices = np.random.permutation(X_train.shape[1])

        # Mini-batch splitting
        for start in range(0, X_train.shape[1], batch_size):

            batch_indices = indices[start:start+batch_size]

            X_batch = X_train[:, batch_indices]
            Y_batch = Y_train[:, batch_indices]

            W_list, b_list = nn.backpropagation(X_batch, W_list, b_list, learning_rate, Y_batch)

        # Training evaluation
        output_train = nn.neural_network(X_train, W_list, b_list)[0]

        train_loss = nn.cost_function(output_train, Y_train)
        train_acc = nn.accuracy(output_train, Y_train)

        # Validation evaluation
        output_val = nn.neural_network(X_val, W_list, b_list)[0]

        val_loss = nn.cost_function(output_val, Y_val)
        val_acc = nn.accuracy(output_val, Y_val)

        cost_list.append(train_loss)
        cost_val_list.append(val_loss)

        accuracy_list.append(train_acc)
        accuracy_val_list.append(val_acc)

        print(
            f"Epoch {epoch+1}/{epochs} - "
            f"Training loss: {train_loss:.4f} - "
            f"Validation loss: {val_loss:.4f} - "
            f"Training accuracy: {train_acc:.4f} - "
            f"Validation accuracy: {val_acc:.4f}")

        if accuracy_val_list[-1]>previous_accuracy:
            np.savez("data/updated_weights.npz",W1=W_list[0],W2=W_list[1], W3=W_list[2],
                                                b1=b_list[0],b2=b_list[1],b3=b_list[2],
                                                Previous_accuracy=accuracy_val_list[-1])
            previous_accuracy=accuracy_val_list[-1]
    return cost_list, cost_val_list, accuracy_list, accuracy_val_list

results = train(X_train,Y_train,X_val,Y_val,W_list,b_list,learning_rate,epochs,batch_size, previous_accuracy)
cost_list = results[0]
cost_val_list = results[1]
accuracy_list = results[2]
accuracy_val_list = results[3]

i = np.arange(epochs)
plt.figure()
plt.plot(i,cost_list,label="Training")
plt.plot(i,cost_val_list,label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.figure()
plt.plot(i,accuracy_list,label="Training")
plt.plot(i,accuracy_val_list,label="Validation")
plt.xlabel("epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
