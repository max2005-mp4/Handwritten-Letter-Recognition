import neural_network as nn
import numpy as np
import matplotlib.pyplot as plt


eta = 0.1
epoche = 20
batch_size = 100


try:
    pesi=np.load("data/pesi_aggiornati.npz")
    scelta=input("Rilevata matrice dei pesi: si desidera caricarla? [y/n]: ")
    if scelta=="y":
        W_list=[pesi["W1"],
                pesi["W2"],
                pesi["W3"]]
        b_list=[pesi["b1"],
                pesi["b2"],
                pesi["b3"]]
        try:    
            previous_accuracy=pesi["Previous_accuracy"]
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

def Training(X_train, Y_train, X_val, Y_val, W_list, b_list, eta, epoche, batch_size, previous_accuracy):

    cost_list = []
    cost_val_list = []
    accuracy_list = []
    accuracy_val_list = []

    for epoca in range(epoche):

        indici = np.random.permutation(X_train.shape[1])

        for start in range(0, X_train.shape[1], batch_size):

            batch_indici = indici[start:start+batch_size]

            X_batch = X_train[:, batch_indici]
            Y_batch = Y_train[:, batch_indici]

            W_list, b_list = nn.backpropagation(X_batch, W_list, b_list, eta, Y_batch)

        output_train = nn.neural_network(X_train, W_list, b_list)[0]

        costo_train = nn.cost_function(output_train, Y_train)
        acc_train = nn.accuracy(output_train, Y_train)

        output_val = nn.neural_network(X_val, W_list, b_list)[0]

        costo_val = nn.cost_function(output_val, Y_val)
        acc_val = nn.accuracy(output_val, Y_val)

        cost_list.append(costo_train)
        cost_val_list.append(costo_val)

        accuracy_list.append(acc_train)
        accuracy_val_list.append(acc_val)

        print(
            f"Epoca {epoca+1}/{epoche} - "
            f"Training loss: {costo_train:.4f} - "
            f"Validation loss: {costo_val:.4f} - "
            f"Training accuracy: {acc_train:.4f} - "
            f"Validation accuracy: {acc_val:.4f}")

        if accuracy_val_list[-1]>previous_accuracy:
            np.savez("data/pesi_aggiornati.npz",W1=W_list[0],W2=W_list[1], W3=W_list[2],
                                                b1=b_list[0],b2=b_list[1],b3=b_list[2],
                                                Previous_accuracy=accuracy_val_list[-1])
            previous_accuracy=accuracy_val_list[-1]
    return cost_list, cost_val_list, accuracy_list, accuracy_val_list

risultati = Training(X_train,Y_train,X_val,Y_val,W_list,b_list,eta,epoche,batch_size, previous_accuracy)
cost_list = risultati[0]
cost_val_list = risultati[1]
accuracy_list = risultati[2]
accuracy_val_list = risultati[3]

i = np.arange(epoche)
plt.figure()
plt.plot(i,cost_list,label="Training")
plt.plot(i,cost_val_list,label="Validation")
plt.xlabel("Epoche")
plt.ylabel("Costo")
plt.legend()
plt.show()

plt.figure()
plt.plot(i,accuracy_list,label="Training")
plt.plot(i,accuracy_val_list,label="Validation")
plt.xlabel("Epoche")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
