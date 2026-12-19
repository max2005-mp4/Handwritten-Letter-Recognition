import neural_network as nn
import numpy as np
import matplotlib.pyplot as plt


weights=np.load("data/updated_weights.npz")
data=np.load("data/emnist_lowercase_test_final.npz")
W_list=[weights["W1"],
        weights["W2"],
        weights["W3"]]
b_list=[weights["b1"],
        weights["b2"],
        weights["b3"]]

X_test=data["X_test"]
Y_test=data["Y_test"]
images=data["images"]
labels=data["labels"]
output=nn.neural_network(X_test,W_list,b_list)[0]
while True:
    try:
        print("What would you like to do?")
        print("Press 1 for accuracy evaluation, 2 for testing random image, 3 for showing Confusion Matrix, 4 for exiting")
        choice = int(input(": "))
        if choice != 1 and choice != 2 and choice != 3 and choice!=4:
            raise ValueError
        elif choice==4:
            break
    except ValueError:
        print("Invalid input. Please try again...")
        continue

    if choice==1:
        accuracy = nn.accuracy(output, Y_test)
        print(f"\nThis model reached an accuracy of {accuracy*100:.2f}%\n")

    elif choice==2:
        a=np.random.randint(0,Y_test.shape[1])
        prediction=nn.neural_network(X_test[:,a:a+1], W_list,b_list)[0]
        index_max=np.argmax(prediction)
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        true_label = alphabet[labels[a]]
        predicted_label = alphabet[index_max]

        if index_max == labels[a]:
            phrase = "Correct prediction"
        else:
            phrase = "Incorrect prediction"

        plt.figure()
        plt.imshow(images[a], cmap="gray")
        plt.title(f"True label: {true_label} - Predicted: {predicted_label}\n{phrase}")
        plt.axis("off")
        plt.show()

    elif choice==3:
        Matrix,Norm_matrix=nn.confusion_matrix(output,Y_test)
        plt.figure(figsize=(10, 8))
        plt.imshow(Norm_matrix, cmap="Greens",vmin=0,vmax=1)
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title("Normalized Confusion Matrix - EMNIST Lowercase")
        plt.xticks(np.arange(26), list("abcdefghijklmnopqrstuvwxyz"))
        plt.yticks(np.arange(26), list("abcdefghijklmnopqrstuvwxyz"))
        plt.colorbar(label="Normalized frequency")
        for i in range(Norm_matrix.shape[0]):
            for j in range(Norm_matrix.shape[1]):
                if Norm_matrix[i][j]>=0.01:
                    plt.text(j, i, Norm_matrix[i, j], ha="center", va="center",fontsize=8)
        plt.tight_layout()
        plt.show()
