import numpy as np
import os
from sklearn.model_selection import train_test_split
from torchvision.datasets import EMNIST

root = "./data"

for train in [True, False]:

    name = "train" if train else "test"

    dataset = EMNIST(
        root=root,
        split="byclass",
        train=train,
        download=True
    )

    mask = (dataset.targets >= 36) & (dataset.targets <= 61)

    images = dataset.data[mask].numpy()

    images = images.transpose(0, 2, 1)

    labels = (dataset.targets[mask] - 36).numpy()

    np.savez_compressed(
        os.path.join(root, f"emnist_lowercase_{name}.npz"),
        images=images,
        labels=labels
    )

    del dataset, images, labels, mask

data = np.load("data/emnist_lowercase_train.npz")

###Preparation dataset_prepared.npz
images = data["images"] 
labels = data["labels"]
images_array = images.reshape(images.shape[0], 784).T / 255.0
Y = np.zeros((26, len(labels)))
for i in range(len(labels)):
    Y[labels[i]][i]=1
Y = Y.astype(np.float32)
images_array = images_array.astype(np.float32)
X_train, X_val, Y_train, Y_val = train_test_split(
    images_array.T,
    Y.T,
    test_size=0.1,
    random_state=42,
    stratify=np.argmax(Y, axis=0)
)

X_train = X_train.T
Y_train = Y_train.T

X_val = X_val.T
Y_val = Y_val.T
np.savez_compressed(
    "data/dataset_prepared.npz",
    X_train=X_train,
    Y_train=Y_train,
    X_val=X_val,
    Y_val=Y_val
)

###Preparation dataset_lowercase_test_final.npz
data=np.load("data/emnist_lowercase_test.npz")

images=data["images"]
labels=data["labels"]
images_array = images.reshape(27059, 784).T / 255

Y = np.zeros((26, len(labels)))
for i in range(len(labels)):
    Y[labels[i]][i]=1
Y = Y.astype(np.float32)
images_array = images_array.astype(np.float32)
X_test=images_array
Y_test=Y
np.savez("data/emnist_lowercase_test_final.npz", X_test=X_test, Y_test=Y_test, images=images, labels=labels)
