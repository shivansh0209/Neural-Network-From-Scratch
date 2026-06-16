import numpy as np
from .utils import initialize_params
from scipy.special import softmax

def training_two_layer_ann(x_train, y_train, n_hidden, output_size, avf, avfd, learning_rate = 0.1, batch_size = 16, n_epochs = 1000):
    loss = []
    epoch_no = []
    input_size = x_train.shape[1]

    wl1, wl2, b1, b2 = initialize_params(input_size, n_hidden, output_size)
    y_train_ohe = np.zeros((y_train.shape[0], output_size))
    for i in range(y_train.shape[0]):
        y_train_ohe[i][y_train[i]] = 1

    for epoch in range(n_epochs):
        epoch_loss = 0

        for batch in range(0, x_train.shape[0], batch_size):
            x = x_train[batch: batch + batch_size]
            y = y_train_ohe[batch: batch + batch_size]
            actual_batch_size = x.shape[0]

            # Forward pass
            z1 = x @ wl1 + b1
            o1 = avf(z1)

            z2 = o1 @ wl2 + b2
            o2 = softmax(z2, axis=1)

            batch_loss = -np.sum(y * np.log(o2 + 1e-15)) / actual_batch_size
            epoch_loss += batch_loss

            # Backward pass
            dz2 = o2 - y
            dwl2 = o1.T @ dz2 / actual_batch_size
            db2 = np.sum(dz2, axis=0, keepdims=True) / actual_batch_size

            do1 = dz2 @ wl2.T
            dz1 = do1 * avfd(z1)
            dwl1 = x.T @ dz1 / actual_batch_size
            db1 = np.sum(dz1, axis=0, keepdims=True) / actual_batch_size

            # Update weights
            wl2 -= learning_rate * dwl2
            wl1 -= learning_rate * dwl1
            b2 -= learning_rate * db2
            b1 -= learning_rate * db1

        loss.append(epoch_loss)
        epoch_no.append(epoch)

    return wl1, wl2, b1, b2, loss, epoch_no


__all__ = ["training_two_layer_ann"]