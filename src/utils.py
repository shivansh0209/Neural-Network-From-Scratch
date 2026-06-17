import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def initialize_params(input_size, n_hidden, output_size):
    std1 = np.sqrt(2.0 / (input_size + n_hidden))
    std2 = np.sqrt(2.0 / (n_hidden + output_size))

    rng = np.random.default_rng()

    w1 = rng.normal(0.0, std1, size=(input_size, n_hidden))
    w2 = rng.normal(0.0, std2, size=(n_hidden, output_size))

    b1 = np.zeros((1, n_hidden))
    b2 = np.zeros((1, output_size))
    return w1, w2, b1, b2


def forward_pass(x, wl1, wl2, b1, b2, avf):
    z1 = x @ wl1 + b1
    o1 = avf(z1)

    z2 = o1 @ wl2 + b2
    o2 = softmax(z2, axis=1)

    # Calculate accuracy
    y_pred = np.argmax(o2, axis=1)
    return y_pred

def evaluate_accuracy(x, wl1, wl2, b1, b2, avf, y_true):
    y_pred = forward_pass(x, wl1, wl2, b1, b2, avf)
    accuracy = np.mean(y_pred == y_true)

    return accuracy

def plot_and_evaluate(x_test, wl1, wl2, b1, b2, relu, y_test, loss, epoch_no):
    # Plotting the training loss over epochs
    plt.figure(figsize=(10, 5))
    plt.plot(epoch_no, loss, color='red')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid()
    plt.show()

    print(evaluate_accuracy(x_test, wl1, wl2, b1, b2, relu, y_test))


def plot_confusion_matrix(x_test, wl1, wl2, b1, b2, relu, y_true):
    y_pred = forward_pass(x_test, wl1, wl2, b1, b2, relu)
    fig, ax = plt.subplots(figsize=(6, 5))

    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap="Blues")

    ax.set_title("Confusion Matrix", fontsize=14)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    classes = np.unique(y_true)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))

    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    plt.colorbar(im)

    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=12,
                fontweight="bold"
            )

    plt.tight_layout()
    plt.show()

__all__ = ["initialize_params", "plot_and_evaluate", "plot_confusion_matrix"]