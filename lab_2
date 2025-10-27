# ===============================================================
# alt_forgetting_mlp.py
# CS 599 – Foundations of Deep Learning
# Assignment #00010 : Catastrophic Forgetting in MLPs
# ===============================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, losses, optimizers
import matplotlib.pyplot as plt
import time, random

# ===============================================================
# 1. Set global seed for reproducibility
# ===============================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)


# ===============================================================
# 2. Dataset Loader: Permuted-MNIST
# ===============================================================
def create_permuted_mnist(n_tasks=10, seed=SEED):
    """Creates multiple MNIST tasks with random pixel permutations."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
    x_test  = x_test.reshape(-1, 784).astype("float32") / 255.0

    rng = np.random.RandomState(seed)
    tasks = []

    for t in range(n_tasks):
        perm = rng.permutation(784)
        train = (x_train[:, perm], y_train)
        test = (x_test[:, perm], y_test)
        tasks.append((train, test))
    return tasks


# ===============================================================
# 3. Model Builder
# ===============================================================
def make_mlp(input_dim=784, hidden_layers=2, dropout_rate=0.0, regularizer=None):
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim,)))

    for _ in range(hidden_layers):
        model.add(layers.Dense(256, activation="relu", kernel_regularizer=regularizer))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))

    model.add(layers.Dense(10, activation="softmax"))
    return model


# ===============================================================
# 4. Trainer Class for Sequential Tasks
# ===============================================================
class SequentialTrainer:
    def __init__(self, loss_mode="nll", optimizer_type="adam", depth=2, dropout=0.0):
        self.loss_mode = loss_mode.lower()
        self.optimizer_type = optimizer_type.lower()
        self.depth = depth
        self.dropout = dropout
        self._build()

    def _choose_regularizer(self):
        modes = {
            "l1": regularizers.l1(1e-4),
            "l2": regularizers.l2(1e-4),
            "l1+l2": regularizers.l1_l2(1e-4, 1e-4),
            "l1l2": regularizers.l1_l2(1e-4, 1e-4),
        }
        return modes.get(self.loss_mode, None)

    def _choose_optimizer(self):
        opts = {
            "adam": optimizers.Adam(learning_rate=1e-3),
            "sgd": optimizers.SGD(learning_rate=1e-2, momentum=0.9),
            "rmsprop": optimizers.RMSprop(learning_rate=1e-3),
        }
        return opts.get(self.optimizer_type, optimizers.Adam(learning_rate=1e-3))

    def _build(self):
        reg = self._choose_regularizer()
        opt = self._choose_optimizer()
        self.model = make_mlp(hidden_layers=self.depth, dropout_rate=self.dropout, regularizer=reg)
        self.model.compile(optimizer=opt, loss=losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])

    def train(self, tasks):
        """Train sequentially on multiple tasks."""
        num_tasks = len(tasks)
        results = np.zeros((num_tasks, num_tasks))

        for i, (train_data, _) in enumerate(tasks):
            print(f"\n--- Training on Task {i+1}/{num_tasks} ---")
            xtr, ytr = train_data
            epochs = 50 if i == 0 else 20
            self.model.fit(xtr, ytr, batch_size=128, epochs=epochs, verbose=0)

            for j in range(i + 1):
                xval, yval = tasks[j][1]
                _, acc = self.model.evaluate(xval, yval, verbose=0)
                results[i, j] = acc

            print("Accuracies so far:", results[i, :i+1])
        return results


# ===============================================================
# 5. Metrics
# ===============================================================
def calculate_acc_bwt(R):
    T = R.shape[0]
    ACC = np.mean(R[-1, :])
    BWT = np.mean(R[-1, :-1] - np.diag(R)[:-1])
    return ACC, BWT


# ===============================================================
# 6. Visualization
# ===============================================================
def show_matrix(R, title="Task Accuracy Matrix"):
    plt.figure(figsize=(6,5))
    plt.imshow(R, cmap="viridis", origin="upper")
    plt.colorbar(label="Accuracy")
    plt.xlabel("Test Task")
    plt.ylabel("Train Task")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# ===============================================================
# 7. Experiment Runner
# ===============================================================
def run_all_experiments():
    tasks = create_permuted_mnist()
    configs = [
        (2, 0.0, "nll", "adam"),
        (3, 0.5, "l1", "adam"),
        (4, 0.0, "l2", "sgd"),
        (3, 0.3, "l1+l2", "rmsprop")
    ]

    results_summary = []

    for depth, dropout, loss_type, opt in configs:
        print(f"\n\n### Experiment: depth={depth}, dropout={dropout}, loss={loss_type}, opt={opt} ###")
        start_time = time.time()
        trainer = SequentialTrainer(loss_mode=loss_type, optimizer_type=opt, depth=depth, dropout=dropout)
        R = trainer.train(tasks)
        ACC, BWT = calculate_acc_bwt(R)
        elapsed = (time.time() - start_time) / 60

        print(f"ACC={ACC:.4f} | BWT={BWT:.4f} | Time={elapsed:.2f} min")
        show_matrix(R, title=f"Depth={depth}, Loss={loss_type}, Opt={opt}")
        results_summary.append([depth, dropout, loss_type, opt, ACC, BWT])

    print("\n=== Summary (Depth, Dropout, Loss, Opt, ACC, BWT) ===")
    for row in results_summary:
        print(row)


# ===============================================================
# 8. Entry Point
# ===============================================================
if __name__ == "__main__":
    run_all_experiments()
