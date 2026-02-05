import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

DATA_PATH = "data/process_fault_data.npz"
PLOTS_PATH = "results/plots/"
METRICS_PATH = "results/metrics/"


def load_data(path):
    data = np.load(path, allow_pickle=True)
    return dict(data)


def run_fault_detection(data_dict):

    # Normal & Fault 1 dataset
    X_normal = data_dict['00'][:, :52]
    X_faulty = data_dict['01'][:, :52]

    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)
    X_faulty_scaled = scaler.transform(X_faulty)

    # PCA Model
    pca = PCA(n_components=0.90)
    pca.fit(X_normal_scaled)

    # T² Statistic
    T2 = np.sum(
        (pca.transform(X_faulty_scaled) /
         np.sqrt(pca.explained_variance_))**2,
        axis=1
    )

    # Q Statistic (SPE)
    reconstruction = pca.inverse_transform(
        pca.transform(X_faulty_scaled)
    )

    Q = np.sum(
        (X_faulty_scaled - reconstruction)**2,
        axis=1
    )

    return T2, Q


def detect_fault(T2, Q):

    T2_thresh = np.percentile(T2, 95)
    Q_thresh = np.percentile(Q, 95)

    fault_index = None

    for i in range(len(Q)):
        if Q[i] > Q_thresh or T2[i] > T2_thresh:
            fault_index = i
            break

    return fault_index, T2_thresh, Q_thresh


def save_metrics(index):

    os.makedirs(METRICS_PATH, exist_ok=True)

    with open(METRICS_PATH + "fault_detection_metrics.txt", "w") as f:
        f.write(f"Fault detected at sample index: {index}")


def plot_statistics(T2, Q, T2_thresh, Q_thresh):

    os.makedirs(PLOTS_PATH, exist_ok=True)

    # Q plot
    plt.figure(figsize=(10,5))
    plt.plot(Q)
    plt.axhline(Q_thresh, linestyle="--")
    plt.title("Q Statistic Monitoring")
    plt.savefig(PLOTS_PATH + "Q_statistic_plot.png")
    plt.close()

    # T² plot
    plt.figure(figsize=(10,5))
    plt.plot(T2)
    plt.axhline(T2_thresh, linestyle="--")
    plt.title("T2 Statistic Monitoring")
    plt.savefig(PLOTS_PATH + "T2_statistic_plot.png")
    plt.close()


if __name__ == "__main__":

    data_dict = load_data(DATA_PATH)

    T2, Q = run_fault_detection(data_dict)

    fault_index, T2_thresh, Q_thresh = detect_fault(T2, Q)

    print("Fault detected at index:", fault_index)

    save_metrics(fault_index)
    plot_statistics(T2, Q, T2_thresh, Q_thresh)
