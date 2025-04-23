import matplotlib.pyplot as plt

def plot_metric_curve(metrics, title, save_path=None, highlight_idx=None):
    plt.figure()
    plt.plot(metrics, marker='o', label='Métrica')
    if highlight_idx is not None:
        plt.axvline(x=highlight_idx, color='g', linestyle='--', label='Máximo enfoque')
        plt.scatter([highlight_idx], [metrics[highlight_idx]], color='red', zorder=5, label='Pico enfoque')
    plt.title(title)
    plt.xlabel('Frame')
    plt.ylabel('Métrica de enfoque')
    plt.grid()
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    plt.show()
