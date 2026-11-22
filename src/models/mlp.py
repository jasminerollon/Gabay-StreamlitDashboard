from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def mlp(hidden=(128, 64, 32), alpha=1e-4, lr=1e-3, max_iter=30):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=lr,
                                       max_iter=max_iter, random_state=0))