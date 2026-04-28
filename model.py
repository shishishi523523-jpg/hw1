import numpy as np

class Layer:
    def forward(self, x): raise NotImplementedError
    def backward(self, dout): raise NotImplementedError

class Linear(Layer):
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros((1, out_features))
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b

    def backward(self, dout):
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0, keepdims=True)
        dx = np.dot(dout, self.W.T)
        return dx

class ReLU(Layer):
    def forward(self, x):
        self.x = x
        return np.maximum(0, x)
    def backward(self, dout):
        dx = dout.copy()
        dx[self.x <= 0] = 0
        return dx

class Sigmoid(Layer):
    def forward(self, x):
        x = np.clip(x, -500, 500)
        self.out = 1.0 / (1.0 + np.exp(-x))
        return self.out
    def backward(self, dout):
        return dout * self.out * (1.0 - self.out)

class Tanh(Layer):
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out
    def backward(self, dout):
        return dout * (1.0 - self.out ** 2)

class CrossEntropyLoss:
    def forward(self, logits, y):
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted_logits)
        self.probs = exps / np.sum(exps, axis=1, keepdims=True)
        self.y = y
        
        # 交叉熵 Loss
        m = y.shape[0]
        log_likelihood = -np.log(self.probs[range(m), y] + 1e-9)
        return np.sum(log_likelihood) / m

    def backward(self):
        m = self.y.shape[0]
        dx = self.probs.copy()
        dx[range(m), self.y] -= 1
        dx = dx / m
        return dx

class SGD:
    def __init__(self, layers, lr=0.01, weight_decay=0.0):
        self.layers = layers
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self):
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.W -= self.lr * (layer.dW + self.weight_decay * layer.W)
                layer.b -= self.lr * layer.db

class MLP:
    def __init__(self, input_dim, hidden_dim, num_classes, activation='relu'):
        """三层网络"""
        self.layers =[
            Linear(input_dim, hidden_dim)
        ]
        
        if activation == 'relu': self.layers.append(ReLU())
        elif activation == 'sigmoid': self.layers.append(Sigmoid())
        elif activation == 'tanh': self.layers.append(Tanh())
        
        self.layers.append(Linear(hidden_dim, num_classes))

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
            
    def get_weights(self):
        return[layer.W.copy() if isinstance(layer, Linear) else None for layer in self.layers]
        
    def load_weights(self, weights):
        for layer, w in zip(self.layers, weights):
            if isinstance(layer, Linear) and w is not None:
                layer.W = w.copy()