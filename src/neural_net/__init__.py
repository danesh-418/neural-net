import numpy as np

random = lambda size, amount=1.0: np.random.uniform(-amount, amount, size=size)

class NeuralStep:
    """A "step" in a neural network. Only used internally."""
    def __init__(self, in_size, out_size):
        """Initialize step with random weights and biases."""
        self.in_size = in_size
        self.out_size = out_size
        self.weights = random((in_size, out_size))
        self.biases = random(out_size)
        self.tw_w = np.zeros_like(self.weights)
        self.tw_b = np.zeros_like(self.biases)
    @staticmethod
    def _predict(inputs, weights, biases):
        """Predicts a value."""
        weighted_inputs = np.dot(inputs, weights)
        biased_inputs = weighted_inputs + biases
        return np.tanh(biased_inputs)
    def randomize(self, amount):
        """Adds a small random "tweak" to the model."""
        self.tw_w = random(self.weights.shape, amount)
        self.tw_b = random(self.biases.shape, amount)
    def predict(self, inputs):
        """Predicts a value using the random change."""
        return self._predict(inputs, self.weights+self.tw_w, self.biases+self.tw_b)
    def reward(self, reward_val):
        """Rewards the model."""
        #calculate reward
        self.tw_w *= reward_val
        self.tw_b *= reward_val
        #apply changes
        self.weights += self.tw_w
        self.biases += self.tw_b
        #reset to protect
        self.tw_w[:] = 0
        self.tw_b[:] = 0

class NeuralNet:
    def __init__(self, layer_sizes):
        self.steps = [
            NeuralStep(*layer_sizes[i:i+2])
            for i in range(len(layer_sizes) - 1)
        ]
    def randomize(self, amount):
        """Adds a random "tweak"."""
        for step in self.steps:
            step.randomize(amount)
    def predict(self, inputs):
        """Predicts one datapoint"""
        data = inputs
        for step in self.steps:
            data = step.predict(data)
        return data
    def reward(self, reward_val):
        """Rewards the model"""
        for step in self.steps:
            step.reward(reward_val)
