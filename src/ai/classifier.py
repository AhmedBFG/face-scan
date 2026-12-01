"""A very small classifier, shared by the learned quality checker (src/ai/quality_learned.py) and
the change-type classifier (src/ai/change_type.py).

    features -> hidden (tanh) -> one score per class; the class with the highest score wins.

Every feature is first brought to mean 0 and spread 1 using the TRAINING data only (a hole size in
mm and a ratio near 1 would otherwise not weigh the same). Sizes are in config.CLASSIFIER. CPU only.

Limit: unlike a rule, the network cannot say WHY it chose a class.
"""

import numpy as np
import torch

import config


class SmallClassifier:
    def __init__(self, classes):
        self.classes = list(classes)

    def _scaled(self, x):
        return torch.as_tensor((np.asarray(x, dtype=float) - self.mean) / self.std, dtype=torch.float32)

    def fit(self, x, labels, seed=None):
        """x: (n, features); labels: n class names. Returns self."""
        cfg = config.CLASSIFIER
        torch.manual_seed(cfg["random_seed"] if seed is None else seed)
        x = np.asarray(x, dtype=float)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std == 0] = 1.0      # a feature that never varied in training must not blow up later
        inputs = self._scaled(x)
        target = torch.as_tensor([self.classes.index(label) for label in labels])
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], cfg["hidden"]), torch.nn.Tanh(),
                                       torch.nn.Linear(cfg["hidden"], len(self.classes)))
        optimiser = torch.optim.Adam(self.net.parameters(), lr=cfg["learning_rate"])
        for _ in range(cfg["epochs"]):                 # a few hundred rows: the whole set at once
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(self.net(inputs), target).backward()
            optimiser.step()
        return self

    def predict(self, x):
        """The class name for every row of x."""
        with torch.no_grad():
            return [self.classes[i] for i in self.net(self._scaled(x)).argmax(dim=1).tolist()]

    def save(self, path):
        """Everything needed to predict again: the classes, the training scaling and the weights (a few KB)."""
        torch.save({"classes": self.classes, "mean": self.mean, "std": self.std, "net": self.net}, path)

    @classmethod
    def load(cls, path):
        # weights_only=False: the file holds numpy arrays and the network object; only load files this
        # project wrote itself (models/ is git-ignored and filled by our own scripts)
        d = torch.load(path, weights_only=False)
        model = cls(d["classes"])
        model.mean, model.std, model.net = d["mean"], d["std"], d["net"]
        return model
