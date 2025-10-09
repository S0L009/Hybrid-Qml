from FeatureExtractor import AlexNetFeatureExtractor, EfficientNetB1FeatureExtractor, MobileNetV3FeatureExtractor
import torch.nn as nn
import pennylane as qml
import torch
import torchinfo
from Utils import device, SEED, setSeed
import numpy as np

setSeed()

class QMLModel(nn.Module):
    def __init__(self, n_qubits):
        super(QMLModel, self).__init__()

        self.n_qubits = n_qubits
        self.n_blocks = 3
        self.dev = qml.device("default.qubit", wires=self.n_qubits, seed=SEED)
        self.weights = nn.Parameter(torch.randn(self.n_blocks, self.n_qubits))

        @qml.qnode(self.dev, interface="torch")
        def circuit(x):
            self.feature_map(x)
            for weight in self.weights:
                self.variational_block(weight)
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.quantum_circuit = circuit   

    def feature_map(self, x):
        for i in range(len(x)):
            qml.RX(x[i], wires=i)
            qml.RZ(x[i], wires=i)
    

    def variational_block(self, weights):
        for i in range(self.n_qubits):
            qml.RY(weights[i], wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])


    def forward(self, x):
        return torch.stack(self.quantum_circuit(x)).to(torch.float32)
    

class QuantumTorchLayer(nn.Module):
    def __init__(self, n_qubits):
        super().__init__()
        self.qml = QMLModel(n_qubits)

    def forward(self, x):
        return self.qml(x)
    

class CNNModule(nn.Module):
    def __init__(self, n_qubits):
        super(CNNModule, self).__init__()
        self.n_qubits = n_qubits

        # self.feature_extractor = AlexNetFeatureExtractor(pretrained=True)
        # self.flatten = nn.Flatten()
        # self.layers = nn.Sequential(
        #     nn.Dropout(0.5),
        #     nn.Linear(4096, 1000),
        #     nn.BatchNorm1d(1000),
        #     nn.ReLU(),
        #     nn.Linear(1000, n_qubits),
        # )

        self.feature_extractor = MobileNetV3FeatureExtractor(pretrained=True)
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1000, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, n_qubits),
            # nn.ReLU(),
        )


        # self.feature_extractor = EfficientNetB1FeatureExtractor(pretrained=True)
        # self.flatten = nn.Flatten()
        # self.layers = nn.Sequential(
        #     nn.Linear(1280, 256),
        #     nn.SiLU(),
        #     nn.BatchNorm1d(256),
        #     nn.Linear(256, n_qubits),
        #     nn.SiLU(),
        # )

    def forward(self, x):
        x = self.feature_extractor.extract_features(x)
        x = self.flatten(x)
        x = self.layers(x)
        return x
    

class FinalLayers(nn.Module):
    def __init__(self, n_qubits, num_classes):
        super(FinalLayers, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_qubits, num_classes),
        )

    def forward(self, x):
        return self.layers(x)


class AlzheimersModel(nn.Module):

    def __init__(self, n_qubits, num_classes):
        super(AlzheimersModel, self).__init__()
        self.n_qubits = n_qubits
        self.cnn_module = CNNModule(n_qubits).to(device)
        self.qml = QuantumTorchLayer(n_qubits)
        self.final_layers = FinalLayers(n_qubits, num_classes).to(device)
        
        self._init_weights(self.cnn_module.layers)
        self._init_weights(self.final_layers.layers)

    def _init_weights(self, layers):
        for m in layers:
            if isinstance(m, nn.Linear):
                # Kaiming initialization for ReLU
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    def forward(self, x):
        x = self.cnn_module(x)
        x = x / x.abs().max() * np.pi
        x = x.to('cpu')
        x = [self.qml(x[i]) for i in range(x.shape[0])]
        x = torch.stack(x).to(device)
        x = self.final_layers(x)
        return x
    

if __name__ == "__main__":
    model = AlzheimersModel(n_qubits=8, num_classes=4)
    torchinfo.summary(model, input_size=(1, 3, 224, 224), device="cpu")  # batch_size=1, RGB image