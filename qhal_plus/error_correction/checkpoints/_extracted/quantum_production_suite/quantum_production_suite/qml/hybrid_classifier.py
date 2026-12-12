import pennylane as qml
import torch
import torch.nn as nn

class OptimizedHybridNN(nn.Module):
    def __init__(self, n_qubits: int = 4, n_layers: int = 4):
        super(OptimizedHybridNN, self).__init__()
        self.dev = qml.device("default.qubit", wires=n_qubits)
        
        @qml.qnode(self.dev, interface="torch")
        def quantum_circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation='Y')
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        self.fc_out = nn.Linear(n_qubits, 1)

    def forward(self, x):
        x = self.q_layer(x)
        return torch.sigmoid(self.fc_out(x))
