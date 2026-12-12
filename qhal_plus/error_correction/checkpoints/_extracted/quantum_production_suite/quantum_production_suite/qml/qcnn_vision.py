import pennylane as qml
import torch
import torch.nn as nn

class MNIST_QCNN(nn.Module):
    def __init__(self):
        super(MNIST_QCNN, self).__init__()
        self.n_qubits = 4
        self.dev = qml.device('default.qubit', wires=self.n_qubits)

        @qml.qnode(self.dev, interface="torch")
        def qcnn_circuit(inputs, conv_w1, pool_w1, conv_w2):
            qml.AmplitudeEmbedding(inputs, wires=range(self.n_qubits), normalize=True)
            qml.RY(conv_w1[0], wires=0); qml.RY(conv_w1[1], wires=1); qml.CNOT(wires=[0, 1])
            qml.RY(conv_w1[2], wires=2); qml.RY(conv_w1[3], wires=3); qml.CNOT(wires=[2, 3])
            qml.CRZ(pool_w1[0], wires=[0, 1])
            qml.CRZ(pool_w1[1], wires=[2, 3])
            qml.RY(conv_w2[0], wires=1); qml.RY(conv_w2[1], wires=3); qml.CNOT(wires=[1, 3])
            return qml.expval(qml.PauliZ(3))

        weight_shapes = {"conv_w1": 4, "pool_w1": 2, "conv_w2": 2}
        self.q_layer = qml.qnn.TorchLayer(qcnn_circuit, weight_shapes)

    def forward(self, x):
        return torch.sigmoid(self.q_layer(x)).view(-1, 1)
