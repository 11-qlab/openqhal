import stim

def generate_hotspot_surface_code(distance: int = 5, rounds: int = 5, hotspot_scale: float = 3.5):
    circuit = stim.Circuit(f"surface_code:rotated_memory_z:distance_{distance}:rounds_{rounds}")
    noisy_circuit = stim.Circuit()
    for instruction in circuit:
        if instruction.name == "CZ":
            noisy_circuit.append(instruction)
            noisy_circuit.append("DELEGATE_DEPOLARIZE1", instruction.targets_copy(), hotspot_scale * 0.005)
        else:
            noisy_circuit.append(instruction)
    return noisy_circuit
