# Calibration

Pulse-level experiments with a finite readout assignment matrix and shot
noise: Rabi, T1, Ramsey, Hahn echo, readout.

Estimators use a frequency (and envelope) grid search with exact least squares
for the amplitudes, capped below Nyquist. A plain curve fit from a default
guess lands on a harmonic: with a 0.15 rad/ns drive it reported 0.914.

Recovery against known truth: Rabi 0.20%, T1 0.95%, detuning 0.19%, echo T2
2.21%.
