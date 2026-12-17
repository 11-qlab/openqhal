OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg meas[2];
ry(0.9773411699566981) q[1];
rx(-0.3936934998953512) q[0];
barrier q[0],q[1];
measure q[0] -> meas[0];
measure q[1] -> meas[1];