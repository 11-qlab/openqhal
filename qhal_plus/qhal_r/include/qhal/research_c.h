/* Versioned C entry points for the research layer.
 *
 * These are NEW symbols with a v1 suffix; nothing in the existing frozen
 * ABI v1 (qhal_compile, qhal_execute, ...) is touched or redefined.
 */
#ifndef QHAL_RESEARCH_C_H
#define QHAL_RESEARCH_C_H

#ifdef __cplusplus
extern "C" {
#endif

/* One repetition-code syndrome round. Returns P(logical error). */
double qhal_research_v1_logical_error(double p_leak, double p_pauli,
                                      int logical_one);

/* Pulse metrics. out[0]=F_pro2 out[1]=F_avg2 out[2]=leakage
 * out[3]=p_coh out[4]=P1.  family: 0=gaussian 1=sech 2=hann 3=drag.
 * Returns 0 on success, non-zero on a bad argument. */
int qhal_research_v1_pulse_metrics(int family, double T_ns, double beta,
                                   double detuning_MHz, double out[5]);

/* Free-evolution density matrix after tau_ns for a qutrit started in |1>.
 * out is row-major 3x3 (real part on the diagonal is what callers need). */
int qhal_research_v1_t1_decay(double T1_ns, double T2_ns, double tau_ns,
                              double out_3x3[9]);

#ifdef __cplusplus
}
#endif

#endif
