# 3. Methodology

## 3.1 Formalization

Let source cluster \(D=\{d_1,\ldots,d_m\}\), selected evidence
\(E\subseteq D\), and human reference \(S^*\). The architecture decomposes
the MDS task into:

\[
E=\pi_{A1}(D),\qquad Z=\pi_{A2}(E),\qquad
S\sim \pi_{A3}(\cdot\mid Z).
\]

For a sentence cost \(l_i\), remaining budget \(B\), salience score
\(q_i\), and source-diversity bonus \(\delta\), A1 greedily maximizes
the implemented utility

\[
i^*=\arg\max_{i:l_i\le B}
\frac{q_i+\delta\mathbf 1[u_i\text{ unseen}]}{l_i}.
\]

For normalized representations \(q_i,k_j\), cross-document attention is

\[
a_{ij}=\operatorname{softmax}_{j:d_i\ne d_j}
\left(\frac{\cos(q_i,k_j)}{T}\right),\qquad
h_i=\sum_j a_{ij}v_j.
\]

For implemented PPO, the clipped objective uses

\[
L^{CLIP}=\mathbb E_t[
-\min(r_t(\theta)A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t)],
\]

with GAE

\[
A_t=\delta_t+(\gamma\lambda)A_{t+1},\qquad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
\]

These equations are implementation specifications, not evidence of a
trained model.