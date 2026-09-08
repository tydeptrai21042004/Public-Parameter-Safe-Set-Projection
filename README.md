# A Journey-Conditioned Evaluation Framework for Blind Image Watermarking with Public-Parameter Safe-Set Projection

## Proposed Method

The proposed method is a public-parameter blind image-watermarking scheme based on safe-set coset projection. For a canonical carrier coordinate \(z\) and public period \(\Delta=14.5\), the decoder is

\[
D_\Delta(z)=\operatorname{round}(z/\Delta)\bmod 2.
\]

The decoder cell centered at \(k\Delta\) is

\[
C_k=[(k-\tfrac12)\Delta,(k+\tfrac12)\Delta].
\]

With normalized safe half-width \(h=0.085\), the safe interval associated with cell \(k\) is

\[
S_k=[(k-h)\Delta,(k+h)\Delta].
\]

For target bit \(b\in\{0,1\}\), embedding projects \(z\) to the nearest point in the union of safe intervals whose cell indices have parity \(b\):

\[
\mathcal S_b=\bigcup_{k\bmod 2=b}S_k.
\]

The nearest parity-compatible center is indexed by

\[
\kappa_b(z)
=
b+2\operatorname{round}\!\left(\frac{z/\Delta-b}{2}\right),
\]

and the projected coordinate is

\[
\Pi_{\mathcal S_b}(z)
=
\Delta\left[
\kappa_b(z)
+
\operatorname{clip}\!\left(
\frac{z}{\Delta}-\kappa_b(z),
-h,h
\right)
\right].
\]

This places the embedded coordinate inside the requested parity class while maintaining an explicit canonical decision margin

\[
\gamma=(\tfrac12-h)\Delta=6.0175.
\]

Any additive canonical disturbance with magnitude smaller than \(\gamma\) preserves the decoded bit. Extraction uses only the received carrier, the public analysis procedure, the public period \(\Delta\), and the disclosed coordinate assignment; the original host image is not required.
