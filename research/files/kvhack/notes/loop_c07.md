# c07. Dead-zone rounding for v10

Prediction before GPU evaluation. With equal K/V counts, body-symbol entropy at the plain h20e MSE falls by 0.144 bits/coefficient (12.7%) under a unit-variance Laplacian, or 0.188 (15.3%) under a standard Gaussian. A same-step comparison trades more distortion for more rate savings. The rate-matched arm tests whether the saved bits buy better reconstruction.

## Scalar calculation

Let $s$ be the step and $A=|X|$. Cell zero ends at $(1-r)s$. For magnitude $k\ge1$, integrate over $[a,b)=[(k-r)s,(k+1-r)s)$. Write $S(t)=P(A\ge t)$ and $T(t)=E[A\,1_{A\ge t}]$. Then $p_k=S(a)-S(b)$, $m_k=T(a)-T(b)$, and $p_0=1-S((1-r)s)$. For a unit-variance Laplacian, $S=e^{-\sqrt2t}$ and $T=(t+1/\sqrt2)S$. For a standard Gaussian, $S=\mathrm{erfc}(t/\sqrt2)$ and $T=\sqrt{2/\pi}\,e^{-t^2/2}$.

With $y_k=(k-d)s$, signed-symbol entropy and MSE are

$$
H=-p_0\log_2 p_0-\sum_{k\ge1}p_k\log_2(p_k/2),\qquad
D=1+\sum_{k\ge1}(p_k y_k^2-2m_k y_k).
$$

The optimal common shrink is the conditional mean of $k-A/s$ over nonzeros, clipped to the allowed interval. Its sign follows from subtracting $d$ in reconstruction. A cell midpoint is $(k+0.5-r)s$, so moving a threshold also changes the shrink that minimizes MSE.

To specify a rate price at each step, use the local slope of the plain curve, $\lambda=-D'_0(s)/H'_0(s)$ with $(r,d)=(0.5,0)$. Numerically difference at $s\pm10^{-5}$, sum the integrated cells until remaining tail mass is below $10^{-25}$, substitute the optimal $d$, and minimize $D+\lambda H$ over $0\le r\le0.5$ at fixed $s$ (scalar search, checked on a 0.001 grid). For equal-MSE savings hold that $r$, refit $d$ and bisect the new step to recover the **plain** MSE at the listed step. Rates are bits per body coefficient.

| Law | Plain step | Plain H | Plain D | λ | Best r | Best d | H | D | Equal-D step | Bits saved at equal D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplacian | 1.0 | 2.0142 | .07872 | .1114 | .4111 | .0252 | 1.8822 | .08515 | .9587 | .0722 |
| Laplacian | 1.5 | 1.4850 | .16551 | .2292 | .3880 | .0528 | 1.2828 | .18394 | 1.4101 | .1186 |
| Laplacian | 1.6 | 1.4032 | .18528 | .2547 | .3860 | .0602 | 1.1934 | .20581 | 1.5027 | .1262 |
| Laplacian | 2.0 | 1.1270 | .26917 | .3567 | .3865 | .0958 | .9092 | .29317 | 1.8919 | .1488 |
| Laplacian | 2.5 | .8635 | .37832 | .4748 | .4021 | .1492 | .6759 | .39119 | 2.4398 | .1604 |
| Gaussian | 1.0 | 2.1048 | .08333 | .1252 | .4539 | .0531 | 2.0518 | .08375 | .9974 | .0494 |
| Gaussian | 1.5 | 1.5857 | .18746 | .3067 | .3793 | .0629 | 1.3780 | .21357 | 1.4000 | .1108 |
| Gaussian | 1.6 | 1.5076 | .21322 | .3530 | .3581 | .0616 | 1.2477 | .25470 | 1.4563 | .1255 |
| Gaussian | 2.0 | 1.2412 | .33042 | .5234 | .2905 | .0690 | .7862 | .45276 | 1.6761 | .1911 |
| Gaussian | 2.5 | .9573 | .49392 | .6050 | .3439 | .1769 | .5735 | .57188 | 2.2772 | .2489 |

## Choice for h20e and h20d

Give each law and each h20e step equal weight in the sum of the four objectives above, fitting $d$ separately in each case. The minimum is $r=0.37185$, packed as 0.372. At 1.6/2.5 the modeled K/V shrinks are .046/.119 (Laplacian) and .074/.201 (Gaussian). Across the four cells the best single literal is .1113. Fitting separately reduces mean MSE from .35457 to .35215 at the same symbol rate. The 72 fp16 values cost 144 payload bytes per item. Even one million body coefficients amortize this to .00115 bits each, worth at most .00070 MSE at the four modeled rate prices. Auto fits only coded, nonzero body coefficients, uses zero for an empty fit, and reconstructs with the transmitted fp16 value.

| Law | Plain K/V steps | Equal-MSE new K/V steps at r=.372 | K saving | V saving | Combined saving |
|---|---|---|---:|---:|---:|
| Laplacian | 1.6 / 2.5 | 1.4760 / 2.3322 | .1263 bits (9.0%) | .1612 bits (18.7%) | 12.7% |
| Gaussian | 1.6 / 2.5 | 1.4838 / 2.3784 | .1274 bits (8.4%) | .2491 bits (26.0%) | 15.3% |

At the actual h20e steps, the common offset predicts K/V rates of 1.169/.625 and MSE of .2122/.4160 for the Laplacian, or 1.274/.636 and .2455/.5348 for the Gaussian. The same-step h20e arm tests the lower rate at that higher MSE.

For the h20d rate match, average the two laws' entropies and solve separately for each kind. Model an 8k item with a tail fraction of $128/[0.2(8192-4)]=0.07816$ of kept rows. Include that fraction at half the candidate step with plain rounding and zero shrink. Against plain 1.3/2.0, steps **1.1372/1.6696** give the same predicted K/V rates (1.7890/1.2525 bits), with K/V MSE falling from .12667/.28269 to .11456/.23180. Tail share varies with context length. Fitted column spreads, omitted columns, finite rANS tables, side information and sink rows affect actual archive bytes.

For dead-zone rounding, intersect the fixed spread mask with columns that produced at least one nonzero body symbol for that head. A single packed bitmap (9,216 bytes at 36 layers, 2 kinds, 8 heads and width 128) lets the decoder rebuild the exact group sequence. Tail columns use their original spread mask and plain rounding.

Run six head-basis arms at keep 0.20 on r16, s16, r8, s8, lb, r4, s4. Use plain h20c (1.0/1.5), h20d (1.3/2.0), h20e (1.6/2.5), and r=.372 with auto shrink at h20e, h20d and the rate-matched steps. Compare total archive bytes on identical complete item sets. The same-step arms should save bytes. At comparable bytes the matched arm should improve dev quality over h20d. A material rate mismatch leaves the equal-rate quality claim open. The scalar model predicts coefficient MSE and entropy only.

Local CPU verification passed all 143 tests with `python -m pytest -p no:cacheprovider -q kvhack/tests`. A shell dry run packed and loaded all six arms using synthetic assets and checked the shard list. GPU results are pending.
