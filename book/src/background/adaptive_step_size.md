# Adaptive step size

The adaptive step size used in Dopri5 and Dop853 is computed using a PI controller

<center>\[h_{n+1} = h_ns|err_n|^{-\alpha}|err_{n-1}|^\beta\]</center>

where \\(s\\) is a safety factor, \\(|err\_n|\\) is the current error, and \\(|err\_{n-1}|\\) is the previous error. The coefficients \\(\alpha\\) and \\(\beta\\) determine the behavior of the controller. In order to make sure that \\(h\\) doesn't change too abruptly, bounds on the factor of \\(h\_n\\) are enforced:

<center>\[f_{min} \leq s|err_n|^{-\alpha}|err_{n-1}|^\beta \leq f_{max}\]</center>

If \\(s|err\_n|^{-\alpha}|err\_{n-1}|^\beta \leq f\_{min}\\), then \\(h\_{n+1} = h\_nf\_{min}\\) and if \\(s|err\_n|^{-\alpha}|err\_{n-1}|^\beta \geq f\_{max}\\), \\(h\_{n+1} = h\_nf\_{max}\\).

## Default parameters

The default values of these parameters are listed in the table below.

|             | Dopri5 | Dop853 |
| ----------- | ------ | ------ |
| \\(\alpha\\)  | 0.17   | 1/8    |
| \\(\beta\\)   | 0.04   | 0      |
| \\(f\_{min}\\) | 0.2    | 0.333  |
| \\(f\_{max}\\) | 10.0   | 6.0    |
| \\(s\\)       | 0.9    | 0.9    |

The method `from_param` lets you override \\(\beta\\), \\(f\_{min}\\), \\(f\_{max}\\), and \\(s\\). The coefficient \\(\alpha\\) is not set directly but computed from \\(\beta\\): \\(\alpha = 0.2 - 0.75\beta\\) for Dopri5 and \\(\alpha = 1/8 - 0.2\beta\\) for Dop853.

## Error estimation

### Dopri5

A 5th order approximation \\(y\_1\\) and a 4th order approximation \\(\hat{y}\_1\\) are constructed using the coefficients of the method. The error estimator is then

<center>\[err=\sqrt{\frac{1}{n}\sum_{i=1}^n\left(\frac{y_{1i}-\hat{y}_{1i}}{sc_i}\right)^2}\]</center>

where \\(n\\) is the dimension of the system and \\(sc\_i\\) is a scale factor given by

<center>\[sc_i=a_{tol}+r_{tol}\max{(|y_{0i}|,|y_{1i}|)}\]</center>

### Dop853

An 8th order approximation \\(y\_1\\), a 5th order approximation \\(\hat{y}\_1\\), and a 3rd order approximation \\(\tilde{y}\_1\\) are constructed using the coefficients of the method. Two error estimators are computed:

<center>\[err_{5}=\sqrt{\frac{1}{n}\sum_{i=1}^n\left(\frac{y_{1i}-\hat{y}_{1i}}{sc_i}\right)^2}\] &nbsp; and &nbsp;  \[err_{3}=\sqrt{\frac{1}{n}\sum_{i=1}^n\left(\frac{y_{1i}-\tilde{y}_{1i}}{sc_i}\right)^2}\]</center>

which are combined into a single error estimator

<center>\[err=err_5\frac{err_5}{\sqrt{err_5^2+0.01err_3^2}}\]</center>

For a thorough discussion, see Hairer et al. [\[1\]](references.md).
