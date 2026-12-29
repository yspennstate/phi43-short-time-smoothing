# Short-time smoothing for the stochastic quantisation of Φ⁴₃ on the torus

Yitzchak Shmalo

We consider the stochastic quantisation of the Φ⁴₃ model on the three dimensional torus. We show that the law of the
solution at a time t ≤ 1 is Lipschitz in total variation with respect to the L² distance of the initial values, with a
constant of order t^(-1/2) for small t which grows polynomially in the size of the initial values. For initial values
at distance of order √t the total variation distance has, as t goes to zero, the same leading term as for the linear
equation, so the power of t cannot be improved. As an application, the Dirichlet form of the semigroup and the closure
of the gradient form on cylinder functions, both introduced by Zhu and Zhu, have the same domain. For small coupling and
a particular normalisation of the mass this equality also follows from recent estimates of Duch, Hairer, Yi and Zhao.

The paper is [`main.pdf`](main.pdf). Archived copy: https://doi.org/10.5281/zenodo.25694222

## Building the paper

    pdflatex main.tex
    pdflatex main.tex
    pdflatex main.tex

## Figures

`code/linear_approx.py` computes the data of Figure 5 and needs NumPy:

    cd code
    python3 linear_approx.py > linear_approx.csv
    python3 figures.py

The second command writes `fig_tv.tex` (Figure 1) and `fig_lin.tex` (Figure 5) from the formula of Theorem 2 and from
`linear_approx.csv`.
