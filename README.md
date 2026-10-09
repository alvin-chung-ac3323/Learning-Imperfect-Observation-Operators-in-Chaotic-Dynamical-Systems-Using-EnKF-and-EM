# Learning Observation Operators Through Data Assimilation

There are **five** experiments in this study. Each experiment is run to assess the robustness of learning observation operators. Through a series of experimentation with the method, we improve our implementation, progressing from finite-difference to auto-differentiation (`JAX`), then from learning linear observation operators using traditional gradient descent to learning nonlinear observation operators using `Optax` and subsequently `flax`.

Each subsection below describes the enclosed files in this repository and their respective experiments mentioned in the method section. We used Lorenz-63 as the dynamical system for **Expt 1-4**. For **Expt 5**, we opted for Lorenz-96.

## Expt 1 - 2D Linear and Scalar Test
Includes **Expt 1**, which depicts learning a 2D linear scalar observation operator using classical gradient descent, with an M-step learning rate of `1E-5`. The convergence threshold is defined to be |𝜃<sub>est</sub> - 𝜃<sub>true</sub>| < 0.01 for all elements 𝜃 in observation operator *H*.

## Expt 2 - 3D Linear and Scalar Errors
Contains **Expt 2a** and **2b**. **Expt 2a** is a subexperiment where we learnt the linear 3D observational operator where we have error levels of 10%, 20% and 30%, while **Expt 2b** learns the same observational operator but with the assumption of a noisy observation operator at the same error levels used. Both subexperiments used an M-step learning rate of `1E-6`, and the convergence threshold is defined to be when the value ||*H*<sub>est</sub> - *H*<sub>true</sub>||<sub>*F*</sub> no longer reduces after five more EM iterations.

## Expt 3 - 3D Partial Observations
**Expt 3a** and **3b** are enclosed. They are both the same experiment with same initial estimates of *H* - but **Expt 3a** uses classical gradient descent whereas in **Expt 3b**, we adopted the gradient descent step using `Optax`. The learning rates for both are also different, and they are `1E-6` and `1E-4` respectively.

## Expt 4 - Nonlinear and Scalar
Comprised of both **Expt 4a** and **4b**. The procedure for both subexperiments are very similar. While **Expt 4a** concerns learning an observation operator of 3D second-order polynomial, **Expt 4b** explores learning an exponential and trigonometric observation operator. For **Expt 4a**, we defined the convergence threshold to be when the Euclidean error in the observation-operator parameters (i.e. 𝜃<sub>error</sub>) no longer reduces after five more EM iterations.

## Expt 5 - Lorenz-96 and Machine Learning (Neural Network)
The observation operator is comprised a linear and nonlinear part. We know some approximation to the linear part with error (in this case, a 20% is used), but the nonlinear part is unknown.

In this experiment, we do not impose what the nonlinearity is, essentially letting the neural network learn it. A localised EnKF is used to specify local observations and reduce sampling error. Assume that we are observing every second component in a 20-dimensional input, so there are only 10-observable dimensions.
