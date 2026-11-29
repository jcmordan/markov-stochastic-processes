# Final Project 1 — Random Variables and Markov Processes

> English translation of the original assignment (`PROYECTO 1 FINAL PARA PRESENTAR.pdf`, in Spanish).
> Personal contact data (emails, phone, social media) was removed on purpose.

**Universidad Autónoma de Santo Domingo – U.A.S.D.**
Faculty of Sciences – School of Computer Science
**Master's in Data Science and Artificial Intelligence**

*Introduction to Probability Distributions for Data Science and Artificial Intelligence*
*in honor of María Belén Pérez, PhD*

**Teacher:** Ing. Rubén Darío Estrella, Ph.D. Student of AI – MBA – MSM – BSc – Cavaliere
Director of Planning and Development
Cavaliere dell'Ordine al Merito della Repubblica Italiana

---

## Final Project 1 — Class Presentation

- Teams of 5 people
- Value: **20 points**
- Due date: **Sunday, December 6, 2026**
- Only 5 groups

## Random Variables and Markov Processes

The project is designed so that students do not only apply formulas. They must show **how matrix
multiplication and spectral/stationary theory control the evolution of stochastic systems**, and how
asymptotic theorems support computer simulations.

**Final Project: Stochastic Modeling, Matrix Dynamics and Markov Chains in Python**

### 1. General Objective and Academic Purpose

Design, give a theoretical foundation for, and build a **Python application** together with a
**research paper** that models a real-world stochastic dynamic system (for example: user behavior on a
digital platform or social network, weather states or infrastructure maintenance states, customers
moving between plans or brands, or supply chains).

The project must explicitly connect:

- **Random variable theory** (discrete, continuous, joint, functions of random variables, expectation,
  variance, CDF, LLN and CLT).
  - CDF — Cumulative Distribution Function
  - LLN — Law of Large Numbers
  - CLT — Central Limit Theorem
- **Linear algebra fundamentals** (vectors, square matrices, matrix multiplication, and stochastic
  vectors/matrices).
- **Markov processes** (transition matrices, state distribution, regularity and stationary
  distributions).
- **Simulation engineering and empirical verification in Python** (random number generation, Monte Carlo
  convergence and numerical analysis).

### 2. Structure of the Two Deliverables

#### Deliverable A: Research Paper (IEEE format or technical article, 8–12 pages)

It must include:

1. **Introduction and Problem Statement:** context of the real phenomenon, definition of the state
   space, and justification of the Markov assumption.
2. **Formal Theoretical Framework:** rigorous development of the 20 topics applied to the problem (not as
   an isolated glossary, but connected to the case study).
3. **Mathematical Formulation of the Model:** formal definition of the random variables, distributions,
   probability vectors π⁽ᵗ⁾, transition matrix P, and the conditions for existence and uniqueness of the
   stationary distribution π.
4. **Experimental Design and Simulation:** randomness principles and techniques used, sample sizes, Monte
   Carlo runs, and convergence metrics.
5. **Results, Sensitivity Analysis and Limitations:** comparison between the analytical/matrix solution
   and the empirical simulation; analysis of when the Markov or regularity assumption fails.
6. **Conclusions and Implications for AI / Data Science:** connection with sequential models, stochastic
   simulation, risk assessment, or algorithms based on Markov chains.

#### Deliverable B: Python Application

Modular repository + interface, CLI (Command-Line Interface) or dashboard.

### 3. Required Coverage of the 20 Topics

The project must show each of these points in a traceable way (in theory and in code):

| Block | Topics | Integration requirement |
|---|---|---|
| **I. Random Variable Fundamentals** | 1. Random Variables<br>2. Probability Distribution of a Finite RV<br>3. Expectation of a Finite RV (3a. Expectation and games of chance; 3b. Mean and expectation)<br>4. Variance and Standard Deviation of a RV | Define random variables on the system's sample space; compute the finite PMF, the expected value (comparing empirical mean vs. theoretical expectation, and a fair game / expected advantage analysis) and the spread (Var(X), σ). |
| **II. Multivariate, Transformations and Types** | 5. Joint Distribution of RVs<br>6. Independent Random Variables<br>7. Functions of a Random Variable<br>8. Discrete RVs in General<br>9. Continuous RVs<br>10. Cumulative Distribution Function (CDF) | Model relationships between variables (e.g., current state and cost/reward, or joint transitions); test independence (Cov = 0 does not imply independence, but independence implies factorization); evaluate Y = g(X); compare general discrete and continuous RVs; and plot/evaluate F_X(x). |
| **III. Asymptotics and Computational Randomness** | 11. Central Limit Theorem (CLT)<br>12. Law of Large Numbers (LLN): meaning within probability theory<br>13. Principles and Techniques of Randomness | Explain what the LLN really means (sample averages converge to the expectation, with no "compensation" of short streaks); demonstrate the CLT with repeated sums/averages; and document pseudo-random generators, seed and sampling methods. |
| **IV. Linear Algebra for Stochastics** | 14. Vectors and Matrices<br>15. Square Matrices<br>16. Matrix Multiplication<br>17. Probability Vectors and Stochastic Matrices | Represent states as row/column vectors and dynamics as n × n square matrices; implement matrix multiplication; validate probability vectors (πᵢ ≥ 0, Σ πᵢ = 1) and row-stochastic matrices (Pᵢⱼ ≥ 0, Σⱼ Pᵢⱼ = 1). |
| **V. Markov Chains and Stationarity** | 18. Transition Matrix of a Markov Process<br>19. State Distribution<br>20. Regular Markov Processes and Stationary State Distributions | Build the transition matrix P, compute π⁽ᵗ⁾ = π⁽⁰⁾Pᵗ, check whether the process is regular, and find the stationary distribution π, showing that it does not depend on the initial state π⁽⁰⁾ when the chain is regular. |

### Grading Rubric (20 points)

1. **Mathematical Rigor and Coverage of the 20 Topics (6 pts):** precise definitions, notation,
   properties of expectation/variance, asymptotic theorems, and matrix algebra applied to Markov
   processes.
2. **Quality and Correctness of the Python Application (6 pts):** clean, modular, documented,
   reproducible code (uses a seed), free of numerical errors, and supported by tests of stochastic
   properties.
3. **Connection between Theory, Simulation and Case Study (4 pts):** ability to compare exact/matrix
   results with stochastic simulations and explain phenomena such as convergence to π or the scope of
   the LLN/CLT.
4. **Quality of the Research Paper and Visualizations (4 pts):** clear writing, academic structure,
   informative charts, and critical discussion of assumptions and limitations.

### Additional Requirements

- Minimum number of bibliographic sources (books): **5**
- Minimum number of academic articles: **5**
- PowerPoint presentation and paper in PDF
- Assignment date (as written in the original document): Sunday, 22-12-2026
