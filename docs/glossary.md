# Glossary

Simple definitions of the words used in this project. You do not need a math background to read this.
The `[Topic N]` tag points to the matching section in the notebook (`demo.ipynb`).

**Our example in one sentence:** every month, each adult in the US is in one of three states —
**E** (Employed), **U** (Unemployed) or **N** (Not in the labor force) — and some people move from
one state to another. We use probability to describe and predict these moves.

---

## 1. The labor market words

| Term | Simple meaning |
|---|---|
| **Employed (E)** | The person has a job. |
| **Unemployed (U)** | The person has no job, but wants one and is looking for one. |
| **Not in the labor force (N)** | The person has no job and is not looking. Examples: students, retired people, people who care for family full time. |
| **Labor force** | Employed + Unemployed. The people who work or want to work. |
| **Unemployment rate** | Unemployed ÷ Labor force. Example: 4 unemployed out of 100 in the labor force = 4%. |
| **Flow** | How many people moved from one state to another in one month. Example: "1.9 million people went from E to U in March." |
| **Stock** | How many people are in a state at one moment. Example: "160 million people are employed." |
| **BLS / CPS** | The US Bureau of Labor Statistics runs the Current Population Survey, a monthly survey of about 60,000 homes. Our data comes from it. |
| **FRED** | A free website of the Federal Reserve Bank of St. Louis that publishes economic data. We download the BLS data from FRED. |
| **Seasonally adjusted** | The numbers were corrected to remove normal patterns of the calendar (for example, more jobs every December). |

---

## 2. Random variables `[Topics 1–10]`

| Term | Simple meaning |
|---|---|
| **Experiment** | Something with an uncertain result. Example: pick a random adult and check their state. |
| **Sample space** | The list of all possible results. Here: {E, U, N}. |
| **Random variable (RV)** `[Topic 1]` | A rule that gives a value to each result of an experiment. **X_t** = the state of a random person in month *t*. |
| **Discrete RV** `[Topic 8]` | It can take only separate values that you can count: 0, 1, 2, 3, … Example: number of months a person stays unemployed. |
| **Continuous RV** `[Topic 9]` | It can take any value in a range, including decimals. Example: time until a person finds a job, measured exactly (2.37 months). |
| **PMF – Probability Mass Function** `[Topic 2]` | A table that gives the probability of each value. Example: P(E) = 0.60, P(U) = 0.03, P(N) = 0.37. The values add up to 1. |
| **PDF – Probability Density Function** `[Topic 9]` | The version of the PMF for continuous RVs. The **area** under the curve is the probability. |
| **CDF – Cumulative Distribution Function** `[Topic 10]` | F(x) = P(X ≤ x): the probability of getting a value **up to** x. It always goes up from 0 to 1. For discrete RVs it looks like stairs. |
| **Expected value / expectation** `[Topic 3]` | The long-run average if you repeat the experiment many times. Formula: E[X] = Σ x · P(x). |
| **Sample mean** `[Topic 3b]` | The average of the data you actually got. It is close to the expected value when you have a lot of data, but not exactly equal. |
| **Fair game** `[Topic 3a]` | A bet where your expected gain is zero. You do not win or lose money on average. |
| **Expected advantage / house edge** `[Topic 3a]` | The average gain (or loss) per bet. A casino or an insurance company sets prices so that its advantage is positive. |
| **Variance** `[Topic 4]` | How spread out the values are around the expected value. Var(X) = E[(X − E[X])²]. Big variance = very different results. |
| **Standard deviation (σ)** `[Topic 4]` | The square root of the variance. Same units as X, so it is easier to understand. |
| **Joint distribution** `[Topic 5]` | The probability of two RVs together. Example: P(this month = E **and** next month = U). |
| **Marginal distribution** `[Topic 5]` | The distribution of one RV alone, found by adding a row or a column of the joint table. |
| **Independent RVs** `[Topic 6]` | Knowing one gives no information about the other. Test: P(A and B) = P(A) · P(B) for all values. |
| **Covariance** `[Topic 6]` | A number that shows if two RVs go up together (positive) or in opposite directions (negative). **Warning:** Cov = 0 does **not** always mean independent. |
| **Chi-square test (χ²)** `[Topic 6]` | A statistical test that checks if two variables are independent, using a table of counts. |
| **Function of a RV, Y = g(X)** `[Topic 7]` | A new RV made from another one. Example: Y = monthly income, which depends on the state X. |
| **Jensen's inequality** `[Topic 7]` | In general, E[g(X)] ≠ g(E[X]). The average of the function is not the function of the average. |
| **Geometric distribution** `[Topic 8]` | The number of tries until the first "success". Here: the number of months until an unemployed person leaves unemployment. Average = 1/p. |
| **Exponential distribution** `[Topic 9]` | The continuous version of the Geometric: waiting time measured exactly, not in whole months. |
| **Binomial distribution** `[Topic 8]` | The number of "successes" in n tries, when each try has the same chance q. Here: how many of 1,000 workers lose their job in one month. Average = nq, variance = nqq'. |
| **Poisson distribution** `[Topic 8]` | The number of rare events in a fixed time or group, with an average rate λ. It is close to the Binomial when n is big and q is small (λ = nq). Average = variance = λ. |
| **Continuity correction** `[Topic 9]` | A half-step fix when a Normal curve (continuous) is used for a count (whole numbers). "X ≥ 20" becomes "X ≥ 19.5", so the curve covers the whole bar of 20. |
| **Probability calculator** `[Calculator]` | The live panel of the notebook. You pick a distribution and a question, type the numbers, and see the probability, the formula with your numbers and a chart. Nothing is saved from it. |
| **Probability web app** `[Web app]` | An optional web page at the end of the notebook. It asks plain questions and answers in one sentence and a percent: "where will a worker be in N months?" and "what does the job market look like in the long run?" (with normal-years or COVID-shock rules), plus "how likely is it that 20 or more of 1,000 workers lose their job?" and "how long until an unemployed person finds work?". The math is hidden under "Show the math". Nothing is saved from it. |
| **Share link** `[Web app]` | A public web address (gradio.live) that opens the probability web app on any phone or computer. Anyone with the link can use it, for up to 72 hours, while the notebook session is running. It only does calculations. |

---

## 3. Big theorems and simulation `[Topics 11–13]`

| Term | Simple meaning |
|---|---|
| **Simulation** | Using the computer to imitate a random process many times. |
| **Monte Carlo method** | Estimating a number by repeating a random simulation many times and taking the average. The error gets smaller like 1/√n: 100× more runs → 10× smaller error. |
| **Law of Large Numbers (LLN)** `[Topic 12]` | With more and more data, the sample mean gets closer to the expected value. |
| **Gambler's fallacy** `[Topic 12]` | The wrong idea that a "bad streak" must be balanced soon by a "good streak". The LLN does **not** say this. Past results do not "push" future results; a streak is just **diluted** by many new results. |
| **Central Limit Theorem (CLT)** `[Topic 11]` | If you average many independent random values, the average follows (approximately) a bell-shaped Normal curve — even if the original values do not. |
| **Normal distribution** | The bell curve. It is described by its mean and its standard deviation. |
| **Pseudo-random number generator (PRNG)** `[Topic 13]` | An algorithm that makes numbers that look random but come from a formula. We use NumPy's **PCG64**. |
| **Seed** `[Topic 13]` | The starting number of the generator. **Same seed → same "random" numbers**, so anyone can repeat our results. |
| **Reproducibility** `[Topic 13]` | Another person runs the same code and gets exactly the same results. |
| **Inverse transform sampling** `[Topic 13]` | A method to turn a uniform random number between 0 and 1 into a value with any distribution we want, using the CDF. |

---

## 4. Linear algebra `[Topics 14–17]`

| Term | Simple meaning |
|---|---|
| **Vector** `[Topic 14]` | A list of numbers. A **row vector** is written horizontally: π = [0.60, 0.03, 0.37]. |
| **Matrix** `[Topic 14]` | A table of numbers with rows and columns. |
| **Square matrix** `[Topic 15]` | Same number of rows and columns. Our P is 3 × 3. |
| **Identity matrix (I)** `[Topic 15]` | 1s on the diagonal, 0s elsewhere. Multiplying by I changes nothing. |
| **Matrix power Pᵗ** `[Topic 15]` | P multiplied by itself t times. Pᵗ gives the probabilities of moving between states in t months. |
| **Matrix multiplication** `[Topic 16]` | Row × column, then add. We code it by hand with loops and check it against NumPy's `@`. |
| **Eigenvalue / eigenvector** `[Topics 15, 20]` | A special vector that a matrix only stretches, never turns. The stretch factor is the eigenvalue. The stationary distribution is an eigenvector with eigenvalue 1. |
| **Probability vector** `[Topic 17]` | A vector with all values ≥ 0 that add up to 1. |
| **Stochastic matrix** `[Topic 17]` | A square matrix where every row is a probability vector. |
| **Tolerance** `[Topic 17]` | A small allowed error (like 0.000000001). Computers round decimals, so we check "sum ≈ 1", not "sum = 1" exactly. |

---

## 5. Markov chains `[Topics 18–20]`

| Term | Simple meaning |
|---|---|
| **Stochastic process** | A random variable that changes over time: X₀, X₁, X₂, … |
| **Markov chain** | A process where the **next** state depends only on the **current** state, not on the past. "No memory." |
| **Markov property** | The "no memory" rule above. Example: the chance of finding a job next month depends only on being unemployed now, not on how you got there. |
| **Transition matrix P** `[Topic 18]` | P[i, j] = probability of moving from state i this month to state j next month. |
| **Maximum likelihood estimate (MLE)** `[Topic 18]` | The value that makes the observed data most probable. For P: count the moves from i to j and divide by all moves from i. |
| **Row-normalize** `[Topic 18]` | Divide each value by the sum of its row, so that each row adds up to 1. |
| **State distribution π(t)** `[Topic 19]` | The share of people in E, U and N in month t. Rule: π(t) = π(0) · Pᵗ. |
| **Forecast** `[Topic 19]` | A prediction of the future using the model. |
| **Regular chain** `[Topic 20]` | Some power Pᵏ has **all** entries > 0: you can go from any state to any state in k steps. |
| **Stationary distribution π** `[Topic 20]` | A distribution that does not change any more: π · P = π. The long-run share of people in each state. |
| **Convergence** `[Topic 20]` | Getting closer and closer to a final value. In a regular chain, any start π(0) converges to the same π. |
| **Second-largest eigenvalue (λ₂)** `[Topic 20]` | Controls the speed of convergence. Smaller \|λ₂\| = faster. The distance to π shrinks about like \|λ₂\|ᵗ. |
| **Time-homogeneous** | The rules (the matrix P) are the same every month. COVID-19 broke this assumption. |
| **Sensitivity analysis** | Change one input a little (for example, E→U by +10%) and see how much the results move. |
