# 🚀 Root Finding & Numerical Optimization for Machine Learning

**Author:** Regan Agam (NIM: 24/PTK/552177/16439)  
**Program:** Master's in Electrical Engineering, Universitas Gadjah Mada (UGM)  
**Course:** Komputasi Numeris

## 📌 Project Overview
Non-linear equations frequently appear in electrical engineering and machine learning, particularly when optimizing loss functions or analyzing system stability. This project evaluates and implements eight distinct numerical root-finding algorithms to solve a modified exponential-sinusoidal error function:

$$f(x) = e^{-x} \cdot \sin(3x) - 0.3$$

The primary objective is to benchmark these algorithms based on their convergence speed, precision, and overall computational stability.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Computation:** `numpy`, `scipy` (`scipy.optimize.brentq`)
* **Data Visualization:** `matplotlib`

## 📊 Implemented Algorithms
1. Simple Fixed-Point Iteration
2. Newton-Raphson
3. Secant Method
4. Modified Secant
5. Modified Newton-Raphson (for Multiple Roots)
6. Brent's Method
7. Bisection Method
8. False-Position Method

## 📈 Results & Performance Analysis
The algorithms were evaluated for convergence to the root $x \approx 0.802700$. 

| Algorithm | Iterations | Convergence Speed | Final Root (x) | Error (%) |
| :--- | :---: | :--- | :---: | :---: |
| **Newton-Raphson** | 3 | Quadratic (Extremely Fast) | 0.802700 | 0.0000 |
| **Modified Newton** | 3 | Quadratic (Extremely Fast) | 0.802700 | 0.0000 |
| **Modified Secant** | 4 | Superlinear (Fast) | 0.802700 | 0.0000 |
| **Brent's Method** | 5 | Superlinear (Highly Stable) | 0.802700 | Machine Precision |
| **Secant** | 5 | Superlinear (Fast) | 0.802700 | 0.0000 |
| **False-Position** | 12 | Superlinear (Slow) | 0.802700 | 0.0000 |
| **Fixed-Point Iteration**| 15 | Linear (Slow) | 0.802700 | 0.0000 |
| **Bisection** | 24 | Linear (Very Slow) | 0.802700 | 0.0000 |

### 🔍 Key Insights
* **Speed vs. Analytical Derivatives:** The **Newton-Raphson** and **Modified Newton-Raphson** methods are the fastest, converging in just 3 iterations due to their quadratic nature. However, they heavily rely on the availability of first and second analytical derivatives and an accurate initial guess.
* **Derivative-Free Efficiency:** When explicit derivatives are hard to compute, the **Modified Secant** method offers an exceptional alternative, converging in just 4 iterations by numerically estimating derivatives.
* **Maximum Precision & Stability:** **Brent's Method** provides the best balance of speed and absolute stability, combining the closed-bracket reliability of Bisection with the speed of Secant, achieving machine-level precision in 5 iterations.

## 📉 Visualizations
The performance comparison is heavily backed by the relative error decline (Log Scale) and the progressive estimation of the $x$ value per iteration.

*(Make sure to upload Figure_1.png to the repository so the image below renders properly)*
![Error and x-value Progression](Figure_1.png)

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/yourusername/numerical-optimization-root-finding.git](https://github.com/yourusername/numerical-optimization-root-finding.git)
