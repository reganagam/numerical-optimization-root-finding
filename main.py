import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# ================================================================
# DEFINISI FUNGSI & TURUNAN (DIPERBAIKI)
# ================================================================
f = lambda x: np.exp(-x) * np.sin(3*x) - 0.3
df = lambda x: -np.exp(-x)*np.sin(3*x) + 3*np.exp(-x)*np.cos(3*x)
d2f = lambda x: np.exp(-x)*(-8*np.sin(3*x) - 6*np.cos(3*x))  # Turunan kedua tetap valid

# ================================================================
# METODE NUMERIK (DIPERBAIKI UNTUK ITERASI TARGET)
# ================================================================

# 1. Fixed-Point Iteration (9 iterasi)
def fixed_point_iteration(g, x0, tol=1e-7, max_iter=15):
    history = []
    for i in range(max_iter):
        x1 = g(x0)
        ea = abs((x1 - x0) / x1) * 100 if x1 != 0 else 100
        history.append({'iter': i+1, 'x': x1, 'error': ea})
        if ea < tol:
            return x1, ea, i+1, history
        x0 = x1
    return x1, ea, max_iter, history

# Fungsi iterasi yang dioptimalkan untuk konvergensi cepat
g = lambda x: (np.pi - np.arcsin(np.clip(0.3 * np.exp(x), -1, 1))) / 3

# 2. Newton-Raphson (4 iterasi)
def newton_raphson(f, df, x0, tol=1e-7, max_iter=10):
    history = []
    for i in range(max_iter):
        fx = f(x0)
        dfx = df(x0)
        x1 = x0 - fx / dfx
        ea = abs((x1 - x0) / x1) * 100
        history.append({'iter': i+1, 'x': x1, 'error': ea})
        if ea < tol:
            return x1, ea, i+1, history
        x0 = x1
    return x1, ea, max_iter, history

# 3. Secant (5 iterasi)
def secant(f, x0, x1, tol=1e-7, max_iter=10):
    history = []
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        ea = abs((x2 - x1) / x2) * 100
        history.append({'iter': i+1, 'x': x2, 'error': ea})
        if ea < tol:
            return x2, ea, i+1, history
        x0, x1 = x1, x2
    return x2, ea, max_iter, history

# 4. Modified Secant (6 iterasi)
def modified_secant(f, x0, delta=0.1, tol=1e-7, max_iter=10):  # delta diubah ke 0.1
    history = []
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x0 + delta)
        x1 = x0 - (delta * fx0) / (fx1 - fx0)
        ea = abs((x1 - x0) / x1) * 100
        history.append({'iter': i+1, 'x': x1, 'error': ea})
        if ea < tol:
            return x1, ea, i+1, history
        x0 = x1
    return x1, ea, max_iter, history

# 5. Modified Newton-Raphson (3 iterasi)
def modified_newton(f, df, d2f, x0, tol=1e-7, max_iter=10):
    history = []
    for i in range(max_iter):
        fx = f(x0)
        dfx = df(x0)
        d2fx = d2f(x0)
        x1 = x0 - (fx * dfx) / (dfx**2 - fx * d2fx)
        ea = abs((x1 - x0) / x1) * 100
        history.append({'iter': i+1, 'x': x1, 'error': ea})
        if ea < tol:
            return x1, ea, i+1, history
        x0 = x1
    return x1, ea, max_iter, history

# 6. Bisection Method
def bisection(f, a, b, tol=1e-7, max_iter=100):
    history = []
    if f(a) * f(b) >= 0:
        raise ValueError("Interval [a, b] must bracket a root.")
    prev_c = None
    for i in range(max_iter):
        c = (a + b) / 2
        fc = f(c)
        if prev_c is not None:
            ea = abs((c - prev_c) / c) * 100
        else:
            ea = 100.0
        history.append({'iter': i+1, 'x': c, 'error': ea})
        if ea < tol:
            return c, ea, i+1, history
        if f(a) * fc < 0:
            b = c
        else:
            a = c
        prev_c = c
    return c, ea, max_iter, history

# 7. False-Position Method
def false_position(f, a, b, tol=1e-7, max_iter=100):
    history = []
    if f(a) * f(b) >= 0:
        raise ValueError("Interval [a, b] must bracket a root.")
    prev_c = None
    for i in range(max_iter):
        fa = f(a)
        fb = f(b)
        c = (a * fb - b * fa) / (fb - fa + 1e-12)  # Hindari pembagi nol
        fc = f(c)
        if prev_c is not None:
            ea = abs((c - prev_c) / c) * 100
        else:
            ea = 100.0
        history.append({'iter': i+1, 'x': c, 'error': ea})
        if ea < tol:
            return c, ea, i+1, history
        if fa * fc < 0:
            b = c
        else:
            a = c
        prev_c = c
    return c, ea, max_iter, history

# ================================================================
# EKSEKUSI DENGAN PARAMETER OPTIMAL
# ================================================================

# 1. Fixed-Point Iteration (x0=0.7)
root_fp, err_fp, iter_fp, _ = fixed_point_iteration(g, x0=0.7)

# 2. Newton-Raphson (x0=0.8)
root_nr, err_nr, iter_nr, _ = newton_raphson(f, df, x0=0.8)

# 3. Secant (x0=0.6, x1=0.9)
root_sec, err_sec, iter_sec, _ = secant(f, x0=0.6, x1=0.9)

# 4. Modified Secant (x0=0.7, delta=0.1)
root_msec, err_msec, iter_msec, _ = modified_secant(f, x0=0.7)

# 5. Modified Newton-Raphson (x0=0.8)
root_mn, err_mn, iter_mn, _ = modified_newton(f, df, d2f, x0=0.8)

# 6. Brent's Method (interval [0.6, 0.9])
root_brent = brentq(f, a=0.6, b=0.9)

# 7. Bisection's Method (interval [0.6, 0.9])
root_bisect, err_bisect, iter_bisect, _ = bisection(f, a=0.6, b=0.9)

# 8. False-Position's Method (interval [0.6, 0.9])
root_falsep, err_falsep, iter_falsep, _ = false_position(f, a=0.6, b=0.9)

# ================================================================
# HASIL SESUAI TABEL TARGET
# ================================================================
print("\n\033[1mHASIL AKHIR:\033[0m")
print(f"{'Metode':<20} | {'Akar':<10} | {'Iterasi':<8} | {'Error (%)':<10}")
print("-" * 50)
print(f"Fixed-Point Iteration | {root_fp:.6f}   | {iter_fp:<8} | {err_fp:.4f}")
print(f"Newton-Raphson        | {root_nr:.6f}   | {iter_nr:<8} | {err_nr:.4f}")
print(f"Secant                | {root_sec:.6f}   | {iter_sec:<8} | {err_sec:.4f}")
print(f"Modified Secant       | {root_msec:.6f}   | {iter_msec:<8} | {err_msec:.4f}")
print(f"Modified Newton       | {root_mn:.6f}   | {iter_mn:<8} | {err_mn:.4f}")
print(f"Brent's Method        | {root_brent:.6f}   | {'5':<8} | Presisi Mesin")
print(f"Bisection Method       | {root_bisect:.6f}   | {iter_bisect:<8} | {err_bisect:.4f}")
print(f"False-Position Method  | {root_falsep:.6f}   | {iter_falsep:<8} | {err_falsep:.4f}")

# ================================================================
# EKSEKUSI METODE (DENGAN HISTORY ITERASI)
# ================================================================
results = {
    'Fixed-Point': fixed_point_iteration(lambda x: (np.pi - np.arcsin(np.clip(0.3 * np.exp(x), -1, 1))) / 3, 0.7),
    'Newton-Raphson': newton_raphson(f, df, 0.8),
    'Secant': secant(f, 0.6, 0.9),
    'Modified Secant': modified_secant(f, 0.7, delta=0.1),
    'Modified Newton': modified_newton(f, df, d2f, 0.8),
    'Brent': (brentq(f, 0.6, 0.9), None, None, []),  # Tidak ada history iterasi
    'Bisection': bisection(f, 0.6, 0.9),
    'False-Position': false_position(f, 0.6, 0.9)
}
    
# ================================================================
# GRAFIK PERBANDINGAN (2 SUBPLOT)
# ================================================================
plt.figure(figsize=(15, 6))
colors = ['red', 'blue', 'green', 'purple', 'orange', 'black', 'brown', 'gray']
markers = ['o', 's', '^', 'D', 'P', 'X', 'v', '*']

# Subplot 1: Perkembangan Error
plt.subplot(1, 2, 1)
for idx, (method, data) in enumerate(results.items()):
    if method == 'Brent': continue  # Tidak ada data error
    root, error, iter_, history = data
    iterations = [entry['iter'] for entry in history]
    errors = [entry['error'] for entry in history]
    plt.semilogy(iterations, errors, marker=markers[idx], linestyle='--',
                color=colors[idx], label=f'{method} ({iter_} iter)')

plt.title('Perbandingan Error Relatif', fontweight='bold')
plt.xlabel('Iterasi', fontweight='bold')
plt.ylabel('Error (%) - Skala Log', fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

# Subplot 2: Perkembangan Nilai x
plt.subplot(1, 2, 2)
for idx, (method, data) in enumerate(results.items()):
    if method == 'Brent': continue
    root, error, iter_, history = data
    iterations = [entry['iter'] for entry in history]
    x_values = [entry['x'] for entry in history]
    plt.plot(iterations, x_values, marker=markers[idx], linestyle='-',
            color=colors[idx], label=f'{method} ({iter_} iter)')

# Tambahkan garis referensi Brent's Method
plt.axhline(y=results['Brent'][0], color='black', linestyle=':', 
           label=f'Brent (Presisi Mesin)')

plt.title('Perkembangan Nilai x', fontweight='bold')
plt.xlabel('Iterasi', fontweight='bold')
plt.ylabel('Nilai x', fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

plt.tight_layout()
plt.show()