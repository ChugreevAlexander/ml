import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return np.sin(x)

def df_exact(x):
    return np.cos(x)


a = 0
b = 10
N = 100
x = np.linspace(a, b, N)
h = x[1] - x[0]
y = f(x)

df_forward = np.zeros(N)
df_forward[:-1] = (y[1:] - y[:-1]) / h
df_forward[-1] = (y[N - 1] - y[N - 2]) / h

df_central = np.zeros(N)
df_central[1:-1] = (y[2:] - y[:-2]) / (2 * h)
df_central[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2 * h)
df_central[-1] = (3 * y[N - 1] - 4* y[N - 2] + y[N - 3]) / (2 * h)

df_numpy = np.gradient(y, h)

err_forward = np.abs(df_forward - df_exact(x))
err_central = np.abs(df_central - df_exact(x))

print(f"\nМакс. ошибка правой разности:   {err_forward.max():.6}")
print(f"Макс. ошибка центральной разности: {err_central.max():.6f}")
print(f"Во сколько раз центральная точнее:  "
      f"{err_forward.max() / err_central.max():.1f}")

#  Визуализация

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "legend.fontsize": 9,
})

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
x_fine = np.linspace(0, 10, 500)

ax.plot(x_fine, f(x_fine), "k-", lw=2, label=r"")
ax.plot(x_fine, df_exact(x_fine), "r--", lw=2, label=r"")
ax.scatter(x, y, color="steelblue", zorder=5, s=25, label="Точки сетки")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Функция и её точная производная")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]

ax.plot(x_fine, df_exact(x_fine), "k-", lw=2.5, label="Точная", zorder=4)
ax.plot(x, df_forward, "o-", color="tomato", ms=4, lw=1,
        label="Прямая разность", alpha=0.8)
ax.plot(x, df_central, "s-", color="limegreen", ms=4, lw=1,
        label="Центральная разность", alpha=0.8)
ax.set_xlabel("x")
ax.set_ylabel("f'(x)")
ax.set_title("Сравнение численных производных")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 0]

ax.semilogy(x, err_forward, "o-", color="tomato", ms=4, lw=1,
            label=r"Прямая: ")
ax.semilogy(x, err_central + 1e-16, "s-", color="limegreen", ms=4, lw=1,
            label=r"Центральная: ")

ax.set_xlabel("x")
ax.set_ylabel("Абсолютная ошибка (лог. шкала)")
ax.set_title("Ошибки аппроксимации")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

print(err_forward)
plt.tight_layout()
plt.savefig("derivative_visualization.png")
plt.show()
