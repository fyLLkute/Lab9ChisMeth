# Лабораторна робота №9
# Метод Хука-Дживса багатовимірної оптимізації
# Мета: вивчити використання методу нульового порядку Хука-Дживса
# для розв'язку системи нелінійних рівнянь

import math
import numpy as np
import matplotlib.pyplot as plt

# Система нелінійних рівнянь (m=2)
# ============================================================

def f1(x):
    return x[0] ** 2 + x[1] ** 2 - 4

def f2(x):
    return x[0] ** 2 - x[1] - 1

# Цільова функція F(x) = sum( fi(x)^2 ), i=1..m
# ============================================================

def F(x):
    return f1(x) ** 2 + f2(x) ** 2



# Тестова функція - функція Розенброка
# ============================================================

def rosenbrock(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


# ============================================================
# Алгоритм методу Хука-Дживса
# ============================================================

def hooke_jeeves(func, x0, h0=0.5, q=2.0, p=2.0, eps1=1e-8, eps2=1e-8, max_iter=50000):
    n = len(x0)

    # Задаємо початкове наближення та вектор кроків
    X0 = list(x0)
    h = [h0] * n

    trajectory = [list(X0)]
    steps = 0

    # -----------------------------------------------------------
    # Допоміжна функція: досліджуючий пошук
    # -----------------------------------------------------------
    def exploratory(X_start, current_h, allow_reduction=True):
        X_curr = list(X_start)
        h_curr = list(current_h)

        for i in range(n):
            while True:
                f_curr = func(X_curr)

                # Крок у напрямку +ei
                X_plus = list(X_curr)
                X_plus[i] += h_curr[i]
                if func(X_plus) < f_curr:
                    X_curr = X_plus
                    break

                    # Крок у напрямку -ei
                X_minus = list(X_curr)
                X_minus[i] -= h_curr[i]
                if func(X_minus) < f_curr:
                    X_curr = X_minus
                    break

                if allow_reduction:
                    h_curr[i] /= q
                    if h_curr[i] < eps1:
                        break
                else:
                    break

        return X_curr, h_curr

    # -----------------------------------------------------------
    # Головний цикл методу
    # -----------------------------------------------------------
    while steps < max_iter:
        steps += 1

        # Досліджуючий пошук з базисної точки
        X1, h = exploratory(X0, h, allow_reduction=True)

        if X1 == X0:
            break

        norm_h = math.sqrt(sum(hi ** 2 for hi in h))
        diff_f = abs(func(X1) - func(X0))

        if norm_h < eps1 and diff_f < eps2:
            X0 = list(X1)
            trajectory.append(list(X0))
            break

        # Пошук по зразку
        while steps < max_iter:
            steps += 1

            X_p = [X1[i] + p * (X1[i] - X0[i]) for i in range(n)]

            X2, _ = exploratory(X_p, h, allow_reduction=False)

            if func(X2) < func(X1):
                X0 = list(X1)
                X1 = list(X2)
                trajectory.append(list(X0))
            else:
                X0 = list(X1)
                trajectory.append(list(X0))
                break

    return X0, func(X0), trajectory, steps


# ============================================================
# Побудова графіків (РОЗДІЛЕНО НА ОКРЕМІ ВІКНА)
# ============================================================

def pobydova_grafikiv_systemy(trajectory, rozv):
    x1_arr = np.linspace(-3, 3, 400)
    x2_arr = np.linspace(-3, 3, 400)
    X1, X2 = np.meshgrid(x1_arr, x2_arr)

    # --- ВІКНО 1: Графіки рівнянь системи ---
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    if fig1.canvas.manager is not None:
        fig1.canvas.manager.set_window_title('Вікно 1: Система рівнянь')

    Z1 = X1 ** 2 + X2 ** 2 - 4
    Z2 = X1 ** 2 - X2 - 1

    cs1 = ax1.contour(X1, X2, Z1, levels=[0], colors='blue', linewidths=2)
    cs2 = ax1.contour(X1, X2, Z2, levels=[0], colors='red', linewidths=2)
    ax1.clabel(cs1, fmt='f1=0', fontsize=9)
    ax1.clabel(cs2, fmt='f2=0', fontsize=9)

    for sol in rozv:
        ax1.plot(sol[0], sol[1], 'k*', markersize=14)
        ax1.annotate(f'({sol[0]:.4f}, {sol[1]:.4f})',
                     xy=(sol[0], sol[1]),
                     xytext=(sol[0] + 0.1, sol[1] + 0.15),
                     fontsize=8)

    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-3, 3)
    ax1.axhline(0, color='gray', linewidth=0.5)
    ax1.axvline(0, color='gray', linewidth=0.5)
    ax1.set_xlabel('x1')
    ax1.set_ylabel('x2')
    ax1.set_title('Графіки рівнянь системи\nx1^2+x2^2-4=0  та  x1^2-x2-1=0')
    ax1.legend(['f1=0 (коло)', 'f2=0 (парабола)'], loc='upper right')
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()

    # --- ВІКНО 2: Траєкторія методу Хука-Дживса ---
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    if fig2.canvas.manager is not None:
        fig2.canvas.manager.set_window_title('Вікно 2: Траєкторія Хука-Дживса (система)')

    F_grid = np.zeros_like(X1)
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            F_grid[i, j] = F([X1[i, j], X2[i, j]])

    cp = ax2.contourf(X1, X2, np.log1p(F_grid), levels=40, cmap='viridis', alpha=0.7)
    plt.colorbar(cp, ax=ax2, label='log(1 + F(x))')

    traj = np.array(trajectory)
    ax2.plot(traj[:, 0], traj[:, 1], 'w.-', markersize=4, linewidth=1, alpha=0.9, label='Траєкторія')
    ax2.plot(traj[0, 0], traj[0, 1], 'go', markersize=10, label='Початкова точка')
    ax2.plot(traj[-1, 0], traj[-1, 1], 'rv', markersize=14, label='Знайдений мінімум')

    ax2.set_xlim(-3, 3)
    ax2.set_ylim(-3, 3)
    ax2.set_xlabel('x1')
    ax2.set_ylabel('x2')
    ax2.set_title('Траєкторія методу Хука-Дживса\n(мінімізація F(x) = f1^2 + f2^2)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.2, color='white')
    fig2.tight_layout()

    # Зверни увагу: plt.show() тут більше немає!


def pobydova_grafiku_rozenbrok(trajectory_r):
    # --- ВІКНО 3: Функція Розенброка ---
    fig3, ax3 = plt.subplots(figsize=(7, 6))
    if fig3.canvas.manager is not None:
        fig3.canvas.manager.set_window_title('Вікно 3: Функція Розенброка')

    x1_arr = np.linspace(-2, 2, 400)
    x2_arr = np.linspace(-1, 3, 400)
    X1, X2 = np.meshgrid(x1_arr, x2_arr)

    Z = 100 * (X2 - X1 ** 2) ** 2 + (1 - X1) ** 2

    cp = ax3.contourf(X1, X2, np.log1p(Z), levels=50, cmap='plasma', alpha=0.8)
    plt.colorbar(cp, ax=ax3, label='log(1 + F_rosenbrock)')

    traj = np.array(trajectory_r)
    ax3.plot(traj[:, 0], traj[:, 1], 'w.-', markersize=3, linewidth=0.8, alpha=0.9, label='Траєкторія')
    ax3.plot(traj[0, 0], traj[0, 1], 'go', markersize=10, label='Початок')
    ax3.plot(1, 1, 'rv', markersize=14, label='Мінімум (1, 1)')

    ax3.set_xlabel('x1')
    ax3.set_ylabel('x2')
    ax3.set_title('Функція Розенброка\nТраєкторія методу Хука-Дживса')
    ax3.legend()
    ax3.grid(True, alpha=0.2, color='white')
    fig3.tight_layout()

    # Зверни увагу: plt.show() тут також прибрано!


# ============================================================
# Запис траєкторії спуску у файл
# ============================================================

def save_trajectory(trajectory, filename, func):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Крок |       x1       |       x2       |     F(x)\n")
        f.write("-" * 60 + "\n")
        for k in range(len(trajectory)):
            pt = trajectory[k]
            fval = func(pt)
            f.write(f"{k:4d} | {pt[0]:+15.8f} | {pt[1]:+15.8f} | {fval:.6e}\n")
    print(f"Файл збережено: {filename}")


# ============================================================
# Головна програма
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Лабораторна робота №9 - Метод Хука-Дживса")
    print("=" * 60)

    print("\nСистема нелінійних рівнянь (m = 2):")
    print("  f1(x1, x2) = x1^2 + x2^2 - 4 = 0")
    print("  f2(x1, x2) = x1^2 - x2 - 1   = 0\n")

    t = (1 + math.sqrt(13)) / 2
    x1_an = math.sqrt(t)
    x2_an = t - 1
    print("Аналітичний розв'язок:")
    print(f"  x* = (+{x1_an:.6f}, {x2_an:.6f})")
    print(f"  x* = (-{x1_an:.6f}, {x2_an:.6f})")
    print(f"  Перевірка: f1={f1([x1_an, x2_an]):.2e}, f2={f2([x1_an, x2_an]):.2e}\n")

    # -- Пункт 3: тест на функції Розенброка --
    print("=" * 60)
    print("  Пункт 3. Тест: функція Розенброка")
    print("=" * 60)

    x0_test = [-1.2, 0.0]
    h0 = 0.5
    q = 2.0
    p = 2.0
    eps1 = 1e-8
    eps2 = 1e-8

    xmin_r, fmin_r, traj_r, steps_r = hooke_jeeves(rosenbrock, x0_test, h0, q, p, eps1, eps2)

    print(f"  Початкова точка : x0 = {x0_test}")
    print(f"  Знайдений мінімум: x* = ({xmin_r[0]:.8f}, {xmin_r[1]:.8f})")
    print(f"  Значення F(x*)  = {fmin_r:.4e}   (має бути 0)")
    print(f"  Кількість ітерацій: {steps_r}")
    print(f"  Точок у траєкторії: {len(traj_r)}\n")

    # Просто викликаємо функцію, вікно підготується, але поки не з'явиться
    pobydova_grafiku_rozenbrok(traj_r)
    save_trajectory(traj_r, 'lab9_rosenbrock_trajectory.txt', rosenbrock)
    print()

    # -- Пункт 4: розв'язок системи нелінійних рівнянь --
    print("=" * 60)
    print("  Пункт 4. Розв'язок системи нелінійних рівнянь")
    print("=" * 60)

    start_points = [
        [1.0, 0.5],  # наближення до правого кореня
        [-1.0, 0.5],  # наближення до лівого кореня
    ]

    all_traj = []
    all_roots = []

    for x0 in start_points:
        xmin, fmin, traj, steps = hooke_jeeves(F, x0, h0, q, p, eps1, eps2)

        print(f"  Початкова точка x0 = {x0}")
        print(f"  Знайдений корінь x* = ({xmin[0]:+.8f}, {xmin[1]:+.8f})")
        print(f"  F(x*) = {fmin:.4e}  (має бути ~0)")
        print(f"  f1(x*) = {f1(xmin):.4e},  f2(x*) = {f2(xmin):.4e}")
        print(f"  Кількість ітерацій: {steps},  точок траєкторії: {len(traj)}\n")

        all_traj.append(traj)
        all_roots.append(xmin)

    # -- Пункт 5: виводимо траєкторії у файли --
    print("=" * 60)
    print("  Пункт 5. Траєкторії спуску")
    print("=" * 60)

    save_trajectory(all_traj[0], 'lab9_trajectory_pravyi.txt', F)
    save_trajectory(all_traj[1], 'lab9_trajectory_livyi.txt', F)
    print()

    # Викликаємо функцію, яка готує ще 2 вікна
    pobydova_grafikiv_systemy(all_traj[0], all_roots)

    # -- Підсумок --
    print("=" * 60)
    print("  Підсумок")
    print("=" * 60)
    for root in all_roots:
        print(f"    x* = ({root[0]:+.8f}, {root[1]:+.8f})")

    plt.show()  # <--- Цей рядок відкриває всі підготовлені фігури одразу