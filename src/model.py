from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Коэффициенты (a, b) для операций (a*n + b*m) mod p
OPERATION_COEFFS: dict[str, tuple[int, int]] = {
    "add": (1, 1),
    "sub": (1, -1),
    "lin13": (1, 3),
}


# Это структура данных для хранения train/test тензоров и метаданных датасета
@dataclass
class ModularDataset:
    X_train: torch.Tensor
    Y_train: torch.Tensor
    X_test: torch.Tensor
    Y_test: torch.Tensor
    X_all: torch.Tensor
    Y_all: torch.Tensor
    strict_test_mask: torch.Tensor  # пары без зеркал
    pairs_train: np.ndarray
    pairs_test: np.ndarray
    p: int
    alpha: float
    operation: str
    split_seed: int
    symmetrize_split: bool


# Эта функция вычисляет целевой класс (a*n + b*m) mod p
def compute_target(n: np.ndarray, m: np.ndarray, p: int, operation: str) -> np.ndarray:
    if operation not in OPERATION_COEFFS:
        raise ValueError(f"Unsupported operation '{operation}'. Expected one of {sorted(OPERATION_COEFFS)}.")
    a, b = OPERATION_COEFFS[operation]
    return (a * n + b * m) % p


# Эта функция переводит пары чисел (n, m) в конкатенацию двух one-hot векторов
def _pairs_to_onehot(pairs: np.ndarray, p: int, device: str | torch.device) -> torch.Tensor:
    x = np.zeros((len(pairs), 2 * p), dtype=np.float32)
    rows = np.arange(len(pairs))
    x[rows, pairs[:, 0]] = 1.0  # one-hot первого входа
    x[rows, p + pairs[:, 1]] = 1.0  # one-hot второго входа
    return torch.from_numpy(x).to(device=device, dtype=torch.float32)


# Эта функция создаёт датасет всех p^2 пар и делит его на train и test
def make_modular_dataset(
    p: int,
    alpha: float,
    operation: str = "add",
    split_seed: int = 1000,
    symmetrize_split: bool = False,
    device: str | torch.device = "cpu",
) -> ModularDataset:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if operation not in OPERATION_COEFFS:
        raise ValueError(f"Unsupported operation '{operation}'.")

    grid_n, grid_m = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")  # сетка всех пар
    pairs_all = np.stack([grid_n.ravel(), grid_m.ravel()], axis=1)
    y_all = compute_target(pairs_all[:, 0], pairs_all[:, 1], p, operation)

    target_train = int(alpha * p * p)
    rng = np.random.default_rng(split_seed)

    if not symmetrize_split:
        perm = rng.permutation(p * p)  # обычный случайный сплит
        pairs_train = pairs_all[perm[:target_train]]
        pairs_test = pairs_all[perm[target_train:]]
    else:
        groups: list[list[tuple[int, int]]] = []  # группировка с зеркалами
        for i in range(p):
            groups.append([(i, i)])
            for j in range(i + 1, p):
                groups.append([(i, j), (j, i)])
        train_list: list[tuple[int, int]] = []
        test_list: list[tuple[int, int]] = []
        for idx in rng.permutation(len(groups)):
            grp = groups[idx]
            if len(train_list) + len(grp) <= target_train:
                train_list.extend(grp)
            else:
                test_list.extend(grp)
        train_arr = np.array(train_list, dtype=np.int64).reshape(-1, 2)
        test_arr = np.array(test_list, dtype=np.int64).reshape(-1, 2)
        pairs_train = train_arr[rng.permutation(len(train_arr))]
        pairs_test = test_arr[rng.permutation(len(test_arr))]

    y_train = compute_target(pairs_train[:, 0], pairs_train[:, 1], p, operation)
    y_test = compute_target(pairs_test[:, 0], pairs_test[:, 1], p, operation)

    train_mask = np.zeros((p, p), dtype=bool)
    train_mask[pairs_train[:, 0], pairs_train[:, 1]] = True
    strict_mask = ~train_mask[pairs_test[:, 1], pairs_test[:, 0]]  # проверка отсутствия зеркала

    return ModularDataset(
        X_train=_pairs_to_onehot(pairs_train, p, device),
        Y_train=torch.from_numpy(y_train).to(device=device, dtype=torch.long),
        X_test=_pairs_to_onehot(pairs_test, p, device),
        Y_test=torch.from_numpy(y_test).to(device=device, dtype=torch.long),
        X_all=_pairs_to_onehot(pairs_all, p, device),
        Y_all=torch.from_numpy(y_all).to(device=device, dtype=torch.long),
        strict_test_mask=torch.from_numpy(strict_mask).to(device=device, dtype=torch.bool),
        pairs_train=pairs_train,
        pairs_test=pairs_test,
        p=p,
        alpha=alpha,
        operation=operation,
        split_seed=split_seed,
        symmetrize_split=symmetrize_split,
    )


# Это класс двухслойного MLP без смещений с квадратичной активацией (paper, code и U=V)
class ModularMLP(nn.Module):
    # Эта функция инициализирует слои, масштаб весов и параметризацию модели
    def __init__(
        self,
        p: int,
        width: int,
        parametrization: str = "code",
        tie_uv: bool = False,
        init_scale: float = 1.0,
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        if parametrization not in ("paper", "code"):
            raise ValueError(f"parametrization must be 'paper' or 'code', got '{parametrization}'")

        self.p = p
        self.width = width
        self.in_dim = 2 * p
        self.parametrization = parametrization
        self.tie_uv = tie_uv

        if parametrization == "paper":
            self.h_scale = 1.0 / math.sqrt(self.in_dim)  # нормировка из статьи
            self.out_scale = 1.0 / float(width)
            base_std = 1.0
        else:
            self.h_scale = 1.0
            self.out_scale = 1.0
            base_std = 0.5 / ((2.0 * width) ** (1.0 / 3.0))  # масштаб из кода

        std = base_std * float(init_scale)
        gen = torch.Generator().manual_seed(int(init_seed))

        if tie_uv:
            self.u_weight = nn.Parameter(torch.empty(width, p).normal_(0.0, std, generator=gen))  # общие веса U=V
            self.fc1 = None
        else:
            self.u_weight = None
            self.fc1 = nn.Linear(self.in_dim, width, bias=False)
            with torch.no_grad():
                self.fc1.weight.normal_(0.0, std, generator=gen)

        self.fc2 = nn.Linear(width, p, bias=False)
        with torch.no_grad():
            self.fc2.weight.normal_(0.0, std, generator=gen)

    # Эта функция делает прямой проход сети и возвращает логиты классов
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tie_uv:
            h1 = F.linear(x[:, : self.p] + x[:, self.p :], self.u_weight) * self.h_scale  # сумма входов U=V
        else:
            h1 = self.fc1(x) * self.h_scale
        return self.fc2(h1 * h1) * self.out_scale  # квадратичная активация

    # Эта функция извлекает копии матриц весов (U, V, W) в numpy
    @torch.no_grad()
    def get_uvw_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.tie_uv:
            U = self.u_weight.detach().cpu().numpy().copy()
            V = U.copy()
        else:
            w1 = self.fc1.weight.detach().cpu().numpy()
            U = w1[:, : self.p].copy()
            V = w1[:, self.p :].copy()
        W = self.fc2.weight.detach().cpu().numpy().copy()
        return U, V, W

    # Эта функция записывает переданные numpy-матрицы (U, V, W) обратно в модель
    @torch.no_grad()
    def set_uvw_from_numpy(self, U: np.ndarray, V: np.ndarray, W: np.ndarray) -> None:
        dev, dt = self.fc2.weight.device, self.fc2.weight.dtype
        if self.tie_uv:
            if not np.allclose(U, V, rtol=1e-5, atol=1e-6):
                raise ValueError("Cannot assign distinct U and V when tie_uv=True.")
            self.u_weight.copy_(torch.as_tensor(U, device=dev, dtype=dt))
        else:
            self.fc1.weight.copy_(torch.as_tensor(np.concatenate([U, V], axis=1), device=dev, dtype=dt))
        self.fc2.weight.copy_(torch.as_tensor(W, device=dev, dtype=dt))

    # Эта функция считает среднеквадратичную норму (RMS) весов первого и второго слоёв
    @torch.no_grad()
    def weight_rms(self) -> tuple[float, float]:
        U, V, W = self.get_uvw_numpy()
        w1 = np.concatenate([U, V], axis=1)
        return float(np.sqrt(np.mean(w1 ** 2))), float(np.sqrt(np.mean(W ** 2)))


# Эта функция собирает аналитическую косинусную модель Громова без обучения
def build_analytic_model(
    p: int,
    width: int,
    operation: str = "add",
    parametrization: str = "code",
    phase_seed: int = 0,
) -> ModularMLP:
    if operation not in OPERATION_COEFFS:
        raise ValueError(f"Unsupported operation '{operation}'.")
    a, b = OPERATION_COEFFS[operation]

    model = ModularMLP(p=p, width=width, parametrization=parametrization, init_seed=phase_seed)
    rng = np.random.default_rng(phase_seed)
    ks = np.arange(width, dtype=np.float64)[:, None]
    js = np.arange(p, dtype=np.float64)[None, :]

    phi1 = rng.uniform(0.0, 2.0 * np.pi, size=(width, 1))  # случайные фазы
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=(width, 1))
    phi3 = (phi1 + phi2).T  # фазовое условие

    amp = (2.0 / float(width)) ** (1.0 / 3.0) if parametrization == "code" else 1.0  # амплитуда весов
    U = amp * np.cos(2.0 * np.pi * ks * (a * js) / p + phi1)
    V = amp * np.cos(2.0 * np.pi * ks * (b * js) / p + phi2)
    W = amp * np.cos(-2.0 * np.pi * (js.T @ ks.T) / p - phi3)

    model.set_uvw_from_numpy(U.astype(np.float32), V.astype(np.float32), W.astype(np.float32))
    return model
