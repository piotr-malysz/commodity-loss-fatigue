"""Całki ze spreadem fazowym S_w w różnych jądrach (Laplace, Paul, DOG, Haar, Morlet) i ich backtest wobec σ₆₀."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import falki
from .dane import Panel, Segmentation
from .prognoza import Backtest, Features, _fit_spec, failure_labels, rolling_mean, verdict_of
from .spread import cs_alpha, cs_moments
from .teoria import drawdown_depth

Array = NDArray[np.float64]
ROTATION = np.exp(1j * np.pi / 4)
NAMES = {"morlet": "Morlet", "paul": "Paul", "dog": "DOG (kapelusz)", "haar": "Haar", "laplace": "Laplace"}


def scales_for(H: int) -> list[float]:
    return sorted({8.0, H / 2.0, float(H), 2.0 * H})


def phase_spread(panel: Panel, segmentation: Segmentation, *, rotate: bool = True, tanh: bool = True) -> tuple[NDArray, NDArray]:
    """Szereg S_w z momentów CS; `rotate` i `tanh` pozwalają wyłączyć obrót e^{iπ/4} i nieliniowość."""
    pairs = segmentation.pair_mask(panel.shape)
    beta, gamma = cs_moments(panel.high, panel.low, panel.close, overnight=True, valid=pairs)
    with np.errstate(invalid="ignore"):
        alpha = cs_alpha(beta, gamma)
    a = np.vstack([np.full((1, panel.shape[1]), np.nan), alpha])
    ok = np.isfinite(a)
    z = a * (ROTATION if rotate else 1.0)
    s = 2.0 * np.tanh(z / 2.0) if tanh else z
    return np.where(ok, s, 0.0), ok


def parkinson_sigma(panel: Panel, w: int = 60) -> Array:
    """Zmienność Parkinsona z okna `w` sesji."""
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(panel.high / panel.low) ** 2
    return np.sqrt(rolling_mean(hl, w, min_count=w // 2) / (4 * np.log(2)))


def integral_features(S: NDArray, alive: NDArray, H: int, kind: str, *, causal: bool = True) -> dict[str, Array]:
    """Cechy z przyczynowej całki S_w danym jądrem w skalach zależnych od H: log-energia i składowa wzdłuż osi obrotu."""
    periods = scales_for(H)
    W, c = falki.integral_transform(S, periods, kind, causal=causal)
    out: dict[str, Array] = {}
    for P, w, ci in zip(periods, W, c):
        win = int(max(P, 21))
        e = rolling_mean(np.where(alive, np.abs(w) ** 2 / ci, np.nan), win, min_count=win // 2)
        out[f"{kind}_lnE_{P:g}"] = np.log(e + 1e-14)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{kind}_kier_{P:g}"] = np.clip((w / ROTATION).real / np.sqrt(e * ci), -5, 5)
    hmax = max(falki.kernel(kind, P, causal=causal)[0].size for P in periods)
    hist = np.cumsum(alive, axis=0)
    return {k: np.where(alive & (hist > hmax), v, np.nan) for k, v in out.items()}


def run_integrals_backtest(
    panel: Panel, segmentation: Segmentation, f: Features, L: float, H: int, *, kinds=falki.KERNELS,
    step: int = 5, refit: int = 63, burn_in: int = 756, warmup: int = 260, ridge: float = 1.0,
    S: NDArray | None = None,
) -> Backtest:
    T, K = f.logp.shape
    D = float(drawdown_depth(L))
    origins = np.arange(warmup, T - H, step)
    Y = failure_labels(f, origins, H, D)
    if S is None:
        S, _ = phase_spread(panel, segmentation)
    alive = np.isfinite(f.logp)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = {"ln_sigma60": np.log(f.sigma60[origins]),
               "ln_sigma_hl": np.log(parkinson_sigma(panel)[origins])}
    specs: dict[str, tuple[str, ...]] = {}
    for kind in kinds:
        feats = integral_features(S, alive, H, kind)
        cov.update({k: v[origins] for k, v in feats.items()})
        specs[NAMES[kind]] = tuple(feats)
    valid = np.isfinite(Y) & np.all([np.isfinite(v) for v in cov.values()], axis=0)
    rows_o = np.broadcast_to(origins[:, None], Y.shape)[valid]
    y = Y[valid]
    C = {k: v[valid] for k, v in cov.items()}

    names = ("klimatologia", "logit σ", "logit σ_HL (diagnostyka)") + tuple(specs)
    preds = {m: np.full(y.size, np.nan) for m in names}
    for tau in range(burn_in, T - H, refit):
        test = (rows_o >= tau) & (rows_o < tau + refit)
        train = rows_o + H <= tau
        if not test.any() or train.sum() < 500 or y[train].sum() < 20:
            continue
        preds["klimatologia"][test] = y[train].mean()
        preds["logit σ"][test] = _fit_spec(C, y, ("ln_sigma60",), train, test, ridge)
        preds["logit σ_HL (diagnostyka)"][test] = _fit_spec(C, y, ("ln_sigma_hl",), train, test, ridge)
        for name, cols in specs.items():
            preds[name][test] = _fit_spec(C, y, cols, train, test, ridge)
    keep = np.isfinite(preds["klimatologia"])
    return Backtest(L=L, H=H, dates=f.dates[rows_o[keep]], y=y[keep],
                    p={m: v[keep] for m, v in preds.items()}, origin=rows_o[keep], step=step)


def rotation_check(panel: Panel, segmentation: Segmentation, H: int = 63, kind: str = "paul") -> dict:
    """Czy obrót e^{iπ/4} i tanh coś zmieniają: korelacje cech S_w z cechami samego α, udział nieliniowości, mediana |α|."""
    S, ok = phase_spread(panel, segmentation)
    A, _ = phase_spread(panel, segmentation, rotate=False, tanh=False)
    alive = ok | np.isfinite(panel.close)
    fs = integral_features(S, alive, H, kind)
    fa = integral_features(A.astype(complex) * ROTATION, alive, H, kind)
    fr = integral_features(A.astype(complex), alive, H, kind)
    out = {}
    for k in fs:
        m = np.isfinite(fs[k]) & np.isfinite(fr[k])
        out[k] = dict(
            corr_vs_alpha=float(np.corrcoef(fs[k][m], fr[k][m])[0, 1]) if "lnE" in k else
            float(np.corrcoef(fs[k][m], fa[k][m])[0, 1]),
        )
    absS = np.abs(S[ok])
    out["udzial_nieliniowy"] = float(np.mean(np.abs(np.abs(S[ok]) - np.abs(A[ok])) > 0.01 * np.maximum(np.abs(A[ok]), 1e-12)))
    out["mediana_|alfa|"] = float(np.median(np.abs(A[ok])))
    out["max_|S_w|"] = float(absS.max())
    return out


def format_report(bts: list[Backtest], rot: dict | None = None, split: int = 2017) -> str:
    n_cmp = sum(len([m for m in bt.p if m in NAMES.values()]) for bt in bts)
    level_b = 1 - 0.05 / max(n_cmp, 1)
    lines = ["INNE CAŁKI ZE SPREADEM FAZOWYM S_w = 2·tanh(α·e^{iπ/4}/2)", ""]
    if rot:
        lin = [v["corr_vs_alpha"] for k, v in rot.items() if isinstance(v, dict) and "lnE" in k]
        lines += ["Co wnosi obrót e^{iπ/4} i tanh (cechy z S_w vs z samego α, całka Paula, H = 63):",
                  f"  mediana |α| = {rot['mediana_|alfa|']:.4f} → tanh w reżimie liniowym; "
                  f"|S_w| różni się od |α| o > 1% w {rot['udzial_nieliniowy']:.4%} spółko-dni",
                  f"  korelacja energii z S_w i z samego α: min {min(lin):.6f} — obrót e^{{iπ/4}} nie zmienia informacji",
                  f"  największe |S_w| = {rot['max_|S_w|']:.2f}: tanh zaczyna ścinać dopiero przy |α| ≳ 0,3 — w praktyce nigdy", ""]
    for bt in bts:
        sc = bt.scores()
        lines += [f"  Zadanie: obsunięcie ≥ {bt.L:.0%} w ciągu {bt.H} sesji — {bt.y.size} prognoz "
                  f"({bt.dates.min().year}–{bt.dates.max().year}), częstość {bt.y.mean():.1%}",
                  f"  {'model':<26} {'log-loss':>9} {'skill LL':>9} {'AUC':>6}   vs logit σ: całość | do {split - 1} | od {split} | Bonferroni"]
        for m, r in sc.iterrows():
            row = f"  {m:<26} {r.log_loss:>9.4f} {r.skill_ll:>+9.1%} {r.auc:>6.3f}"
            if m not in ("klimatologia", "logit σ"):
                c = bt.compare(m, "logit σ")
                c1 = bt.compare(m, "logit σ", until=split)
                c2 = bt.compare(m, "logit σ", since=split)
                cb = bt.compare(m, "logit σ", level=level_b)
                row += (f"   {c['rel_gain']:+.1%} {verdict_of(c)} | {c1['rel_gain']:+.1%} | {c2['rel_gain']:+.1%}"
                        f" | {verdict_of(cb)}")
            lines.append(row)
        lines.append("")
    lines += [f"  Bonferroni: {n_cmp} porównań całek → przedział {level_b:.2%}; „LEPSZA” tylko, gdy cały przedział > 0.",
              "  logit σ_HL to diagnostyka (zakres dnia H/L), nie benchmark — wyjaśnia źródło ewentualnego zysku."]
    return "\n".join(lines)


def run(panel: Panel, segmentation: Segmentation, *, zadania=((0.10, 21), (0.10, 63), (0.20, 126)),
        step: int = 5, refit: int = 63, burn_in: int = 756, log=print) -> tuple[list[Backtest], str]:
    from .prognoza import build_features
    f = build_features(panel, segmentation)
    S, _ = phase_spread(panel, segmentation)
    bts = []
    for L, H in zadania:
        log(f"▸ backtest całek L={L:.0%} H={H} …")
        bts.append(run_integrals_backtest(panel, segmentation, f, L, H, step=step, refit=refit,
                                          burn_in=burn_in, S=S))
    rot = rotation_check(panel, segmentation)
    return bts, format_report(bts, rot)
