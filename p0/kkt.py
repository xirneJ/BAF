"""P0 hard-constraint solver, KKT certificate and bound-state machine (CPU).

Frozen definitions (v3.14):
    min_u  0.5*||u||^2
    s.t.   g_D^T (g0+u) >= m_D,  g_I^T (g0+u) >= m_I

Layers are kept separate:
1. classification  : SVD/QR of A=[gD,gI] only (near_zero / near_rank / well_cond);
2. hard solve      : candidate construction + original-constraint back-substitution
                     + minimum-norm selection among *certified* candidates;
3. KKT certification: exists lambda>=0 with stationarity and complementary
                     slackness. A numerical failure is only
                     ``not_confirmed(numerical)``, never "not optimal".

Also implements:
- exact collinear analytic solutions (same/opposite direction),
- exact zero-gradient feasibility criteria,
- non-unique multiplier handling (existence check, not a single pseudoinverse),
- u=0 boundary (feasible u=0 is the unique minimum-norm solution),
- the five bound states and clipping re-verification.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from .numerics import as64, stable_norm, svd_classify

_TAU_FLOOR = 10.0 * torch.finfo(torch.float64).eps


def _dot(a, b) -> float:
    return float(torch.dot(a, b).item())


def _feasibility(
    u,
    gD,
    gI,
    g0,
    mD: float,
    mI: float,
    *,
    eps_g_abs: float = 1e-12,
    tol_rel: float = 1e-8,
) -> Dict:
    qD = _dot(gD, g0 + u) - mD
    qI = _dot(gI, g0 + u) - mI
    S_D = max(abs(mD), abs(_dot(gD, g0)), float(torch.linalg.vector_norm(gD) * torch.linalg.vector_norm(g0)), eps_g_abs ** 2)
    S_I = max(abs(mI), abs(_dot(gI, g0)), float(torch.linalg.vector_norm(gI) * torch.linalg.vector_norm(g0)), eps_g_abs ** 2)
    ok = (qD >= -tol_rel * S_D) and (qI >= -tol_rel * S_I)
    return {
        "qD": qD,
        "qI": qI,
        "S_D": S_D,
        "S_I": S_I,
        "feasible": bool(ok),
    }


def kkt_certificate(
    u,
    gD,
    gI,
    g0,
    mD: float,
    mI: float,
    *,
    eps_g_abs: float = 1e-12,
    tol_rel: float = 1e-8,
    eps_lambda: float = 1e-10,
    tol_res: float = 1e-8,
) -> Dict:
    """Check primal feasibility + existence of a KKT multiplier pair.

    Numerical failure returns ``not_confirmed(numerical)``. Only an explicit
    mathematical argument (not implemented here for real data) could return
    ``established_non_optimal``.
    """
    u = as64(u)
    gD = as64(gD)
    gI = as64(gI)
    g0 = as64(g0)
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)
    feas = _feasibility(u, gD, gI, g0, mD, mI, eps_g_abs=eps_g_abs, tol_rel=tol_rel)
    out = {
        "status": "not_confirmed",
        "reason": "not_run",
        "feasible": feas["feasible"],
        "active_set": None,
        "lambdas": None,
        "slacks": {"D": feas["qD"], "I": feas["qI"]},
        "feasibility": feas,
    }
    if not feas["feasible"]:
        out["reason"] = "candidate_not_feasible"
        return out

    scale_u = max(float(torch.linalg.vector_norm(u).item()), float(max(nD.item(), nI.item())), eps_g_abs)
    a = float(torch.dot(gD, gD).item())
    b = float(torch.dot(gI, gI).item())
    c = _dot(gD, gI)

    active_tol_D = tol_rel * max(feas["S_D"], 1e-300)
    active_tol_I = tol_rel * max(feas["S_I"], 1e-300)
    res_tol = tol_res * max(scale_u, 1e-300)

    # u == 0 (numerical): feasible u=0 is the unique minimum-norm solution.
    if float(torch.linalg.vector_norm(u).item()) <= tol_res * max(scale_u, 1e-300):
        out.update(
            status="certified",
            reason="u_zero_feasible",
            active_set=(),
            lambdas=(0.0, 0.0),
        )
        return out

    det = a * b - c * c
    det_tol = 1e-12 * max(a * b, 1e-300)
    dependent = abs(det) <= det_tol or a <= eps_g_abs or b <= eps_g_abs

    def _try(active: Tuple[str, ...], lamD: float, lamI: float, resid: torch.Tensor) -> bool:
        if lamD < -eps_lambda or lamI < -eps_lambda:
            return False
        if float(torch.linalg.vector_norm(resid).item()) > res_tol:
            return False
        # complementary slackness: non-zero multipliers require active constraints
        if lamD > eps_lambda and abs(feas["qD"]) > active_tol_D:
            return False
        if lamI > eps_lambda and abs(feas["qI"]) > active_tol_I:
            return False
        out.update(
            status="certified",
            reason="kkt_certificate",
            active_set=tuple(active),
            lambdas=(float(lamD), float(lamI)),
        )
        return True

    # active-set enumeration of the multiplier existence problem
    # A = {}  (only possible if u == 0, handled above)
    # A = {D}, {I}, {D,I}
    if (abs(feas["qD"]) <= active_tol_D) and (abs(feas["qI"]) > active_tol_I):
        # D active, I not active => lambda_I = 0
        if a > 0:
            lamD = _dot(gD, u) / a
            resid = lamD * gD - u
            if _try(("D",), lamD, 0.0, resid):
                return out
    if (abs(feas["qI"]) <= active_tol_I) and (abs(feas["qD"]) > active_tol_D):
        if b > 0:
            lamI = _dot(gI, u) / b
            resid = lamI * gI - u
            if _try(("I",), 0.0, lamI, resid):
                return out

    if (abs(feas["qD"]) <= active_tol_D) and (abs(feas["qI"]) <= active_tol_I):
        if not dependent:
            G = torch.tensor([[a, c], [c, b]], dtype=torch.float64)
            rhs = torch.tensor([_dot(gD, u), _dot(gI, u)], dtype=torch.float64)
            try:
                lam = torch.linalg.solve(G, rhs)
            except Exception:
                lam = torch.linalg.lstsq(G, rhs).solution
            lamD, lamI = float(lam[0].item()), float(lam[1].item())
            resid = lamD * gD + lamI * gI - u
            if _try(("D", "I"), lamD, lamI, resid):
                return out
        else:
            # dependent gradients: multiplier pair may be non-unique; check
            # existence of a non-negative pair (do NOT trust one pinv result).
            if a > 0:
                gamma = float(torch.sqrt(torch.tensor(b, dtype=torch.float64)) / torch.sqrt(torch.tensor(a, dtype=torch.float64)))
                same_dir = c >= 0.0
                if same_dir:
                    t = _dot(gD, u) / a
                    cand = [(t, 0.0)] if t >= 0 else []
                    resid = t * gD - u
                else:
                    t = _dot(gD, u) / a
                    cand = [(max(t, 0.0), max(-t / max(gamma, 1e-300), 0.0))]
                    resid = t * gD - u
                for lamD, lamI in cand:
                    if _try(("D", "I"), lamD, lamI, resid):
                        return out
    out["reason"] = "no_numeric_certificate"
    return out


def _collinear_candidate(e, other, g0, m_e: float, m_o: float):
    """Analytic min-norm solution for exact collinearity.

    ``e`` is the base gradient, ``other = +gamma*e`` or ``other = -gamma*e``.
    Returns ``(u, infeasible_math, info)``. Only valid for exact collinearity.
    """
    ne, _ = stable_norm(e)
    no, _ = stable_norm(other)
    if ne.item() == 0 or no.item() == 0:
        return None, False, {"reason": "zero_gradient"}
    gamma = float(no.item() / ne.item())
    a = float(torch.dot(e, e).item())
    same = _dot(e, other) >= 0.0
    if same:
        L = max(m_e - (1.0 + gamma) * a, m_o / gamma - (1.0 + gamma) * a)
        z = max(0.0, L)
        u = (z / a) * e
        return u, False, {"kind": "same", "gamma": gamma, "L": L}
    L = m_e - (1.0 - gamma) * a
    U = -m_o / gamma - (1.0 - gamma) * a
    if L > U:
        return None, True, {"kind": "opposite", "gamma": gamma, "L": L, "U": U}
    if L <= 0.0 <= U:
        return torch.zeros_like(e), False, {"kind": "opposite", "gamma": gamma, "L": L, "U": U}
    if L > 0.0:
        return (L / a) * e, False, {"kind": "opposite", "gamma": gamma, "L": L, "U": U}
    return (U / a) * e, False, {"kind": "opposite", "gamma": gamma, "L": L, "U": U}


def _rank1_candidate(gD, gI, g0, mD: float, mI: float):
    """Rank-1 candidate for near-rank-deficient data; must be back-substituted."""
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)
    if nD.item() >= nI.item():
        return _collinear_candidate(gD, gI, g0, mD, mI)
    return _collinear_candidate(gI, gD, g0, mI, mD)


def _active_set_candidates(gD, gI, g0, mD: float, mI: float, *, eps_g_abs: float):
    """All hard active-set candidates (independent/near-independent case)."""
    gD = as64(gD)
    gI = as64(gI)
    g0 = as64(g0)
    a = float(torch.dot(gD, gD).item())
    b = float(torch.dot(gI, gI).item())
    c = _dot(gD, gI)
    rD = mD - _dot(gD, g0)
    rI = mI - _dot(gI, g0)
    cands: List[Tuple[torch.Tensor, Dict]] = []
    zero = torch.zeros_like(gD)
    cands.append((zero, {"active_set": (), "lambdas": (0.0, 0.0)}))
    if a > eps_g_abs:
        lamD = rD / a
        if lamD >= 0.0:
            cands.append((lamD * gD, {"active_set": ("D",), "lambdas": (lamD, 0.0)}))
    if b > eps_g_abs:
        lamI = rI / b
        if lamI >= 0.0:
            cands.append((lamI * gI, {"active_set": ("I",), "lambdas": (0.0, lamI)}))
    det = a * b - c * c
    det_tol = 1e-12 * max(a * b, 1e-300)
    sol = None
    if abs(det) > det_tol:
        G = torch.tensor([[a, c], [c, b]], dtype=torch.float64)
        rhs = torch.tensor([rD, rI], dtype=torch.float64)
        try:
            lam = torch.linalg.solve(G, rhs)
        except Exception:
            lam = torch.linalg.lstsq(G, rhs).solution
        if float(lam[0].item()) >= 0.0 and float(lam[1].item()) >= 0.0:
            sol = float(lam[0].item()) * gD + float(lam[1].item()) * gI
            cands.append((sol, {"active_set": ("D", "I"), "lambdas": (float(lam[0]), float(lam[1]))}))
    else:
        # dependent/near-dependent: both-active candidate from the analytic form,
        # verified against the original constraints later.
        u, infeasible, info = _collinear_candidate(gD, gI, g0, mD, mI)
        if (not infeasible) and u is not None:
            cands.append((u, {"active_set": ("D", "I"), "lambdas": None, "info": info}))
        else:
            # near-dependent but not exact: least-squares candidate
            G = torch.tensor([[a, c], [c, b]], dtype=torch.float64)
            rhs = torch.tensor([rD, rI], dtype=torch.float64)
            lam = torch.linalg.lstsq(G, rhs).solution
            u = lam[0] * gD + lam[1] * gI
            cands.append((u, {"active_set": ("D", "I"), "lambdas": None, "info": "lstsq"}))
    return cands


def solve_hard_constraints(
    gD,
    gI,
    g0,
    mD: float,
    mI: float,
    *,
    eps_g_abs: float = 1e-12,
    tau_rank: float = 1e-8,
    tau_floor: float = _TAU_FLOOR,
    tau_consistency: float = 1e-6,
    tol_rel: float = 1e-8,
    tol_res: float = 1e-8,
    eps_lambda: float = 1e-10,
    debug_gram_inconsistent: bool = False,
    exact_collinear: bool = False,
) -> Dict:
    """Full hard-constraint solve: classification -> candidate -> certificate."""
    gD = as64(gD)
    gI = as64(gI)
    g0 = as64(g0)
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)

    out = {
        "branch": None,
        "status": "not_confirmed",
        "infeasible_math": False,
        "certified": False,
        "u": None,
        "lambdas": None,
        "candidate_feasible": False,
        "classification": None,
        "flags": {},
        "notes": [],
    }

    # --- exact zero-gradient cases (v3.10 / v3.14) ---
    zeroD = bool(torch.all(gD == 0).item())
    zeroI = bool(torch.all(gI == 0).item())
    if zeroD or zeroI:
        out["branch"] = "zero_gradient"
        if zeroD and zeroI:
            feasible = (mD <= 0.0) and (mI <= 0.0)
            if not feasible:
                out.update(infeasible_math=True, status="infeasible_math")
                out["notes"].append("both gradients exact zero with positive margin")
                return out
            u = torch.zeros_like(gD)
        elif zeroD:
            feasible = mD <= 0.0
            if not feasible:
                out.update(infeasible_math=True, status="infeasible_math")
                out["notes"].append("gD=0 and mD>0")
                return out
            b = float(torch.dot(gI, gI).item())
            rI = mI - _dot(gI, g0)
            t = max(0.0, rI / b) if b > 0 else 0.0
            u = t * gI
        else:
            feasible = mI <= 0.0
            if not feasible:
                out.update(infeasible_math=True, status="infeasible_math")
                out["notes"].append("gI=0 and mI>0")
                return out
            a = float(torch.dot(gD, gD).item())
            rD = mD - _dot(gD, g0)
            t = max(0.0, rD / a) if a > 0 else 0.0
            u = t * gD
        cert = kkt_certificate(
            u, gD, gI, g0, mD, mI,
            eps_g_abs=eps_g_abs, tol_rel=tol_rel,
            eps_lambda=eps_lambda, tol_res=tol_res,
        )
        out.update(
            u=u,
            lambdas=cert["lambdas"],
            certified=(cert["status"] == "certified"),
            status="certified" if cert["status"] == "certified" else "not_confirmed",
            candidate_feasible=bool(cert["feasible"]),
        )
        return out

    # --- exact collinear (only when the caller asserts a constructed input) ---
    # Real data is classified by SVD/QR; a float det==0 check is NOT used as an
    # "exact collinearity" test (v3.14).
    if exact_collinear:
        out["branch"] = "exact_collinear"
        u, infeasible, info = _collinear_candidate(gD, gI, g0, mD, mI)
        if infeasible:
            out.update(infeasible_math=True, status="infeasible_math")
            out["notes"].append("exact opposite collinearity with L>U")
            return out
        cert = kkt_certificate(
            u, gD, gI, g0, mD, mI,
            eps_g_abs=eps_g_abs, tol_rel=tol_rel,
            eps_lambda=eps_lambda, tol_res=tol_res,
        )
        out.update(
            u=u,
            lambdas=cert["lambdas"],
            certified=(cert["status"] == "certified"),
            status="certified" if cert["status"] == "certified" else "not_confirmed",
            candidate_feasible=bool(cert["feasible"]),
            flags={"collinear": info},
        )
        return out

    # --- SVD/QR-primary classification ---
    svd = svd_classify(
        gD, gI,
        eps_g_abs=eps_g_abs,
        tau_rank=tau_rank,
        tau_floor=tau_floor,
        tau_consistency=tau_consistency,
    )
    out["classification"] = svd["classification"]
    out["flags"] = {
        "absolute_near_rank_deficient": svd["absolute_near_rank_deficient"],
        "ratio_near_rank_deficient": svd["ratio_near_rank_deficient"],
        "near_rank_deficient": svd["near_rank_deficient"],
        "precision_floor_flag": svd["precision_floor_flag"],
        "rank_deficient_below_precision_floor": svd[
            "rank_deficient_below_precision_floor"
        ],
        "gram_svd_inconsistent": svd["gram_svd_inconsistent"],
        "debug_gram_inconsistent": bool(debug_gram_inconsistent),
    }

    if svd["classification"] == "near_zero":
        out["branch"] = "near_zero_numeric"
        out["notes"].append(
            "numerical near-zero gradients; not treated as mathematical zero; "
            "hard solve unconfirmed"
        )
        return out

    # candidates: rank-1 candidate for near-rank, then full 2D active set
    cands: List[Tuple[torch.Tensor, Dict]] = []
    if svd["classification"] == "near_rank_deficient":
        out["branch"] = "near_rank_deficient"
        u1, infeasible, info = _rank1_candidate(gD, gI, g0, mD, mI)
        if infeasible:
            # The rank-1 formula is only a *candidate generator* here; its
            # "infeasible" flag does NOT prove mathematical infeasibility for
            # near-collinear data. Continue with 2D candidates.
            out["notes"].append(
                "rank-1 candidate generator reports infeasible; continuing with 2D solve"
            )
        elif u1 is not None:
            cands.append((u1, {"active_set": ("D", "I"), "lambdas": None, "info": info}))
        if debug_gram_inconsistent or svd["gram_svd_inconsistent"]:
            out["notes"].append(
                "Gram/SVD inconsistency or debug injection: hard result stays "
                "not_confirmed unless recomputation certifies it"
            )
    else:
        out["branch"] = "well_conditioned"

    cands.extend(_active_set_candidates(gD, gI, g0, mD, mI, eps_g_abs=eps_g_abs))

    best = None
    best_cert = None
    for u, meta in cands:
        feas = _feasibility(u, gD, gI, g0, mD, mI, eps_g_abs=eps_g_abs, tol_rel=tol_rel)
        if not feas["feasible"]:
            continue
        cert = kkt_certificate(
            u, gD, gI, g0, mD, mI,
            eps_g_abs=eps_g_abs, tol_rel=tol_rel,
            eps_lambda=eps_lambda, tol_res=tol_res,
        )
        if cert["status"] != "certified":
            # keep as feasible (uncertified) fallback candidate
            if best is None or float(torch.linalg.vector_norm(u).item()) < float(
                torch.linalg.vector_norm(best).item()
            ):
                best = u
            continue
        norm = float(torch.linalg.vector_norm(u).item())
        if best_cert is None or norm < float(torch.linalg.vector_norm(best_cert).item()):
            best_cert = u
            best = u
            out["lambdas"] = cert["lambdas"]
            out["notes"].append(f"certified active_set={cert['active_set']}")

    if best_cert is not None:
        if debug_gram_inconsistent:
            out.update(
                u=best,
                candidate_feasible=True,
                certified=False,
                status="not_confirmed",
            )
            out["notes"].append(
                "debug_gram_inconsistent=True: certificate downgraded to "
                "not_confirmed(numerical) until stable recomputation"
            )
            return out
        out.update(
            u=best_cert,
            candidate_feasible=True,
            certified=True,
            status="certified",
        )
        return out

    if best is not None:
        out["u"] = best
        out["candidate_feasible"] = True
        out["notes"].append("found feasible candidate but no KKT certificate")
    else:
        out["notes"].append("no feasible candidate found; not mathematically proven infeasible")
    return out


# ---------------------------------------------------------------------------
# bound-state machine (five states, v3.14)
# ---------------------------------------------------------------------------
def classify_bound_state(
    *,
    infeasible_math: bool,
    certified: bool,
    norm_u_hard: Optional[float],
    B: float,
    bound_feasible_candidate_norm: Optional[float] = None,
    tol: float = 1e-12,
) -> str:
    """Five frozen states; ``B = rho*||g0||``."""
    if infeasible_math:
        return "infeasible_math"
    if certified:
        if norm_u_hard is None:
            return "bound_unknown"
        return "feasible_math_ok" if norm_u_hard <= B + tol else "bound_constrained_infeasible"
    if bound_feasible_candidate_norm is not None and bound_feasible_candidate_norm <= B + tol:
        return "bound_feasible_uncertified"
    return "bound_unknown"


def clip_to_bound(u, B: float):
    u = as64(u)
    norm = float(torch.linalg.vector_norm(u).item())
    if norm <= B:
        return u, False
    if norm == 0:
        return u, False
    return u * (B / norm), True


def clip_and_verify(
    u,
    gD,
    gI,
    g0,
    mD: float,
    mI: float,
    B: float,
    *,
    eps_g_abs: float = 1e-12,
    tol_rel: float = 1e-8,
) -> Dict:
    """Clip to the compensation bound and re-substitute the original constraints.

    A clipped vector that violates the original constraints is
    ``clipped_infeasible`` and must not be reported as hard-feasible or optimal.
    """
    u_clip, clipped = clip_to_bound(u, B)
    feas = _feasibility(
        u_clip, gD, gI, g0, mD, mI, eps_g_abs=eps_g_abs, tol_rel=tol_rel
    )
    return {
        "u": u_clip,
        "clipped": bool(clipped),
        "feasible": feas["feasible"],
        "slacks": {"D": feas["qD"], "I": feas["qI"]},
        "status": "clipped_feasible" if feas["feasible"] else "clipped_infeasible",
    }
