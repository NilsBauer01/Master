# %% Modell-Engine
# =============================================================================
# MODELL-ENGINE: Berichterstattung und Manipulation im Gleichgewicht
# -----------------------------------------------------------------------------
# Umsetzung exakt nach Kapitel "Berichterstattung und Manipulation im
# Gleichgewicht" (Annahmen, Lemmata, Propositionen, Hauptsatz). Jede Formel
# ist mit der Gleichungs-/Lemma-Referenz des Dokuments kommentiert.
#
# Primitive Parameter (Annahmen gm:ass:typen, gm:ass:regime, gm:ass:pruefung):
#   beta in (0,1), v_H > v_L > 0, c > 0, 0 < eps < alpha < 1, sigma >= 0
# Strategien (Def. gm:def:strategien): gamma, lam, q in [0,1]
#
# Einzige numerische Zutat, die nicht im Dokument steht: eine Toleranz TOL
# für Gleichheitsvergleiche von Gleitkommazahlen (z. B. c = Delta v für
# Klasse III). Sie verändert das Modell nicht, sondern macht exakte
# Randfälle mit Gleitkommaarithmetik überhaupt prüfbar.
# =============================================================================
import math
from dataclasses import dataclass, field

TOL = 1e-10  # relative Toleranz für Rand-/Gleichheitsfälle


def _tol(*vals):
    return TOL * max(1.0, *[abs(v) for v in vals])


def _le(a, b):  # a <= b (mit Gleitkommatoleranz)
    return a <= b + _tol(a, b)


def _lt(a, b):  # a < b  (strikt, außerhalb der Toleranz)
    return a < b - _tol(a, b)


def _eq(a, b):
    return abs(a - b) <= _tol(a, b)


# -----------------------------------------------------------------------------
# Parameter und Zulässigkeitsprüfung
# -----------------------------------------------------------------------------
@dataclass
class Parameter:
    beta: float = 0.5
    v_L: float = 1.0
    v_H: float = 2.0
    c: float = 0.3
    eps: float = 0.1
    alpha: float = 0.6
    sigma: float = 0.2

    @property
    def dv(self):  # Delta v = v_H - v_L  (Annahme gm:ass:typen)
        return self.v_H - self.v_L

    def kopie(self, **aend):
        d = dict(self.__dict__)
        d.update(aend)
        return Parameter(**d)


def pruefe_parameter(p):
    """Gibt eine Liste von Verletzungen der Modellannahmen zurück (leer = zulässig)."""
    f = []
    if not (0.0 < p.beta < 1.0):
        f.append("β muss in (0,1) liegen (Annahme Projekttypen).")
    if not (p.v_L > 0.0):
        f.append("v_L muss strikt positiv sein (v_H > v_L > 0).")
    if not (p.v_H > p.v_L):
        f.append("v_H muss strikt größer als v_L sein (Δv > 0).")
    if not (p.c > 0.0):
        f.append("Die Regimekosten c müssen strikt positiv sein (c > 0).")
    if not (p.eps > 0.0):
        f.append("ε muss strikt positiv sein (0 < ε).")
    if not (p.alpha < 1.0):
        f.append("α muss strikt kleiner als 1 sein (α < 1).")
    if not (p.eps < p.alpha):
        f.append("Annahme Prüftechnologie verletzt: ε < α erforderlich "
                 "(negativer Bericht bei Manipulation häufiger als bei Typ H).")
    if not (p.sigma >= 0.0):
        f.append("Die Sanktion σ darf nicht negativ sein (σ ≥ 0).")
    return f


# -----------------------------------------------------------------------------
# Bayes-Preise für beliebige Strategien + pessimistische Konvention
# (Lemma gm:lem:gemeinsam, gm:lem:erreichbar, Prop. gm:prop:preise,
#  Def. gm:def:ppbe / Bem. gm:rem:reichweite)
# -----------------------------------------------------------------------------
def gemeinsame_wkeiten(p, gamma, lam, q):
    b, e, a = p.beta, p.eps, p.alpha
    return {
        "H_A": b * (1 - gamma),
        "L_A": (1 - b) * (1 - lam),
        "H_B+": b * gamma * (1 - e),
        "L_B+": (1 - b) * lam * q * (1 - a),                 # nur (L,B,1,+)
        "H_B-": b * gamma * e,
        "L0_B-": (1 - b) * lam * (1 - q),                    # (L,B,0,-)
        "L1_B-": (1 - b) * lam * q * a,                      # (L,B,1,-)
    }


def preise(p, gamma, lam, q):
    """Bayes-Preise an erreichten Historien, v_L an unerreichten (pessimistisch)."""
    j = gemeinsame_wkeiten(p, gamma, lam, q)
    pr_A = j["H_A"] + j["L_A"]                               # (gm:eq:probA)
    pr_P = j["H_B+"] + j["L_B+"]                             # (gm:eq:probplus)
    pr_M = j["H_B-"] + j["L0_B-"] + j["L1_B-"]               # (gm:eq:probminus)
    mu_A = j["H_A"] / pr_A if pr_A > 0 else 0.0
    mu_P = j["H_B+"] / pr_P if pr_P > 0 else 0.0
    mu_M = j["H_B-"] / pr_M if pr_M > 0 else 0.0
    P_A = p.v_L + p.dv * mu_A                                # (gm:eq:preisbelief)
    P_P = p.v_L + p.dv * mu_P
    P_M = p.v_L + p.dv * mu_M
    return dict(mu_A=mu_A, mu_P=mu_P, mu_M=mu_M, P_A=P_A, P_P=P_P, P_M=P_M,
                pr_A=pr_A, pr_P=pr_P, pr_M=pr_M,
                erreicht_A=pr_A > 0, erreicht_P=pr_P > 0, erreicht_M=pr_M > 0)


def anreize(p, P_A, P_P, P_M):
    """Erwartete Nutzen (Lemma gm:lem:auszahlungen), Delta_m (gm:eq:Deltam),
    Regimevorteile (gm:eq:Gamma), S_0, S_1 (Prop. gm:prop:sc)."""
    a, e, s, c = p.alpha, p.eps, p.sigma, p.c
    U_HA = P_A                                               # (gm:eq:UHA)
    U_HB = (1 - e) * P_P + e * P_M - c                       # (gm:eq:UHB)
    U_LA = P_A                                               # (gm:eq:ULA)
    U_LB0 = P_M - c                                          # (gm:eq:ULB0)
    U_LB1 = (1 - a) * P_P + a * (P_M - s) - c                # (gm:eq:ULB1)
    D_m = (1 - a) * (P_P - P_M) - a * s                      # (gm:eq:Deltam)
    U_LB = P_M - c + max(0.0, D_m)                           # (gm:eq:ULB)
    dP = P_P - P_M
    return dict(U_HA=U_HA, U_HB=U_HB, U_LA=U_LA, U_LB0=U_LB0, U_LB1=U_LB1,
                U_LB=U_LB, Delta_m=D_m, Gamma_H=U_HB - U_HA, Gamma_L=U_LB - U_LA,
                Gamma_L0=U_LB0 - U_LA, Gamma_L1=U_LB1 - U_LA,
                S0=(1 - e) * dP, S1=(a - e) * dP + a * s, Delta_P=dP)


def ist_beste_antwort(wert, vorteil, skala):
    """Beste-Antwort-Korrespondenz (gm:eq:BRq, gm:eq:BRregime) für eine
    Wahrscheinlichkeit 'wert' bei Vorteil 'vorteil' der Handlung mit Wert 1."""
    t = 1e-8 * max(1.0, skala)
    if vorteil > t:
        return abs(wert - 1.0) <= 1e-9
    if vorteil < -t:
        return abs(wert) <= 1e-9
    return -1e-12 <= wert <= 1 + 1e-12


def pruefe_pbe(p, gamma, lam, q):
    """Unabhängiger Prüfer: Ist (gamma, lam, q) mit Bayes-/pessimistischen
    Preisen ein pessimistisch gestütztes PBE? (Def. gm:def:pbe, gm:def:ppbe)"""
    pr = preise(p, gamma, lam, q)
    an = anreize(p, pr["P_A"], pr["P_P"], pr["P_M"])
    sk = p.v_H
    ok_q = ist_beste_antwort(q, an["Delta_m"], sk)
    ok_g = ist_beste_antwort(gamma, an["Gamma_H"], sk)
    ok_l = ist_beste_antwort(lam, an["Gamma_L"], sk)
    return dict(ok=ok_q and ok_g and ok_l, ok_q=ok_q, ok_gamma=ok_g, ok_lambda=ok_l,
                **pr, **an)


# -----------------------------------------------------------------------------
# Hilfsfunktionen für gamma = 1, lambda > 0 (Def. gm:def:hilfs)
# -----------------------------------------------------------------------------
def delta_(p):                                               # (gm:eq:delta)
    return p.alpha * p.sigma / (1 - p.alpha)


def xbar_(p):
    return (1 - p.beta) / p.beta


def n_plus(p, x, q):                                         # (gm:eq:nplus)
    return (1 - p.alpha) * x * q


def n_minus(p, x, q):                                        # (gm:eq:nminus)
    return x * (1 - (1 - p.alpha) * q)


def mu_plus(p, x, q):                                        # (gm:eq:muplus123)
    return (1 - p.eps) / ((1 - p.eps) + n_plus(p, x, q))


def mu_minus(p, x, q):                                       # (gm:eq:muminus123)
    return p.eps / (p.eps + n_minus(p, x, q))


def Delta_m_xq(p, x, q):                                     # (gm:eq:Deltam-xq)
    return (1 - p.alpha) * (p.dv * (mu_plus(p, x, q) - mu_minus(p, x, q)) - delta_(p))


def _bisektion(f, lo, hi, it=200):
    flo = f(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def q_hat_numerisch(p, x):
    """Lemma gm:lem:qhat – numerisch (Bisektion), unabhängig von Closed Forms."""
    d0, d1 = Delta_m_xq(p, x, 0.0), Delta_m_xq(p, x, 1.0)
    if d0 <= 0:
        return 0.0
    if d1 >= 0:
        return 1.0
    return _bisektion(lambda q: Delta_m_xq(p, x, q), 0.0, 1.0)


def W_hat_numerisch(p, x):                                   # (gm:eq:What)
    q = q_hat_numerisch(p, x)
    return p.v_L + p.dv * mu_minus(p, x, q) + max(0.0, Delta_m_xq(p, x, q))


def x_von_c_numerisch(p):
    """Löst W_hat(x) = v_L + c auf x > 0 (Lemma gm:lem:xc) numerisch."""
    if p.c >= p.dv:
        return None
    f = lambda x: W_hat_numerisch(p, x) - (p.v_L + p.c)    # streng fallend
    lo, hi = 1e-14, 1.0
    while f(hi) > 0:
        hi *= 2.0
        if hi > 1e14:
            return None
    return _bisektion(f, lo, hi)


# -----------------------------------------------------------------------------
# Kennzahlen (Def. gm:def:kennzahlen, Lemma gm:lem:cbar)
# -----------------------------------------------------------------------------
def kennzahlen(p):
    b, e, a, dv, s = p.beta, p.eps, p.alpha, p.dv, p.sigma
    dl = delta_(p)
    xb = xbar_(p)
    rho = a * (1 - e) / ((1 - a) * e)
    pi = (1 - b) * dv
    mu0m = b * e / (b * e + 1 - b)                           # mu_bar_0^-
    mu1p = b * (1 - e) / (b * (1 - e) + (1 - b) * (1 - a))   # mu_bar_1^+
    mu1m = b * e / (b * e + (1 - b) * a)                     # mu_bar_1^-
    d0 = (1 - b) * dv / (1 - b + b * e)
    d1 = b * (1 - b) * (a - e) * dv / ((b * (1 - e) + (1 - b) * (1 - a)) * (b * e + (1 - b) * a))
    # Lemma gm:lem:cbar – drei Fälle (Randfälle: delta=d0 -> Fall 1, delta=d1 -> Fall 2)
    if _le(d0, dl):
        fall, q_pool = "Va", 0.0
        cbar = dv * mu0m
    elif _le(dl, d1):
        fall, q_pool = "Vc", 1.0
        cbar = dv * ((1 - a) * mu1p + a * mu1m) - a * s
    else:
        fall = "Vb"
        cbar = 0.5 * (b * dv - dl + math.sqrt((b * dv - dl) ** 2 + 4 * b * e * dv * dl))
        q_pool = b * (1 - e) * (dv - cbar - dl) / ((1 - a) * (1 - b) * (cbar + dl))
    c = p.c
    Omega = None
    if 0 < c < dv - dl and not _eq(c + dl, dv):
        Omega = (c + dl) * (dv - c) / (c * (dv - c - dl))
    return dict(delta=dl, xbar=xb, rho=rho, pi=pi, mu0m=mu0m, mu1p=mu1p, mu1m=mu1m,
                d0=d0, d1=d1, cbar=cbar, fall_V=fall, q_pool=q_pool, Omega=Omega)


def x_von_c(p, k=None):
    """Lemma gm:lem:xc – geschlossene Form; liefert (x, q_hat, Fall, mu+, mu-)."""
    k = k or kennzahlen(p)
    b, e, a, dv, s, c = p.beta, p.eps, p.alpha, p.dv, p.sigma, p.c
    dl = k["delta"]
    if not (0 < c < dv):
        return None
    if _le(dv, c + dl):                                      # Fall (a): c+delta >= dv
        x = e * (dv - c) / c
        return dict(x=x, q=0.0, fall="a", mu_P=1.0, mu_M=c / dv)
    Om = (c + dl) * (dv - c) / (c * (dv - c - dl))
    rho = k["rho"]
    if Om > rho and not _eq(Om, rho):                        # Fall (b)
        eta_p = (1 - e) * (dv - c - dl) / (c + dl)
        eta_m = e * (dv - c) / c
        x = eta_p + eta_m
        q = eta_p / ((1 - a) * x)
        return dict(x=x, q=q, fall="b", mu_P=(c + dl) / dv, mu_M=c / dv,
                    eta_p=eta_p, eta_m=eta_m)
    # Fall (c): Omega <= rho, q = 1, positive Lösung von (gm:eq:quadratisch)
    A = (c + a * s) * a * (1 - a)
    B = (c + a * s) * (a * (1 - e) + e * (1 - a)) - dv * a * (1 - a)
    C = -(dv - c - a * s) * e * (1 - e)
    disk = B * B - 4 * A * C
    r = math.sqrt(disk)
    x = (-B + r) / (2 * A) if B <= 0 else (-2 * C) / (B + r)   # numerisch stabil
    return dict(x=x, q=1.0, fall="c", mu_P=(1 - e) / ((1 - e) + (1 - a) * x),
                mu_M=e / (e + a * x))


# -----------------------------------------------------------------------------
# Gleichgewichtsklassen (Prop. gm:prop:klassifikation)
# -----------------------------------------------------------------------------
KLASSEN_NAMEN = {
    "I": "Pooling auf Regime A",
    "II": "Teilnutzung durch Typ H",
    "III": "Separation",
    "IV": "Semi-Separation (Typ L mischt)",
    "V": "Pooling auf Regime B",
}


def _outcome(p, klasse, unterklasse, gamma, lam, q, q_menge, k):
    pr = preise(p, gamma, lam, q)
    an = anreize(p, pr["P_A"], pr["P_P"], pr["P_M"])
    # Gleichgewichtsauszahlungen (Mischung über Regime; q ist beste Antwort)
    U_L_B = (1 - q) * an["U_LB0"] + q * an["U_LB1"]
    U_H = (1 - gamma) * an["U_HA"] + gamma * an["U_HB"]
    U_L = (1 - lam) * an["U_LA"] + lam * U_L_B
    D = p.beta * gamma + (1 - p.beta) * lam                  # D(e)
    M = (1 - p.beta) * lam * q                               # M(e)
    return dict(klasse=klasse, unterklasse=unterklasse, name=KLASSEN_NAMEN[klasse],
                gamma=gamma, lam=lam, q=q, q_menge=q_menge,
                mu_A=pr["mu_A"], mu_P=pr["mu_P"], mu_M=pr["mu_M"],
                P_A=pr["P_A"], P_P=pr["P_P"], P_M=pr["P_M"],
                erreicht_A=pr["erreicht_A"], erreicht_P=pr["erreicht_P"],
                erreicht_M=pr["erreicht_M"],
                Gamma_H=an["Gamma_H"], Gamma_L=an["Gamma_L"], Delta_m=an["Delta_m"],
                Delta_P=an["Delta_P"], S0=an["S0"], S1=an["S1"],
                U_HB=an["U_HB"], U_LB0=an["U_LB0"], U_LB1=an["U_LB1"],
                U_H=U_H, U_L=U_L, U_H_minus_U_L=U_H - U_L,
                D=D, M=M, Phi=(D, gamma, -M, -lam, -q))


def gleichgewichtsmenge(p):
    """Alle existierenden pessimistisch gestützten PBE-Klassen (Korollar
    gm:cor:koexistenz) mit vollständigen Outcomes. Bei sigma = 0 und lam = 0
    ist q in [0,1] frei; gespeichert wird q = 0 (Auswahlkriterium 5) und
    q_menge = '[0,1]'."""
    fehler = pruefe_parameter(p)
    if fehler:
        raise ValueError(" ".join(fehler))
    k = kennzahlen(p)
    b, dv, c = p.beta, p.dv, p.c
    qm_off = "{0}" if p.sigma > 0 else "[0,1]"
    erg = []
    # Klasse I: existiert immer
    erg.append(_outcome(p, "I", "I", 0.0, 0.0, 0.0, qm_off, k))
    # Klasse II: pi < c < dv
    if _lt(k["pi"], c) and _lt(c, dv):
        gII = (c - k["pi"]) / (b * c)
        erg.append(_outcome(p, "II", "II", gII, 0.0, 0.0, qm_off, k))
    # Klasse III: c = dv
    if _eq(c, dv):
        erg.append(_outcome(p, "III", "III", 1.0, 0.0, 0.0, qm_off, k))
    # Klasse IV: cbar < c < dv
    if _lt(k["cbar"], c) and _lt(c, dv):
        xc = x_von_c(p, k)
        lam = b * xc["x"] / (1 - b)
        erg.append(_outcome(p, "IV", "IV" + xc["fall"], 1.0, lam, xc["q"], "{q̂}", k))
    # Klasse V: c <= cbar
    if _le(c, k["cbar"]):
        erg.append(_outcome(p, "V", k["fall_V"], 1.0, 1.0, k["q_pool"], "{q̂}", k))
    return erg, k


def ausgewaehlt(p):
    """Institutionelle Auswahl (Annahme gm:ass:auswahl): lexikografisches
    Maximum von Phi = (D, gamma, -M, -lambda, -q)."""
    menge, k = gleichgewichtsmenge(p)
    best = max(menge, key=lambda o: o["Phi"])
    return best, menge, k


def region(p, k=None):
    """Bereiche R1-R4 des Hauptsatzes (gm:thm:haupt)."""
    k = k or kennzahlen(p)
    if _eq(p.c, p.dv):
        return "R3"
    if _le(p.c, k["cbar"]):
        return "R1"
    if p.c < p.dv:
        return "R2"
    return "R4"


THEOREM_KLASSE = {"R1": "V", "R2": "IV", "R3": "III", "R4": "I"}


def zeile(p):
    """Flache Ergebniszeile des ausgewählten Gleichgewichts (für Tabellen)."""
    o, menge, k = ausgewaehlt(p)
    r = dict(beta=p.beta, v_L=p.v_L, v_H=p.v_H, dv=p.dv, c=p.c, eps=p.eps,
             alpha=p.alpha, sigma=p.sigma)
    r.update({kk: k[kk] for kk in ("delta", "xbar", "rho", "pi", "d0", "d1", "cbar")})
    r["Omega"] = k["Omega"] if k["Omega"] is not None else float("nan")
    r.update({kk: o[kk] for kk in ("klasse", "unterklasse", "gamma", "lam", "q", "mu_A",
                                   "mu_P", "mu_M", "P_A", "P_P", "P_M", "Delta_P",
                                   "Gamma_H", "Gamma_L", "Delta_m", "U_H", "U_L",
                                   "U_H_minus_U_L", "D", "M")})
    r["existierende_klassen"] = "+".join(m["klasse"] for m in menge)
    r["region"] = region(p, k)
    return r


# %% Selbsttest
import math, random, itertools


def zufallsparameter(rng):
    vL = rng.uniform(0.1, 5)
    dv = rng.uniform(0.05, 5)
    eps = rng.uniform(0.005, 0.9)
    alpha = rng.uniform(eps + 1e-3, 0.995) if eps < 0.99 else 0.995
    sigma = 0.0 if rng.random() < 0.15 else rng.choice([rng.uniform(0, 0.3), rng.uniform(0, 5)]) * dv
    beta = rng.uniform(0.02, 0.98)
    p = Parameter(beta=beta, v_L=vL, v_H=vL + dv, c=1.0, eps=eps, alpha=alpha, sigma=sigma)
    k = kennzahlen(p)
    u = rng.random()
    if u < 0.1:
        c = k["cbar"]                    # exakter Rand c = cbar
    elif u < 0.15:
        c = p.dv                         # exakter Rand c = Delta v
    elif u < 0.6:
        c = rng.uniform(0.001, 1.0) * k["cbar"]
    else:
        c = rng.uniform(0.001, 1.3) * dv
    return p.kopie(c=c)


def rel(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


def selbsttest(n=3000, seed=1, ausgabe=True):
    rng = random.Random(seed)
    fehler = []
    zaehl = {}
    maxdev = 0.0
    for i in range(n):
        p = zufallsparameter(rng)
        best, menge, k = ausgewaehlt(p)
        zaehl[best["unterklasse"]] = zaehl.get(best["unterklasse"], 0) + 1
        dv, b, e, a, s, c, vL, vH = p.dv, p.beta, p.eps, p.alpha, p.sigma, p.c, p.v_L, p.v_H
        dl = k["delta"]
        # (1) cbar: geschlossene Form vs. numerisch W_hat(xbar) - v_L
        cb_num = W_hat_numerisch(p, k["xbar"]) - vL
        d = rel(cb_num, k["cbar"]); maxdev = max(maxdev, d)
        if d > 1e-8: fehler.append((i, "cbar", k["cbar"], cb_num, p))
        # q_hat(xbar) geschlossen vs numerisch
        qn = q_hat_numerisch(p, k["xbar"])
        if abs(qn - k["q_pool"]) > 1e-7: fehler.append((i, "q_pool", k["q_pool"], qn, p))
        # (2) Schranken 0<d1<d0, 0<cbar<dv, rho>1
        if not (0 < k["d1"] < k["d0"]): fehler.append((i, "d-Ordnung", p))
        if not (0 < k["cbar"] < dv): fehler.append((i, "cbar-Schranke", p))
        if not k["rho"] > 1: fehler.append((i, "rho", p))
        # (3) x(c) geschlossen vs numerisch
        if 0 < c and _lt(c, dv):
            xc = x_von_c(p, k); xn = x_von_c_numerisch(p)
            d = rel(xc["x"], xn); maxdev = max(maxdev, d)
            if d > 1e-7: fehler.append((i, "x(c)", xc, xn, p))
            if abs(q_hat_numerisch(p, xc["x"]) - xc["q"]) > 1e-6:
                fehler.append((i, "q(x(c))", xc, p))
            # x(c) < xbar  <=>  c > cbar
            if (xc["x"] < k["xbar"] * (1 - 1e-9)) != (c > k["cbar"] * (1 + 1e-9)) and not _eq(c, k["cbar"]):
                fehler.append((i, "x<xbar<=>c>cbar", p))
        # (4) jedes Outcome der Menge ist PBE (unabhängiger Prüfer)
        for o in menge:
            qs = [o["q"]] if o["q_menge"] != "[0,1]" else [0.0, 0.37, 1.0]
            for qq in qs:
                chk = pruefe_pbe(p, o["gamma"], o["lam"], qq)
                if not chk["ok"]:
                    fehler.append((i, "kein PBE", o["unterklasse"], qq, chk, p))
        # (5) Hauptsatz: Region -> Klasse
        if THEOREM_KLASSE[region(p, k)] != best["klasse"]:
            fehler.append((i, "Theorem-Klasse", region(p, k), best["klasse"], p))
        # (6) reine Strategieprofile: genau die aus der Menge sind PBE
        reine = set()
        for g, l, qq in itertools.product([0.0, 1.0], repeat=3):
            if pruefe_pbe(p, g, l, qq)["ok"]:
                reine.add((g, l, qq))
        erwartet = set()
        for o in menge:
            if o["gamma"] in (0.0, 1.0) and o["lam"] in (0.0, 1.0):
                if o["q_menge"] == "[0,1]":
                    erwartet |= {(o["gamma"], o["lam"], 0.0), (o["gamma"], o["lam"], 1.0)}
                elif o["q"] in (0.0, 1.0):
                    erwartet.add((o["gamma"], o["lam"], o["q"]))
        if reine != erwartet:
            fehler.append((i, "reine Profile", reine, erwartet, p))
        # (7) ausgeschlossene Zellen (Lemma lambdagamma / gammaeins): Zufallsprofile
        for _ in range(3):
            g = rng.choice([0.0, rng.uniform(0.01, 0.99)]); l = rng.uniform(0.01, 1.0); qq = rng.random()
            if pruefe_pbe(p, g, l, qq)["ok"]:
                fehler.append((i, "ausgeschlossene Zelle ist PBE", g, l, qq, p))
        # (8) geschlossene Formeln der Klassen aus der Proposition
        for o in menge:
            K, U = o["klasse"], o["unterklasse"]
            soll = {}
            if K == "I":
                soll = dict(P_A=vL + b * dv, P_P=vL, P_M=vL, Gamma_H=-(b * dv + c), Gamma_L=-(b * dv + c), Delta_m=-a * s)
            elif K == "II":
                soll = dict(P_A=vH - c, P_P=vH, P_M=vH, Gamma_H=0.0, Gamma_L=0.0, Delta_m=-a * s, mu_A=(dv - c) / dv)
            elif K == "III":
                soll = dict(P_A=vL, P_P=vH, P_M=vH, Gamma_H=0.0, Gamma_L=0.0, Delta_m=-a * s)
            elif U == "IVa":
                soll = dict(P_A=vL, P_P=vH, P_M=vL + c, Gamma_H=(1 - e) * (dv - c), Gamma_L=0.0,
                            Delta_m=(1 - a) * (dv - c - dl), lam=b * e * (dv - c) / ((1 - b) * c))
            elif U == "IVb":
                soll = dict(P_A=vL, P_P=vL + c + dl, P_M=vL + c, Gamma_H=(1 - e) * dl, Gamma_L=0.0, Delta_m=0.0)
            elif U == "IVc":
                soll = dict(P_A=vL, Gamma_L=0.0, Gamma_H=(a - e) * (o["P_P"] - o["P_M"]) + a * s,
                            Delta_m=vL + c - o["P_M"])
                if not o["P_M"] <= vL + c + 1e-9: fehler.append((i, "IVc P- <= vL+c", p))
                if not o["Delta_m"] >= -1e-9: fehler.append((i, "IVc Dm>=0", p))
            elif U == "Va":
                soll = dict(P_A=vL, P_P=vH, P_M=vL + dv * k["mu0m"], Delta_m=(1 - a) * (k["d0"] - dl), Gamma_L=k["cbar"] - c)
            elif U == "Vb":
                soll = dict(P_A=vL, P_P=vL + k["cbar"] + dl, P_M=vL + k["cbar"], Delta_m=0.0, Gamma_L=k["cbar"] - c)
            elif U == "Vc":
                soll = dict(P_A=vL, P_P=vL + dv * k["mu1p"], P_M=vL + dv * k["mu1m"], Delta_m=(1 - a) * (k["d1"] - dl), Gamma_L=k["cbar"] - c)
            for kk, vv in soll.items():
                d = rel(o[kk], vv); maxdev = max(maxdev, d)
                if d > 1e-8: fehler.append((i, "Formel", U, kk, o[kk], vv, p))
            if K in ("IV", "V") and not o["Gamma_H"] > o["Gamma_L"]:
                fehler.append((i, "Gamma_H>Gamma_L", U, p))
            if K == "IV" and not (0 < o["lam"] < 1): fehler.append((i, "lam in (0,1)", p))
            if U in ("IVb", "Vb") and not (0 < o["q"] < 1): fehler.append((i, "q in (0,1)", U, p))
        # (9) Manipulation auf Pfad <=> Bedingung des Hauptsatzes
        manip = best["lam"] > 0 and best["q"] > 0
        reg = region(p, k)
        bed = (reg == "R1" and _lt(dl, k["d0"])) or (reg == "R2" and _lt(c + dl, dv))
        if manip != bed: fehler.append((i, "Manipulationsbedingung", manip, bed, p))
    if ausgabe:
        print(f"Selbsttest: {n} zufällige Parametervektoren, {len(fehler)} Fehler, "
              f"max. relative Abweichung Closed Form vs. Numerik = {maxdev:.2e}")
        print("Abdeckung ausgewählter Unterklassen:", dict(sorted(zaehl.items())))
    return fehler, zaehl


# Selbsttest ausführen (2000 Zufallsvektoren; für einen ausführlichen Lauf n erhöhen, z. B. 20000)
fehler_selbsttest, abdeckung = selbsttest(2000)
assert not fehler_selbsttest, f"Selbsttest fehlgeschlagen: {fehler_selbsttest[:3]}"
print("Selbsttest bestanden: alle Prüfungen ohne Fehler.")


# %% Interface (nur in Jupyter sichtbar)
import html as _html
import math
import numpy as np
import ipywidgets as W
from IPython.display import display

_CSS = """
<style>
.gm-wrap{font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#e8edf5;background:#0f1724;
 border-radius:14px;padding:16px 18px;min-width:760px;box-shadow:0 6px 24px rgba(0,0,0,.35)}
.gm-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.gm-title{font-size:19px;font-weight:700;letter-spacing:.3px;background:linear-gradient(90deg,#5ab0ff,#9b7bff);
 -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.gm-badge{display:inline-block;padding:5px 12px;border-radius:999px;font-weight:700;font-size:13px;color:#fff}
.gm-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0}
.gm-card{background:#18233a;border:1px solid #26344f;border-radius:10px;padding:10px 12px}
.gm-k{font-size:11px;color:#8ea3c4;text-transform:uppercase;letter-spacing:.6px}
.gm-k .sym{text-transform:none;font-size:13px;letter-spacing:0}
.gm-v{font-size:22px;font-weight:700;color:#fff;font-variant-numeric:tabular-nums}
.gm-s{font-size:11px;color:#9fb0cc}
.gm-bar{height:9px;background:#26344f;border-radius:6px;overflow:hidden;margin-top:6px}
.gm-fill{height:100%;border-radius:6px}
.gm-sec{font-size:13px;font-weight:700;color:#cfe0ff;margin:14px 0 6px;border-left:3px solid #5ab0ff;padding-left:8px}
table.gm-t{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
table.gm-t th{color:#8ea3c4;font-weight:600;text-align:left;border-bottom:1px solid #2c3b58;padding:4px 6px}
table.gm-t td{border-bottom:1px solid #1f2b43;padding:4px 6px;color:#e8edf5}
table.gm-t tr.sel td{background:#1d3357;font-weight:700}
.gm-err{background:#3a1220;border:1px solid #ff4d6d;color:#ffd6de;border-radius:10px;padding:12px 14px;margin:8px 0}
.gm-warn{background:#3a2f12;border:1px solid #ffb84d;color:#ffe9c7;border-radius:10px;padding:8px 12px;margin:6px 0;font-size:12px}
.gm-ok{color:#5ee6a8;font-weight:700}.gm-no{color:#ff6b81;font-weight:700}
.gm-axis{position:relative;height:42px;margin:6px 4px 2px;background:linear-gradient(90deg,#1b2a45,#22365a);border-radius:8px}
.gm-seg{position:absolute;top:0;height:100%;opacity:.55;border-radius:8px}
.gm-mk{position:absolute;top:-2px;width:2px;height:46px;background:#cfe0ff}
.gm-mk span{position:absolute;top:44px;left:-20px;width:44px;text-align:center;font-size:10px;color:#cfe0ff}
.gm-cur{position:absolute;top:-6px;width:0;height:0;border-left:7px solid transparent;border-right:7px solid transparent;
 border-top:10px solid #ff5ab4;margin-left:-7px}
.gm-stack{display:flex;height:16px;border-radius:5px;overflow:hidden;background:#26344f;margin-top:4px}
.gm-legend span{display:inline-block;margin-right:12px;font-size:11px;color:#9fb0cc}
.gm-legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
</style>
"""

_KL_FARBE = {"I": "#6b7280", "II": "#c79a00", "III": "#3f9a4a", "IV": "#e0782f", "V": "#2f7fe0"}


def _f(x, n=4):
    if x is None:
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "ja" if x else "nein"
    if isinstance(x, str):
        return _html.escape(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "–"
    if abs(x) < 0.5 * 10 ** (-n):
        x = 0.0                                              # keine "-0,0000"-Anzeige
    return f"{x:.{n}f}".replace(".", ",")


def _balken(wert, farbe):
    w = max(0.0, min(1.0, wert)) * 100
    return f'<div class="gm-bar"><div class="gm-fill" style="width:{w:.1f}%;background:{farbe}"></div></div>'


def _karte(k, v, s="", bar=None, farbe="#5ab0ff"):
    return (f'<div class="gm-card"><div class="gm-k">{k}</div><div class="gm-v">{v}</div>'
            f'<div class="gm-s">{s}</div>{_balken(bar, farbe) if bar is not None else ""}</div>')


def _achse(werte, marker, aktuell, segmente):
    """Kleine HTML-Achse: Segmente (von, bis, Farbe, Text), Marker (Wert, Text), aktueller Wert (Dreieck)."""
    hi = max([aktuell] + [m[0] for m in marker]) * 1.12 + 1e-12
    pos = lambda x: max(0.0, min(100.0, 100.0 * x / hi))
    s = '<div class="gm-axis">'
    for a, b, col, txt in segmente:
        s += f'<div class="gm-seg" title="{txt}" style="left:{pos(a):.2f}%;width:{max(0.4, pos(b) - pos(a)):.2f}%;background:{col}"></div>'
    for x, t in marker:
        s += f'<div class="gm-mk" style="left:{pos(x):.2f}%"><span>{t}</span></div>'
    s += f'<div class="gm-cur" style="left:{pos(aktuell):.2f}%"></div></div><div style="height:16px"></div>'
    return s


def bericht_html(p):
    out = _CSS + '<div class="gm-wrap">'
    out += ('<div class="gm-head"><div class="gm-title">Gleichgewichtsrechner · Berichterstattung und Manipulation</div>'
            f'<div class="gm-s">β={_f(p.beta,3)} · v_L={_f(p.v_L,3)} · v_H={_f(p.v_H,3)} · c={_f(p.c,3)} · '
            f'ε={_f(p.eps,3)} · α={_f(p.alpha,3)} · σ={_f(p.sigma,3)}</div></div>')
    fehler = pruefe_parameter(p)
    if fehler:
        out += ('<div class="gm-err"><b>Unzulässige Parameterkombination – das Modell ist hier nicht definiert.</b><ul>'
                + "".join(f"<li>{_html.escape(f)}</li>" for f in fehler) + "</ul>"
                "Zulässig: 0 &lt; β &lt; 1, v_H &gt; v_L &gt; 0, c &gt; 0, 0 &lt; ε &lt; α &lt; 1, σ ≥ 0.</div></div>")
        return out
    best, menge, k = ausgewaehlt(p)
    reg = region(p, k)
    hinweise = []
    if p.sigma == 0:
        hinweise.append("σ = 0: Bei λ = 0 ist jedes q ∈ [0,1] sequenziell rational; angezeigt wird q* = 0 (Auswahlregel).")
    if _eq(p.c, k["cbar"]):
        hinweise.append("Randfall c = c̄: Klasse V wird noch ausgewählt (R1: c ≤ c̄).")
    if _eq(p.c, p.dv):
        hinweise.append("Randfall c = Δv: Klasse III (Separation) existiert und wird ausgewählt.")
    if _eq(p.c, k["pi"]):
        hinweise.append("Randfall c = π: Klasse II existiert erst für c > π.")
    if _eq(k["delta"], k["d0"]) or _eq(k["delta"], k["d1"]):
        hinweise.append("Randfall δ = d0 bzw. δ = d1 (Fallgrenze von c̄).")
    for h in hinweise:
        out += f'<div class="gm-warn">Hinweis: {_html.escape(h)}</div>'
    kl = best["klasse"]
    out += (f'<div><span class="gm-badge" style="background:{_KL_FARBE[kl]}">Klasse {best["unterklasse"]}</span> '
            f'&nbsp;<b>{_html.escape(best["name"])}</b> &nbsp;<span class="gm-s">Bereich {reg} des Hauptsatzes · '
            f'existierende Klassen: {", ".join(m["unterklasse"] for m in menge)}</span></div>')
    chk = pruefe_pbe(p, best["gamma"], best["lam"], best["q"])
    out += ('<div class="gm-s" style="margin-top:4px">Unabhängige PBE-Prüfung (beste Antworten + Bayes-Preise): '
            + ('<span class="gm-ok">bestanden</span>' if chk["ok"] else '<span class="gm-no">NICHT bestanden</span>') + "</div>")
    # Strategien
    out += '<div class="gm-sec">Strategien und Aggregate</div><div class="gm-grid">'
    out += _karte("<span class='sym'>γ*</span> · Typ H wählt B", _f(best["gamma"]), "Teilnahme hochwertiger Projekte", best["gamma"], "#5ab0ff")
    out += _karte("<span class='sym'>λ*</span> · Typ L wählt B", _f(best["lam"]), "Teilnahme geringwertiger Projekte", best["lam"], "#9b7bff")
    out += _karte("<span class='sym'>q*</span> · Manipulation", _f(best["q"]), f"Menge: {best['q_menge']}", best["q"], "#ff5ab4")
    out += _karte("D · Gesamtnutzung B", _f(best["D"]), "D = βγ + (1−β)λ", best["D"], "#38d39f")
    out += _karte("M · Manipulationsmasse", _f(best["M"]), "M = (1−β)λq", best["M"] / max(1e-12, 1 - p.beta), "#ff6b81")
    out += _karte("U_H* − U_L*", _f(best["U_H_minus_U_L"]), f"U_H* = {_f(best['U_H'])} · U_L* = {_f(best['U_L'])}")
    out += "</div>"
    # Preise
    out += '<div class="gm-sec">Preise und Beliefs</div><div class="gm-grid">'
    for nm, P, mu, er in [("P_A", best["P_A"], best["mu_A"], best["erreicht_A"]),
                          ("P_B⁺", best["P_P"], best["mu_P"], best["erreicht_P"]),
                          ("P_B⁻", best["P_M"], best["mu_M"], best["erreicht_M"])]:
        out += _karte(nm, _f(P), f"μ = {_f(mu)} · " + ("auf dem Pfad" if er else "unerreicht → pessimistisch v_L"),
                      (P - p.v_L) / p.dv, "#f7c948")
    out += "</div>"
    # Typenzusammensetzung je Historie
    j = gemeinsame_wkeiten(p, best["gamma"], best["lam"], best["q"])
    teile = {"A": [("H", j["H_A"], "#5ab0ff"), ("L wahr", j["L_A"], "#8a94a6")],
             "B⁺": [("H", j["H_B+"], "#5ab0ff"), ("L manip. unentdeckt", j["L_B+"], "#ff4d6d")],
             "B⁻": [("H", j["H_B-"], "#5ab0ff"), ("L wahr", j["L0_B-"], "#8a94a6"), ("L manip. aufgedeckt", j["L1_B-"], "#ffb84d")]}
    out += '<div class="gm-sec">Typenzusammensetzung hinter jedem Preis (gemeinsame Wahrscheinlichkeiten)</div>'
    out += '<table class="gm-t"><tr><th style="width:50px">Historie</th><th>Zusammensetzung</th><th style="width:90px">Masse</th></tr>'
    for h, ts in teile.items():
        ges = sum(t[1] for t in ts)
        bar = "".join(f'<div title="{n}: {_f(m)}" style="width:{100 * m:.3f}%;background:{c}"></div>' for n, m, c in ts)
        out += f'<tr><td><b>{h}</b></td><td><div class="gm-stack">{bar}</div></td><td>{_f(ges)}</td></tr>'
    out += ('</table><div class="gm-legend" style="margin-top:4px"><span><i style="background:#5ab0ff"></i>Typ H</span>'
            '<span><i style="background:#8a94a6"></i>Typ L wahrheitsgemäß</span><span><i style="background:#ff4d6d"></i>'
            'Typ L manipuliert, unentdeckt</span><span><i style="background:#ffb84d"></i>Typ L manipuliert, aufgedeckt</span></div>')
    # Anreize
    out += '<div class="gm-sec">Anreize und Nettoauszahlungen</div><table class="gm-t"><tr>'
    werte = [("Γ_H", best["Gamma_H"]), ("Γ_L", best["Gamma_L"]), ("Δ_m", best["Delta_m"]), ("ΔP", best["Delta_P"]),
             ("S₀", best["S0"]), ("S₁", best["S1"]), ("U_H,B", best["U_HB"]), ("U_L,B,0", best["U_LB0"]),
             ("U_L,B,1", best["U_LB1"]), ("U_H*", best["U_H"]), ("U_L*", best["U_L"])]
    out += "".join(f"<th>{n}</th>" for n, _ in werte) + "</tr><tr>" + "".join(f"<td>{_f(v)}</td>" for _, v in werte) + "</tr></table>"
    # Achsen
    dv, cb, pi_ = p.dv, k["cbar"], k["pi"]
    out += '<div class="gm-sec">Lage von c (Hauptsatz: R1 c ≤ c̄ · R2 c̄ &lt; c &lt; Δv · R3 c = Δv · R4 c &gt; Δv)</div>'
    out += _achse(None, [(cb, "c̄"), (pi_, "π"), (dv, "Δv")], p.c,
                  [(0, cb, "#2f7fe0", "R1: Klasse V"), (cb, dv, "#e0782f", "R2: Klasse IV"),
                   (dv, max(p.c, dv) * 1.12, "#6b7280", "R4: Klasse I")])
    out += '<div class="gm-sec">Lage von δ (Fall von c̄: Vc δ ≤ d₁ · Vb d₁ &lt; δ &lt; d₀ · Va δ ≥ d₀)</div>'
    out += _achse(None, [(k["d1"], "d₁"), (k["d0"], "d₀")], k["delta"],
                  [(0, k["d1"], "#9dc3e6", "Vc"), (k["d1"], k["d0"], "#2e75b6", "Vb"),
                   (k["d0"], max(k["delta"], k["d0"]) * 1.12, "#1f4e79", "Va")])
    # Kennzahlen
    xc = x_von_c(p, k) if reg == "R2" else None              # x(c) nur in Klasse IV relevant
    kz = [("δ", k["delta"]), ("x̄", k["xbar"]), ("ρ", k["rho"]), ("π", k["pi"]), ("μ̄₀⁻", k["mu0m"]),
          ("μ̄₁⁺", k["mu1p"]), ("μ̄₁⁻", k["mu1m"]), ("d₀", k["d0"]), ("d₁", k["d1"]), ("c̄", k["cbar"]),
          ("Fall c̄", k["fall_V"]), ("q̂(x̄)", k["q_pool"]), ("Ω(c)", k["Omega"] if reg == "R2" else None),
          ("x(c)", xc["x"] if xc else None), ("Fall x(c)", ("IV" + xc["fall"]) if xc else None)]
    out += '<div class="gm-sec">Kennzahlen und Schwellen</div><table class="gm-t"><tr>'
    out += "".join(f"<th>{n}</th>" for n, _ in kz[:8]) + "</tr><tr>" + "".join(f"<td>{_f(v)}</td>" for _, v in kz[:8]) + "</tr><tr>"
    out += "".join(f"<th>{n}</th>" for n, _ in kz[8:]) + "</tr><tr>" + "".join(f"<td>{_f(v)}</td>" for _, v in kz[8:]) + "</tr></table>"
    # Koexistenz
    out += '<div class="gm-sec">Alle existierenden pessimistisch gestützten PBE und Auswahl Φ = (D, γ, −M, −λ, −q)</div>'
    out += ('<table class="gm-t"><tr><th>Klasse</th><th>Bezeichnung</th><th>γ</th><th>λ</th><th>q</th><th>D</th><th>M</th>'
            '<th>P_A</th><th>P_B⁺</th><th>P_B⁻</th><th>U_H*</th><th>U_L*</th><th>PBE</th></tr>')
    for m in sorted(menge, key=lambda o: o["Phi"], reverse=True):
        ok = pruefe_pbe(p, m["gamma"], m["lam"], m["q"])["ok"]
        sel = ' class="sel"' if m is best else ""
        out += (f'<tr{sel}><td>{m["unterklasse"]}{" ★" if m is best else ""}</td><td>{_html.escape(m["name"])}</td>'
                + "".join(f"<td>{_f(m[x])}</td>" for x in ["gamma", "lam", "q", "D", "M", "P_A", "P_P", "P_M", "U_H", "U_L"])
                + f'<td>{"<span class=gm-ok>✓</span>" if ok else "<span class=gm-no>✗</span>"}</td></tr>')
    out += "</table></div>"
    return out


def starte_interface(start=None):
    start = start or Parameter(beta=0.5, v_L=1.0, v_H=2.0, c=0.2, eps=0.1, alpha=0.6, sigma=0.2)
    st = {"description_width": "62px"}
    lay = W.Layout(width="330px")
    def sl(name, lab, lo, hi, step, val):
        return W.FloatSlider(value=val, min=lo, max=hi, step=step, description=lab, continuous_update=True,
                             readout_format=".3f", style=st, layout=lay)
    s = {"beta": sl("beta", "β", 0.01, 0.99, 0.005, start.beta),
         "v_L": sl("v_L", "v_L", 0.0, 5.0, 0.01, start.v_L),
         "v_H": sl("v_H", "v_H", 0.0, 6.0, 0.01, start.v_H),
         "c": sl("c", "c", 0.0, 3.0, 0.001, start.c),
         "eps": sl("eps", "ε", 0.0, 1.0, 0.001, start.eps),
         "alpha": sl("alpha", "α", 0.0, 1.0, 0.001, start.alpha),
         "sigma": sl("sigma", "σ", 0.0, 3.0, 0.005, start.sigma)}
    ausgabe = W.HTML()
    def akt(*_):
        p = Parameter(**{k_: float(w.value) for k_, w in s.items()})
        try:
            ausgabe.value = bericht_html(p)
        except Exception as ex:  # robust: Anzeige statt Absturz
            ausgabe.value = _CSS + f'<div class="gm-err">Berechnung nicht möglich: {_html.escape(str(ex))}</div>'
    for w in s.values():
        w.observe(akt, names="value")
    def setze_c(feld):
        def h(_):
            p = Parameter(**{k_: float(w.value) for k_, w in s.items()})
            if pruefe_parameter(p.kopie(c=1.0)):
                return
            k_ = kennzahlen(p)
            ziel = {"cbar": k_["cbar"], "dv": p.dv, "pi": k_["pi"]}[feld]
            if ziel > s["c"].max:
                s["c"].max = ziel * 1.2
            s["c"].value = ziel
        return h
    knoepfe = []
    for lab, feld in [("c = c̄", "cbar"), ("c = π", "pi"), ("c = Δv", "dv")]:
        b = W.Button(description=lab, button_style="info", layout=W.Layout(width="104px"))
        b.on_click(setze_c(feld)); knoepfe.append(b)
    reset = W.Button(description="Basiswerte", button_style="", layout=W.Layout(width="104px"))
    def zur(_):
        for k_, w in s.items():
            w.value = getattr(start, k_)
    reset.on_click(zur)
    kopf = W.HTML('<div style="font-family:Segoe UI,Roboto,Arial;font-weight:700;font-size:15px;color:#1f4e79;'
                  'margin:4px 0 8px">Parameter</div><div style="font-size:11px;color:#555;margin-bottom:6px">'
                  'Schieberegler bewegen – alle Ergebnisse aktualisieren sich sofort. Werte sind auch per Klick '
                  'auf die Zahl direkt eingebbar.</div>')
    links = W.VBox([kopf] + list(s.values()) + [W.HBox(knoepfe[:2]), W.HBox([knoepfe[2], reset])],
                   layout=W.Layout(padding="10px", border="1px solid #d0d7e2", border_radius="12px", width="360px"))
    akt()
    oberflaeche = W.HBox([links, ausgabe], layout=W.Layout(align_items="flex-start", grid_gap="14px"))
    display(oberflaeche)
    return oberflaeche


# Interface starten
interface = starte_interface()


# %% Themenblöcke 1-8
# %% [setup]
import os, math, itertools, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from IPython.display import display, Markdown

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:.6g}")

ORDNER = "ergebnisse"
ORDNER_TAB = os.path.join(ORDNER, "tabellen")
ORDNER_ABB = os.path.join(ORDNER, "abbildungen")
os.makedirs(ORDNER_TAB, exist_ok=True)
os.makedirs(ORDNER_ABB, exist_ok=True)
ALLE_TABELLEN = {}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

FARBEN = {"Va": "#1f4e79", "Vb": "#2e75b6", "Vc": "#9dc3e6",
          "IVa": "#c55a11", "IVb": "#f4b183", "IVc": "#7b2c06",
          "III": "#548235", "II": "#bf9000", "I": "#8c8c8c"}
UNTERKLASSEN = ["Va", "Vb", "Vc", "IVa", "IVb", "IVc", "III", "II", "I"]


def tabelle(df, name, titel=None, zeigen=True):
    """Speichert eine Wertetabelle als CSV (Trennzeichen ';', Dezimalkomma)
    und merkt sie für die Excel-Gesamtdatei vor."""
    pfad = os.path.join(ORDNER_TAB, name + ".csv")
    df.to_csv(pfad, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    ALLE_TABELLEN[name] = df
    if zeigen:
        if titel:
            display(Markdown(f"**Tabelle {name}:** {titel}  \n`{pfad}`"))
        display(df)
    return df


def abbildung(fig, name):
    pfad = os.path.join(ORDNER_ABB, name + ".png")
    fig.savefig(pfad, bbox_inches="tight")
    plt.show()
    print("gespeichert:", pfad)


def ergebnis(p):
    """Zeile des ausgewählten Gleichgewichts inkl. Nettoauszahlungen je Pfad
    und gemeinsamer Wahrscheinlichkeiten (alles direkt aus der Engine)."""
    o, menge, k = ausgewaehlt(p)
    r = zeile(p)
    for kk in ("U_HB", "U_LB0", "U_LB1", "S0", "S1"):
        r[kk] = o[kk]
    j = gemeinsame_wkeiten(p, o["gamma"], o["lam"], o["q"])
    r.update({"m_" + kk: vv for kk, vv in j.items()})
    r["mu0m"], r["mu1p"], r["mu1m"], r["q_pool"], r["fall_V"] = (
        k["mu0m"], k["mu1p"], k["mu1m"], k["q_pool"], k["fall_V"])
    r["erreicht_A"], r["erreicht_P"], r["erreicht_M"] = o["erreicht_A"], o["erreicht_P"], o["erreicht_M"]
    return r


def variiere(basis, name, werte):
    """Variation eines Parameters bei sonst festen Basisparametern."""
    zeilen = []
    for w in werte:
        p = basis.kopie(**{name: float(w)})
        if pruefe_parameter(p):
            continue
        zeilen.append(ergebnis(p))
    return pd.DataFrame(zeilen)


def gitter_mit_raendern(lo, hi, n, raender=()):
    """Gleichmäßiges Gitter plus exakte Randpunkte (z. B. c = cbar, c = dv)."""
    w = set(np.round(np.linspace(lo, hi, n), 12))
    w |= {float(r) for r in raender if lo <= r <= hi}
    return np.array(sorted(w))


def uebergaenge(basis, name, lo, hi, n=4000):
    """Exakte Übergangspunkte der ausgewählten Unterklasse entlang eines
    Parameters: Gitter-Scan + Bisektion an jedem Wechsel des Labels."""
    def lab(w):
        p = basis.kopie(**{name: w})
        return None if pruefe_parameter(p) else ausgewaehlt(p)[0]["unterklasse"]
    xs = np.linspace(lo, hi, n)
    labs = [lab(x) for x in xs]
    erg = []
    for i in range(n - 1):
        if labs[i] != labs[i + 1] and labs[i] is not None and labs[i + 1] is not None:
            a, b = xs[i], xs[i + 1]
            for _ in range(100):
                m = 0.5 * (a + b)
                if lab(m) == labs[i]:
                    a = m
                else:
                    b = m
            erg.append(dict(parameter=name, wert=0.5 * (a + b), von=labs[i], nach=labs[i + 1]))
    return pd.DataFrame(erg)


def klassen_hintergrund(ax, df, x, alpha=0.13, legende=False):
    """Färbt den Hintergrund nach ausgewählter Unterklasse."""
    xs, labs = df[x].values, df["unterklasse"].values
    start = 0
    gesehen = set()
    for i in range(1, len(xs) + 1):
        if i == len(xs) or labs[i] != labs[start]:
            l = labs[start]
            x0 = xs[start]
            x1 = xs[i] if i < len(xs) else xs[-1]
            if x1 == x0:  # isolierter Punkt (z. B. c = dv -> Klasse III)
                ax.axvline(x0, color=FARBEN[l], lw=2.2, alpha=0.9,
                           label=None if l in gesehen or not legende else f"Klasse {l}")
            else:
                ax.axvspan(x0, x1, color=FARBEN[l], alpha=alpha, lw=0,
                           label=None if l in gesehen or not legende else f"Klasse {l}")
            gesehen.add(l)
            start = i


def klassen_legende(fig, *dfs):
    """Gemeinsame Legende der Hintergrundfarben (ausgewählte Unterklasse)."""
    da = set().union(*[set(d["unterklasse"]) for d in dfs])
    h = [Patch(color=FARBEN[u], alpha=0.35, label=f"Hintergrund: Klasse {u}") for u in UNTERKLASSEN if u in da]
    fig.legend(handles=h, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, 1.0), fontsize=9)


# Basisparameter (zulässig: 0 < beta < 1, v_H > v_L > 0, c > 0, 0 < eps < alpha < 1, sigma >= 0)
BASIS = Parameter(beta=0.5, v_L=1.0, v_H=2.0, c=0.2, eps=0.1, alpha=0.6, sigma=0.2)
assert not pruefe_parameter(BASIS)
kb = kennzahlen(BASIS)
display(Markdown("**Basisparameter** und abgeleitete Kennzahlen"))
display(pd.DataFrame([{**BASIS.__dict__, "dv": BASIS.dv,
                       **{k: kb[k] for k in ("delta", "xbar", "rho", "pi", "d0", "d1", "cbar", "fall_V", "q_pool")}}]))

# Repräsentative Parametersätze je ausgewählter Unterklasse (nur c und sigma variieren)
REPRAESENTANTEN = {
    "Va":  BASIS.kopie(sigma=1.0, c=0.05),
    "Vb":  BASIS.kopie(sigma=0.5, c=0.08),
    "Vc":  BASIS.kopie(sigma=0.2, c=0.20),
    "IVa": BASIS.kopie(sigma=0.5, c=0.50),
    "IVb": BASIS.kopie(sigma=0.2, c=0.68),
    "IVc": BASIS.kopie(sigma=0.2, c=0.30),
    "III": BASIS.kopie(sigma=0.2, c=1.00),
    "I":   BASIS.kopie(sigma=0.2, c=1.20),
}
for u, p in REPRAESENTANTEN.items():
    assert ausgewaehlt(p)[0]["unterklasse"] == u, (u, ausgewaehlt(p)[0]["unterklasse"])
tab_rep = tabelle(pd.DataFrame([{"Unterklasse": u, **ergebnis(p)} for u, p in REPRAESENTANTEN.items()]),
                  "00_repraesentanten", "Repräsentative Parametersätze und ausgewähltes Gleichgewicht")

# %% [md]
# ## Block 1 – Gleichgewichtsklassen: Pooling, Teilbeteiligung, Separation
# Hauptsatz (gm:thm:haupt): $c\le\bar c \Rightarrow$ Klasse V (Pooling auf B), $\bar c<c<\Delta v \Rightarrow$ Klasse IV
# (Semi-Separation, Typ L mischt), $c=\Delta v \Rightarrow$ Klasse III (Separation), $c>\Delta v \Rightarrow$ Klasse I (Pooling auf A).
# Unterfälle von $\bar c$ (Lemma gm:lem:cbar): $\delta\ge d_0$ (Va), $d_1<\delta<d_0$ (Vb), $\delta\le d_1$ (Vc);
# Unterfälle von Klasse IV (Lemma gm:lem:xc): $c+\delta\ge\Delta v$ (IVa), $\Omega(c)>\rho$ (IVb), $\Omega(c)\le\rho$ (IVc).

# %% [code]
# 1a) Phasendiagramm (delta, c) bei Basisparametern; sigma bestimmt delta = alpha*sigma/(1-alpha)
sig_gitter = np.linspace(0.0, 1.5, 241)
c_gitter = np.linspace(0.004, 1.3, 260)
code = {u: i for i, u in enumerate(UNTERKLASSEN)}
Z = np.zeros((len(c_gitter), len(sig_gitter)))
zeilen_1a = []
for j, s in enumerate(sig_gitter):
    for i, c in enumerate(c_gitter):
        p = BASIS.kopie(sigma=float(s), c=float(c))
        u = ausgewaehlt(p)[0]["unterklasse"]
        Z[i, j] = code[u]
        zeilen_1a.append(dict(sigma=s, delta=delta_(p), c=c, unterklasse=u))
tabelle(pd.DataFrame(zeilen_1a), "01a_phasendiagramm_delta_c", "Ausgewählte Unterklasse auf dem (delta, c)-Gitter", zeigen=False)

dl_gitter = BASIS.alpha * sig_gitter / (1 - BASIS.alpha)
cbar_dl = np.array([kennzahlen(BASIS.kopie(sigma=float(s)))["cbar"] for s in sig_gitter])
kb = kennzahlen(BASIS)
fig, ax = plt.subplots(figsize=(8.5, 5.6))
cmap = ListedColormap([FARBEN[u] for u in UNTERKLASSEN])
ax.pcolormesh(dl_gitter, c_gitter, Z, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(UNTERKLASSEN)), cmap.N),
              shading="nearest", alpha=0.85)
ax.plot(dl_gitter, cbar_dl, "k-", lw=2, label=r"$\bar c(\delta)$")
ax.axhline(BASIS.dv, color="k", ls="--", lw=1.5, label=r"$c=\Delta v$ (Klasse III)")
ax.plot(dl_gitter, BASIS.dv - dl_gitter, color="w", ls=":", lw=1.8, label=r"$c=\Delta v-\delta$ (Grenze IVa)")
ax.axvline(kb["d1"], color="k", ls="-.", lw=1, label=r"$\delta=d_1$")
ax.axvline(kb["d0"], color="k", ls=(0, (1, 1)), lw=1.2, label=r"$\delta=d_0$")
ax.set_ylim(c_gitter[0], c_gitter[-1]); ax.set_xlim(0, dl_gitter[-1])
ax.set_xlabel(r"$\delta=\alpha\sigma/(1-\alpha)$"); ax.set_ylabel("Regimekosten $c$")
ax.set_title(r"Ausgewählte Gleichgewichtsklasse im $(\delta,c)$-Raum" + f"\n(β={BASIS.beta}, Δv={BASIS.dv}, ε={BASIS.eps}, α={BASIS.alpha})")
hand = [Patch(color=FARBEN[u], label=u) for u in ["Va", "Vb", "Vc", "IVa", "IVb", "IVc", "I"]]
l1 = ax.legend(handles=hand, title="Unterklasse", loc="upper left", bbox_to_anchor=(1.01, 1))
ax.add_artist(l1); ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0))
ax.grid(False)
abbildung(fig, "01a_phasendiagramm_delta_c")

# %% [code]
# 1b) c-bar, d0, d1 entlang delta (Tabelle + Grafik)
df1b = pd.DataFrame([{"sigma": s, "delta": delta_(BASIS.kopie(sigma=s)),
                      **{k: kennzahlen(BASIS.kopie(sigma=s))[k] for k in ("d0", "d1", "cbar", "fall_V", "q_pool")}}
                     for s in np.linspace(0, 1.5, 31)])
tabelle(df1b, "01b_cbar_d0_d1_ueber_delta", "c̄, d0, d1 und q_pool (Pooling-Manipulationswahrscheinlichkeit) über δ")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
dd = pd.DataFrame([{"delta": delta_(BASIS.kopie(sigma=s)), **kennzahlen(BASIS.kopie(sigma=s))} for s in sig_gitter])
for f in ["Va", "Vb", "Vc"]:
    m = dd["fall_V"] == f
    ax[0].plot(dd.loc[m, "delta"], dd.loc[m, "cbar"], ".", ms=3, color=FARBEN[f], label=f"Fall {f}")
    ax[1].plot(dd.loc[m, "delta"], dd.loc[m, "q_pool"], ".", ms=3, color=FARBEN[f], label=f"Fall {f}")
for a_ in ax:
    a_.axvline(kb["d1"], color="k", ls="-.", lw=1); a_.axvline(kb["d0"], color="k", ls=":", lw=1.2)
    a_.set_xlabel(r"$\delta$")
ax[0].set_ylabel(r"$\bar c$"); ax[0].set_title(r"Pooling-Schwelle $\bar c(\delta)$ ($d_1$: strichpunkt, $d_0$: gepunktet)")
ax[1].set_ylabel(r"$\hat q(\bar x)$"); ax[1].set_title("Manipulationswahrscheinlichkeit im Pooling (Klasse V)")
ax[0].legend(); fig.tight_layout()
abbildung(fig, "01b_cbar_qpool_ueber_delta")

# %% [code]
# 1c) Wie verhalten sich c̄, d0, d1 bei Variation von beta, eps, alpha?
specs = [("beta", np.linspace(0.02, 0.98, 49)), ("eps", np.linspace(0.005, BASIS.alpha - 0.005, 49)),
         ("alpha", np.linspace(BASIS.eps + 0.005, 0.995, 49))]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a_, (nm, ws) in zip(ax, specs):
    rows = []
    for w in ws:
        p = BASIS.kopie(**{nm: float(w)})
        k = kennzahlen(p)
        rows.append({nm: w, "delta": k["delta"], "d0": k["d0"], "d1": k["d1"], "cbar": k["cbar"], "fall_V": k["fall_V"]})
    d = tabelle(pd.DataFrame(rows), f"01c_kennzahlen_ueber_{nm}", f"c̄, d0, d1, δ über {nm}", zeigen=False)
    for col, st in [("cbar", "-"), ("d0", "--"), ("d1", "-."), ("delta", ":")]:
        a_.plot(d[nm], d[col], st, lw=1.8, label={"cbar": r"$\bar c$", "d0": "$d_0$", "d1": "$d_1$", "delta": r"$\delta$"}[col])
    a_.set_xlabel(nm); a_.set_title(f"Schwellen über {nm}")
    a_.set_ylim(0, 1.15 * max(d["d0"].max(), d["cbar"].max(), d["d1"].max()))
ax[0].legend(); fig.tight_layout()
abbildung(fig, "01c_kennzahlen_ueber_beta_eps_alpha")
display(Markdown("Wertetabellen `01c_kennzahlen_ueber_beta|eps|alpha.csv` (Auszug β):"))
display(ALLE_TABELLEN["01c_kennzahlen_ueber_beta"].iloc[::6])

# %% [code]
# 1d) Exakte Übergangspunkte entlang c für mehrere sigma (Scan + Bisektion) vs. geschlossene Formeln
rows = []
for s in [0.0, 0.2, 0.5, 1.0]:
    p = BASIS.kopie(sigma=s); k = kennzahlen(p)
    ue = uebergaenge(p, "c", 1e-3, 1.3, n=1300)
    for _, r in ue.iterrows():
        rows.append(dict(sigma=s, delta=k["delta"], c_uebergang=r["wert"], von=r["von"], nach=r["nach"],
                         cbar=k["cbar"], dv=p.dv, dv_minus_delta=p.dv - k["delta"], pi=k["pi"]))
tabelle(pd.DataFrame(rows), "01d_uebergaenge_entlang_c",
        "Übergänge der ausgewählten Klasse entlang c (numerisch) und Schwellen c̄, Δv, Δv−δ (geschlossen)")

# %% [md]
# ## Block 2 – Regimekosten $c$: Teilnahme, Nutzung, Manipulation, Nettoauszahlung
# $D=\beta\gamma+(1-\beta)\lambda$ (Gesamtnutzung von B), $M=(1-\beta)\lambda q$ (Manipulationsmasse).
# Nettoauszahlungen je Pfad (Lemma gm:lem:auszahlungen): $U_{H,B}$, $U_{L,B,0}=P_B^--c$, $U_{L,B,1}$.

# %% [code]
SIGMAS_B2 = [0.0, 0.2, 0.5]
dfs2 = {}
for s in SIGMAS_B2:
    p = BASIS.kopie(sigma=s); k = kennzahlen(p)
    cs = gitter_mit_raendern(0.005, 1.3, 400, raender=[k["cbar"], p.dv, p.dv - k["delta"]])
    dfs2[s] = variiere(p, "c", cs)
df2 = pd.concat(dfs2.values(), ignore_index=True)
tabelle(df2, "02_variation_c", "Ausgewähltes Gleichgewicht über c für σ ∈ {0; 0,2; 0,5}", zeigen=False)
display(df2[df2.sigma == 0.2][["c", "unterklasse", "gamma", "lam", "q", "D", "M", "P_A", "P_P", "P_M",
                              "U_HB", "U_LB0", "U_LB1", "U_H", "U_L"]].iloc[::20])

fig, ax = plt.subplots(len(SIGMAS_B2), 3, figsize=(15, 3.6 * len(SIGMAS_B2)), sharex=True)
for r_, s in enumerate(SIGMAS_B2):
    d = dfs2[s]
    a0, a1, a2 = ax[r_]
    for a_ in (a0, a1, a2):
        klassen_hintergrund(a_, d, "c")
    a0.plot(d.c, d.gamma, lw=2, label=r"$\gamma^*$ (Teilnahme H)")
    a0.plot(d.c, d.lam, lw=2, label=r"$\lambda^*$ (Teilnahme L)")
    a0.plot(d.c, d.D, "k--", lw=1.5, label="$D$ (Gesamtnutzung)")
    a1.plot(d.c, d.q, lw=2, color="#7b2c06", label="$q^*$")
    a1.plot(d.c, d.M, lw=2, color="#c00000", ls="--", label="$M=(1-β)λq$")
    a2.plot(d.c, d.U_HB, lw=2, label=r"$U_{H,B}$")
    a2.plot(d.c, d.U_LB0, lw=2, label=r"$U_{L,B,0}=P_B^- - c$")
    a2.plot(d.c, d.U_LB1, lw=2, ls="--", label=r"$U_{L,B,1}$")
    a2.plot(d.c, d.P_A, lw=1.5, ls=":", color="k", label="$P_A$")
    a0.set_ylabel(f"σ = {s}\n(δ = {delta_(BASIS.kopie(sigma=s)):.3g})")
    a0.set_title("Teilnahme und Nutzung"); a1.set_title("Manipulation"); a2.set_title("Nettoauszahlungen je Pfad")
    if r_ == 0:
        a0.legend(fontsize=8, loc="center right"); a1.legend(fontsize=8); a2.legend(fontsize=8)
for a_ in ax[-1]:
    a_.set_xlabel("Regimekosten $c$")
fig.tight_layout(); klassen_legende(fig, *dfs2.values())
abbildung(fig, "02_variation_c")

# %% [code]
# Können höhere Kosten Manipulation reduzieren? -> Vorzeichen von dM/dc je Bereich (aus den Daten)
rows = []
for s, d in dfs2.items():
    for u, g in d.groupby("unterklasse", sort=False):
        if len(g) < 2:
            rows.append(dict(sigma=s, unterklasse=u, c_von=g.c.min(), c_bis=g.c.max(), M_von=g.M.iloc[0],
                             M_bis=g.M.iloc[-1], verlauf="Einzelpunkt")); continue
        dm = np.diff(g.M.values)
        verlauf = ("konstant" if np.all(np.abs(dm) < 1e-12) else "fallend" if np.all(dm <= 1e-12)
                   else "steigend" if np.all(dm >= -1e-12) else "nicht monoton")
        rows.append(dict(sigma=s, unterklasse=u, c_von=g.c.min(), c_bis=g.c.max(),
                         M_von=g.M.iloc[0], M_bis=g.M.iloc[-1], verlauf=verlauf))
tabelle(pd.DataFrame(rows), "02b_manipulation_verlauf_in_c", "Verlauf der Manipulationsmasse M in c je Unterklasse")

# %% [md]
# ## Block 3 – Sanktion $\sigma$ und Aufdeckung $\alpha$
# Beide wirken über $\delta=\alpha\sigma/(1-\alpha)$; $\alpha$ wirkt zusätzlich über $\rho$, $d_1$, $\bar\mu_1^\pm$ und $\bar c$ (Fall Vc/Vb/IVc).

# %% [code]
al_g = np.linspace(BASIS.eps + 0.01, 0.98, 90)
si_g = np.linspace(0.0, 1.5, 91)
kenn = ["q", "lam", "M", "D", "P_P", "P_M"]
H = {kk: np.zeros((len(si_g), len(al_g))) for kk in kenn}
U = np.zeros((len(si_g), len(al_g)))
rows = []
for j, a in enumerate(al_g):
    for i, s in enumerate(si_g):
        r = ergebnis(BASIS.kopie(alpha=float(a), sigma=float(s)))
        for kk in kenn:
            H[kk][i, j] = r[kk]
        U[i, j] = code[r["unterklasse"]]
        rows.append({kk: r[kk] for kk in ["alpha", "sigma", "delta", "unterklasse"] + kenn})
tabelle(pd.DataFrame(rows), "03a_gitter_alpha_sigma", f"Ergebnis auf dem (α, σ)-Gitter bei c = {BASIS.c}", zeigen=False)

AA, SS = np.meshgrid(al_g, si_g)
DL = AA * SS / (1 - AA)
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
titel = {"q": "$q^*$ (Manipulationswahrsch.)", "lam": r"$\lambda^*$ (Teilnahme L)", "M": "$M$ (Manipulationsmasse)",
         "D": "$D$ (Gesamtnutzung)", "P_P": r"$P_B^+$", "P_M": r"$P_B^-$"}
for a_, kk in zip(ax.flat, kenn):
    im = a_.pcolormesh(al_g, si_g, H[kk], shading="nearest", cmap="viridis")
    cs = a_.contour(AA, SS, DL, levels=[0.1, 0.3, 0.6, 1.0, 2.0], colors="w", linewidths=0.8)
    a_.clabel(cs, fmt=lambda v: f"δ={v:g}", fontsize=7)
    fig.colorbar(im, ax=a_); a_.set_title(titel[kk]); a_.set_xlabel(r"Aufdeckung $\alpha$"); a_.set_ylabel(r"Sanktion $\sigma$")
    a_.grid(False)
fig.suptitle(f"Wirkung von α und σ (weiße Linien: Iso-δ), c = {BASIS.c}, β = {BASIS.beta}, ε = {BASIS.eps}")
fig.tight_layout()
abbildung(fig, "03a_heatmaps_alpha_sigma")

fig, ax = plt.subplots(figsize=(7, 5))
ax.pcolormesh(al_g, si_g, U, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(UNTERKLASSEN)), cmap.N), shading="nearest")
ax.legend(handles=[Patch(color=FARBEN[u], label=u) for u in UNTERKLASSEN if (U == code[u]).any()],
          loc="upper left", bbox_to_anchor=(1.01, 1), title="Unterklasse")
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\sigma$"); ax.set_title(f"Ausgewählte Unterklasse im (α, σ)-Raum, c = {BASIS.c}"); ax.grid(False)
abbildung(fig, "03b_klassen_alpha_sigma")

# %% [code]
# 3c) Gleiches delta durch unterschiedliche (alpha, sigma)-Kombinationen: gleiche Ergebnisse?
rows = []
for dl_ in [0.1, 0.3, 0.6]:
    for a in [0.2, 0.35, 0.5, 0.65, 0.8, 0.95]:
        s = dl_ * (1 - a) / a
        r = ergebnis(BASIS.kopie(alpha=a, sigma=s))
        r["delta"] = round(r["delta"], 12)
        rows.append({kk: r[kk] for kk in ["delta", "alpha", "sigma", "rho", "d1", "d0", "cbar", "unterklasse",
                                          "lam", "q", "M", "D", "P_P", "P_M", "U_H", "U_L"]})
d3c = tabelle(pd.DataFrame(rows), "03c_gleiches_delta", "Gleiches δ, unterschiedliche (α, σ): Ergebnisse im Vergleich")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for dl_, g in d3c.groupby("delta"):
    ax[0].plot(g.alpha, g.M, "o-", label=f"δ = {dl_:g}")
    ax[1].plot(g.alpha, g.q, "o-", label=f"δ = {dl_:g}")
    ax[2].plot(g.alpha, g.lam, "o-", label=f"δ = {dl_:g}")
for a_, t in zip(ax, ["$M$", "$q^*$", r"$\lambda^*$"]):
    a_.set_xlabel(r"$\alpha$ (σ = δ(1−α)/α angepasst)"); a_.set_title(t + " bei konstantem δ")
ax[0].legend(); fig.tight_layout()
abbildung(fig, "03c_gleiches_delta")

# %% [code]
# 3d) Marginale Wirkung: höhere Aufdeckung vs. höhere Sanktion (zentrale Differenzen, gleiche relative Änderung 1 %)
rows = []
for u in ["Vb", "Vc", "IVb", "IVc"]:
    p = REPRAESENTANTEN[u]
    base = ergebnis(p)
    for nm in ["alpha", "sigma"]:
        h = 0.01 * getattr(p, nm)
        rp, rm = ergebnis(p.kopie(**{nm: getattr(p, nm) + h})), ergebnis(p.kopie(**{nm: getattr(p, nm) - h}))
        if rp["unterklasse"] != base["unterklasse"] or rm["unterklasse"] != base["unterklasse"]:
            continue
        rows.append(dict(unterklasse=u, parameter=nm, wert=getattr(p, nm),
                         **{f"Elast_{kk}": (rp[kk] - rm[kk]) / (2 * h) * getattr(p, nm) / base[kk] if base[kk] != 0 else np.nan
                            for kk in ["delta", "q", "lam", "M", "cbar"]}))
tabelle(pd.DataFrame(rows), "03d_elastizitaeten_alpha_sigma",
        "Elastizitäten (∂ ln X / ∂ ln Parameter) von δ, q, λ, M, c̄ bezüglich α und σ")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a in [0.4, 0.6, 0.8]:
    d = variiere(BASIS.kopie(alpha=a), "sigma", np.linspace(0, 1.5, 151))
    ax[0].plot(d.sigma, d.M, lw=2, label=f"α = {a}")
for s in [0.0, 0.2, 0.5]:
    d = variiere(BASIS.kopie(sigma=s), "alpha", np.linspace(BASIS.eps + 0.005, 0.99, 151))
    ax[1].plot(d.alpha, d.M, lw=2, label=f"σ = {s}")
ax[0].set_xlabel(r"$\sigma$"); ax[0].set_title("M über σ"); ax[0].legend()
ax[1].set_xlabel(r"$\alpha$"); ax[1].set_title("M über α"); ax[1].legend()
fig.tight_layout(); abbildung(fig, "03d_M_ueber_sigma_alpha")

# %% [md]
# ## Block 4 – Prüfungsfehler $\varepsilon$
# Typ H erhält mit Wahrscheinlichkeit $\varepsilon$ einen negativen Bericht. Daher ist $\mu_B^->0$ auch bei $q=0$:
# im Fall Va gilt $P_B^-=v_L+\Delta v\,\bar\mu_0^-$ mit $\bar\mu_0^-=\beta\varepsilon/(\beta\varepsilon+1-\beta)$.

# %% [code]
EPS_SAETZE = {"Basis (c=0,2, σ=0,2)": BASIS, "Va-Satz (c=0,05, σ=1,0)": REPRAESENTANTEN["Va"]}
dfs4 = {}
for nm, p in EPS_SAETZE.items():
    d = variiere(p, "eps", np.linspace(0.002, p.alpha - 0.002, 300))
    d["satz"] = nm
    d["Informationsgehalt_P_minus_A"] = d["P_P"] - d["P_M"]
    dfs4[nm] = d
df4 = pd.concat(dfs4.values(), ignore_index=True)
tabelle(df4, "04_variation_eps", "Ausgewähltes Gleichgewicht über ε (zwei Parametersätze)", zeigen=False)
display(df4[["satz", "eps", "unterklasse", "q", "lam", "mu_P", "mu_M", "mu0m", "P_P", "P_M", "Delta_P", "U_HB", "U_H", "Gamma_H"]].iloc[::30])
fig, ax = plt.subplots(len(dfs4), 3, figsize=(15, 3.8 * len(dfs4)), sharex="row")
for r_, (nm, d) in enumerate(dfs4.items()):
    a0, a1, a2 = ax[r_]
    for a_ in (a0, a1, a2):
        klassen_hintergrund(a_, d, "eps")
    a0.plot(d.eps, d.P_P, lw=2, label="$P_B^+$"); a0.plot(d.eps, d.P_M, lw=2, label="$P_B^-$")
    a0.plot(d.eps, d.P_A, "k:", lw=1.5, label="$P_A$")
    a1.plot(d.eps, d.mu_P, lw=2, label=r"$\mu_B^+$"); a1.plot(d.eps, d.mu_M, lw=2, label=r"$\mu_B^-$")
    a1.plot(d.eps, d.mu0m, "--", lw=1.2, label=r"$\bar\mu_0^-$"); a1.plot(d.eps, d.q, ":", lw=1.5, label="$q^*$")
    a2.plot(d.eps, d.U_HB, lw=2, label=r"$U_{H,B}$"); a2.plot(d.eps, d.U_H, "--", lw=1.5, label=r"$U_H^*$")
    a2.plot(d.eps, d.Delta_P, lw=2, label=r"$\Delta P=P_B^+-P_B^-$")
    a0.set_ylabel(nm); a0.set_title("Preise"); a1.set_title("Beliefs / Informationsgehalt"); a2.set_title("Auszahlung Typ H")
    for a_ in (a0, a1, a2):
        a_.legend(fontsize=8); a_.set_xlabel(r"Prüfungsfehler $\varepsilon$")
fig.tight_layout(); klassen_legende(fig, *dfs4.values()); abbildung(fig, "04_variation_eps")

# %% [code]
# Unsicherheit trotz q = 0: Zusammensetzung des negativen Berichts im Va-Repräsentanten
r = ergebnis(REPRAESENTANTEN["Va"])
d4b = pd.DataFrame([dict(Historie="(B,−)", H_masse=r["m_H_B-"], L_wahr_masse=r["m_L0_B-"], L_manip_masse=r["m_L1_B-"],
                         mu=r["mu_M"], mu0m_formel=r["mu0m"], Preis=r["P_M"], q=r["q"]),
                    dict(Historie="(B,+)", H_masse=r["m_H_B+"], L_wahr_masse=0.0, L_manip_masse=r["m_L_B+"],
                         mu=r["mu_P"], mu0m_formel=np.nan, Preis=r["P_P"], q=r["q"])])
tabelle(d4b, "04b_unsicherheit_trotz_q0", "Va-Repräsentant: Massen je Bericht bei q* = 0")

# %% [md]
# ## Block 5 – Anteil hochwertiger Projekte $\beta$ und Wertdifferenz $\Delta v$

# %% [code]
d5b = variiere(BASIS, "beta", np.linspace(0.01, 0.99, 393))
dvs = np.linspace(0.05, 3.0, 400)
d5v = pd.DataFrame([ergebnis(BASIS.kopie(v_H=BASIS.v_L + float(x))) for x in dvs])
tabelle(d5b, "05a_variation_beta", "Ausgewähltes Gleichgewicht über β", zeigen=False)
tabelle(d5v, "05b_variation_dv", "Ausgewähltes Gleichgewicht über Δv (v_L fest, v_H = v_L + Δv)", zeigen=False)
display(d5b[["beta", "unterklasse", "cbar", "gamma", "lam", "q", "M", "P_A", "P_P", "P_M"]].iloc[::40])
display(d5v[["dv", "unterklasse", "cbar", "gamma", "lam", "q", "M", "P_A", "P_P", "P_M"]].iloc[::40])
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
for r_, (d, x, xl) in enumerate([(d5b, "beta", r"$\beta$"), (d5v, "dv", r"$\Delta v$")]):
    a0, a1, a2 = ax[r_]
    for a_ in (a0, a1, a2):
        klassen_hintergrund(a_, d, x)
    a0.plot(d[x], d.gamma, lw=2, label=r"$\gamma^*$"); a0.plot(d[x], d.lam, lw=2, label=r"$\lambda^*$")
    a0.plot(d[x], d.D, "k--", lw=1.4, label="$D$")
    a1.plot(d[x], d.q, lw=2, label="$q^*$"); a1.plot(d[x], d.M, "--", lw=2, label="$M$")
    a2.plot(d[x], d.P_P, lw=2, label="$P_B^+$"); a2.plot(d[x], d.P_M, lw=2, label="$P_B^-$"); a2.plot(d[x], d.P_A, "k:", lw=1.5, label="$P_A$")
    a0.set_title("Teilnahme"); a1.set_title("Manipulation"); a2.set_title("Preise")
    for a_ in (a0, a1, a2):
        a_.set_xlabel(xl); a_.legend(fontsize=8)
fig.tight_layout(); klassen_legende(fig, d5b, d5v); abbildung(fig, "05_variation_beta_dv")

# Klassenkarte beta x c
bg = np.linspace(0.02, 0.98, 150); cg = np.linspace(0.004, 1.3, 200)
Zb = np.zeros((len(cg), len(bg))); rows = []
for j, b in enumerate(bg):
    for i, c in enumerate(cg):
        u = ausgewaehlt(BASIS.kopie(beta=float(b), c=float(c)))[0]["unterklasse"]
        Zb[i, j] = code[u]; rows.append(dict(beta=b, c=c, unterklasse=u))
tabelle(pd.DataFrame(rows), "05c_klassenkarte_beta_c", "Ausgewählte Unterklasse im (β, c)-Raum", zeigen=False)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.pcolormesh(bg, cg, Zb, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(UNTERKLASSEN)), cmap.N), shading="nearest")
ax.plot(bg, [kennzahlen(BASIS.kopie(beta=float(b)))["cbar"] for b in bg], "k-", lw=2, label=r"$\bar c(\beta)$")
ax.plot(bg, (1 - bg) * BASIS.dv, "w--", lw=1.5, label=r"$\pi=(1-\beta)\Delta v$ (Kl. II existiert für $c>\pi$)")
ax.axhline(BASIS.dv, color="k", ls="--", lw=1.2, label=r"$c=\Delta v$")
ax.legend(handles=[Patch(color=FARBEN[u], label=u) for u in UNTERKLASSEN if (Zb == code[u]).any()]
          + ax.get_legend_handles_labels()[0], loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_xlabel(r"$\beta$"); ax.set_ylabel("$c$"); ax.set_title("Ausgewählte Unterklasse im (β, c)-Raum"); ax.grid(False)
abbildung(fig, "05c_klassenkarte_beta_c")

# %% [md]
# ## Block 6 – Preisbildung und Manipulation
# Bayes-Preise (Prop. gm:prop:preise): $P_h=v_L+\Delta v\,\mu_h$ mit $\mu_h$ = Masse H / Gesamtmasse der Historie $h$
# (Lemma gm:lem:gemeinsam); an unerreichten Historien pessimistisch $P=v_L$.

# %% [code]
rows = []
for u, p in REPRAESENTANTEN.items():
    r = ergebnis(p)
    for h, teile in [("A", {"H": r["m_H_A"], "L wahrheitsgemäß": r["m_L_A"]}),
                     ("B+", {"H": r["m_H_B+"], "L manipuliert, unentdeckt": r["m_L_B+"]}),
                     ("B−", {"H": r["m_H_B-"], "L wahrheitsgemäß": r["m_L0_B-"], "L manipuliert, aufgedeckt": r["m_L1_B-"]})]:
        P = {"A": r["P_A"], "B+": r["P_P"], "B−": r["P_M"]}[h]
        mu = {"A": r["mu_A"], "B+": r["mu_P"], "B−": r["mu_M"]}[h]
        err = {"A": r["erreicht_A"], "B+": r["erreicht_P"], "B−": r["erreicht_M"]}[h]
        rows.append(dict(unterklasse=u, historie=h, erreicht=err, **{f"Masse {k}": v for k, v in teile.items()},
                         Gesamtmasse=sum(teile.values()), mu=mu, Preis=P))
d6 = tabelle(pd.DataFrame(rows).fillna(0.0), "06a_typenzusammensetzung_je_preis",
             "Typenzusammensetzung hinter P_A, P_B+, P_B− je Unterklasse (gemeinsame Wahrscheinlichkeiten)")
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
farb_teile = {"Masse H": "#2e75b6", "Masse L wahrheitsgemäß": "#a6a6a6",
              "Masse L manipuliert, unentdeckt": "#c00000", "Masse L manipuliert, aufgedeckt": "#f4b183"}
for a_, h in zip(axs, ["A", "B+", "B−"]):
    g = d6[d6.historie == h].reset_index(drop=True)
    unten = np.zeros(len(g))
    for t, f in farb_teile.items():
        if t in g:
            a_.bar(g.unterklasse, g[t], bottom=unten, color=f, label=t); unten += g[t].values
    for i, rr in g.iterrows():
        a_.text(i, unten[i] + 0.01, f"P={rr.Preis:.3f}" + ("" if rr.erreicht else "\n(unerreicht)"), ha="center", fontsize=7)
    a_.set_title(f"Historie {h}"); a_.tick_params(axis="x", rotation=45)
axs[0].set_ylabel("gemeinsame Wahrscheinlichkeit")
fig.tight_layout()
hh, ll = [], []
for a_ in axs:
    for h_, l_ in zip(*a_.get_legend_handles_labels()):
        if l_ not in ll: hh.append(h_); ll.append(l_)
fig.legend(hh, ll, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=9); abbildung(fig, "06a_typenzusammensetzung")

# %% [code]
# Posteriors und Preisabstand entlang c (Basis) und entlang sigma (c = 0,2)
d6c = dfs2[0.2]
d6s = variiere(BASIS, "sigma", np.linspace(0, 1.5, 301))
tabelle(d6s[["sigma", "delta", "unterklasse", "q", "lam", "mu_A", "mu_P", "mu_M", "P_A", "P_P", "P_M", "Delta_P", "Delta_m"]],
        "06b_preise_ueber_sigma", "Preise, Beliefs, ΔP und Δm über σ", zeigen=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a_, d, x, xl in [(ax[0], d6c, "c", "$c$ (σ = 0,2)"), (ax[1], d6s, "sigma", f"σ (c = {BASIS.c})")]:
    klassen_hintergrund(a_, d, x)
    a_.plot(d[x], d.mu_P, lw=2, label=r"$\mu_B^+$"); a_.plot(d[x], d.mu_M, lw=2, label=r"$\mu_B^-$")
    a_.plot(d[x], d.mu_A, "k:", lw=1.5, label=r"$\mu_A$"); a_.axhline(BASIS.beta, color="grey", lw=1, ls="--", label=r"$\beta$ (Prior)")
    a_.plot(d[x], d.q, lw=1.2, ls="-.", label="$q^*$"); a_.set_xlabel(xl); a_.legend(fontsize=8)
ax[0].set_title("Beliefs über c"); ax[1].set_title("Beliefs über σ")
fig.tight_layout(); klassen_legende(fig, d6c, d6s); abbildung(fig, "06b_beliefs_c_sigma")

# Warum bleibt Pooling informativ? In Klasse V: mu+ > beta > mu-  bzw. Delta P > 0
v_df = pd.DataFrame([ergebnis(p) for u, p in REPRAESENTANTEN.items() if u.startswith("V")])
v_df["mu_P_gt_beta_gt_mu_M"] = (v_df.mu_P > v_df.beta) & (v_df.beta > v_df.mu_M)
tabelle(v_df[["unterklasse", "beta", "q", "mu_P", "mu_M", "P_P", "P_M", "Delta_P", "mu_P_gt_beta_gt_mu_M"]],
        "06c_pooling_informativ", "Klasse V (Pooling auf B): Berichte trennen weiterhin (μ+ > β > μ−)")
gross = df2[df2.klasse == "V"]
print("Alle Klasse-V-Punkte in Block 2 mit ΔP > 0:", bool((gross.Delta_P > 0).all()), "| Anzahl:", len(gross))

# %% [md]
# ## Block 7 – Anreize und Verteilung
# $U_H^*=(1-\gamma)P_A+\gamma U_{H,B}$, $U_L^*=(1-\lambda)P_A+\lambda[(1-q)U_{L,B,0}+qU_{L,B,1}]$.

# %% [code]
d7 = dfs2[0.2].copy()
d7["U_L_minus_vL"] = d7.U_L - d7.v_L
d7["U_H_minus_vH"] = d7.U_H - d7.v_H
d7["PM_minus_c_minus_vL"] = d7.P_M - d7.c - d7.v_L
d7["PA_minus_vL"] = d7.P_A - d7.v_L
tabelle(d7[["c", "unterklasse", "U_H", "U_L", "U_H_minus_U_L", "U_H_minus_vH", "U_L_minus_vL",
            "PM_minus_c_minus_vL", "PA_minus_vL", "Gamma_H", "Gamma_L"]],
        "07a_verteilung_ueber_c", "Auszahlungen und Verteilung über c (σ = 0,2)", zeigen=False)
display(ALLE_TABELLEN["07a_verteilung_ueber_c"].iloc[::25])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
klassen_hintergrund(ax[0], d7, "c"); klassen_hintergrund(ax[1], d7, "c", legende=False)
ax[0].plot(d7.c, d7.U_H, lw=2, label=r"$U_H^*$"); ax[0].plot(d7.c, d7.U_L, lw=2, label=r"$U_L^*$")
ax[0].plot(d7.c, d7.U_H_minus_U_L, "k--", lw=1.5, label=r"$U_H^*-U_L^*$")
ax[0].axhline(BASIS.v_L, color="grey", ls=":", label="$v_L$"); ax[0].axhline(BASIS.v_H, color="grey", ls="-.", label="$v_H$")
ax[1].plot(d7.c, d7.U_L_minus_vL, lw=2, label=r"$U_L^*-v_L$")
ax[1].plot(d7.c, d7.PM_minus_c_minus_vL, lw=2, label=r"$P_B^--c-v_L$ (ohne Manipulation, B)")
ax[1].plot(d7.c, d7.PA_minus_vL, lw=2, ls="--", label=r"$P_A-v_L$ (Regime A)")
ax[1].axhline(0, color="k", lw=0.8)
for a_ in ax:
    a_.set_xlabel("$c$"); a_.legend(fontsize=8)
ax[0].set_title("Erwartete Gleichgewichtsauszahlungen"); ax[1].set_title("Gewinn von Typ L über seinen wahren Wert $v_L$")
fig.tight_layout(); klassen_legende(fig, d7); abbildung(fig, "07a_verteilung_ueber_c")

rows = []
for u, p in REPRAESENTANTEN.items():
    r = ergebnis(p)
    rows.append(dict(unterklasse=u, c=p.c, sigma=p.sigma, U_H=r["U_H"], U_L=r["U_L"], U_H_minus_U_L=r["U_H_minus_U_L"],
                     U_H_minus_vH=r["U_H"] - p.v_H, U_L_minus_vL=r["U_L"] - p.v_L,
                     L_Gewinn_ohne_Manip_B=r["P_M"] - p.c - p.v_L, L_Gewinn_A=r["P_A"] - p.v_L, q=r["q"], M=r["M"]))
tabelle(pd.DataFrame(rows), "07b_verteilung_repraesentanten", "Verteilung je Unterklasse (Repräsentanten)")

# %% [md]
# ## Block 8 – Gleichgewichtsvielfalt und Auswahl
# Korollar gm:cor:koexistenz; Auswahl (Annahme gm:ass:auswahl) lexikografisch nach $\Phi=(D,\gamma,-M,-\lambda,-q)$.

# %% [code]
p8 = BASIS
k8 = kennzahlen(p8)
cs = gitter_mit_raendern(0.005, 1.3, 300, raender=[k8["cbar"], p8.dv, k8["pi"]])
rows = []
for c in cs:
    p = p8.kopie(c=float(c))
    best, menge, k = ausgewaehlt(p)
    r = dict(c=c, ausgewaehlt=best["unterklasse"], anzahl_klassen=len(menge))
    for kl in ["I", "II", "III", "IV", "V"]:
        o = next((m for m in menge if m["klasse"] == kl), None)
        r[f"existiert_{kl}"] = o is not None
        r[f"D_{kl}"] = o["D"] if o else np.nan
        r[f"M_{kl}"] = o["M"] if o else np.nan
    rows.append(r)
d8 = tabelle(pd.DataFrame(rows), "08a_koexistenz_ueber_c", "Existierende Klassen, D und M je Klasse über c (σ = 0,2)", zeigen=False)
display(d8.iloc[::20])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
mark = {"I": "#8c8c8c", "II": "#bf9000", "III": "#548235", "IV": "#c55a11", "V": "#2e75b6"}
for kl, f in mark.items():
    st = "o" if kl == "III" else "-"
    ax[0].plot(d8.c, d8[f"D_{kl}"], st, color=f, lw=3 if kl != "I" else 2, ms=7, label=f"Klasse {kl}")
    ax[1].plot(d8.c, d8[f"M_{kl}"], st, color=f, lw=2, ms=7, label=f"Klasse {kl}")
selD = [d8.loc[i, f"D_{best_kl.rstrip('abc')}"] for i, best_kl in enumerate(d8.ausgewaehlt)]
ax[0].plot(d8.c, selD, "k.", ms=3, label="ausgewählt")
ax[0].set_title("Gesamtnutzung D je existierender Klasse"); ax[1].set_title("Manipulationsmasse M je existierender Klasse")
for a_ in ax:
    a_.axvline(k8["cbar"], color="k", ls=":", lw=1); a_.axvline(k8["pi"], color="k", ls="-.", lw=1)
    a_.axvline(p8.dv, color="k", ls="--", lw=1); a_.set_xlabel("$c$  (Linien: c̄ gepunktet, π strichpunkt, Δv gestrichelt)")
ax[0].legend(fontsize=8); fig.tight_layout()
abbildung(fig, "08a_koexistenz_ueber_c")

# Existenzkarte (c) als Balken
fig, ax = plt.subplots(figsize=(11, 2.6))
for y, kl in enumerate(["I", "II", "III", "IV", "V"]):
    e = d8[f"existiert_{kl}"].values
    ax.scatter(d8.c[e], np.full(e.sum(), y), s=8 if kl != "III" else 40, color=mark[kl], marker="s")
    sel = d8.ausgewaehlt.str.rstrip("abc") == kl
    ax.scatter(d8.c[sel], np.full(sel.sum(), y), s=8 if kl != "III" else 40, color="k", marker="|")
ax.set_yticks(range(5)); ax.set_yticklabels(["Klasse I", "Klasse II", "Klasse III", "Klasse IV", "Klasse V"])
ax.set_xlabel("$c$"); ax.set_title("Existenz (farbig) und Auswahl (schwarze Striche) je Klasse"); ax.grid(axis="y", alpha=0)
abbildung(fig, "08b_existenz_auswahl")

# Ausgewähltes Ergebnis vs. Pooling auf A (Klasse I) bei denselben Parametern
rows = []
for u, p in REPRAESENTANTEN.items():
    best, menge, k = ausgewaehlt(p)
    kI = next(m for m in menge if m["klasse"] == "I")
    for lab, o in [("ausgewählt", best), ("Klasse I (Pooling A)", kI)]:
        rows.append(dict(repraesentant=u, ergebnis=lab, unterklasse=o["unterklasse"],
                         existierende=", ".join(m["unterklasse"] for m in menge),
                         **{kk: o[kk] for kk in ["gamma", "lam", "q", "D", "M", "P_A", "P_P", "P_M", "U_H", "U_L", "U_H_minus_U_L"]}))
tabelle(pd.DataFrame(rows), "08c_auswahl_vs_pooling_A", "Ausgewähltes Gleichgewicht vs. Klasse I bei identischen Parametern")

# %% [code]
# Excel-Gesamtdatei mit allen Wertetabellen
with pd.ExcelWriter(os.path.join(ORDNER, "alle_wertetabellen.xlsx")) as xw:
    for nm, df in ALLE_TABELLEN.items():
        df.to_excel(xw, sheet_name=nm[:31], index=False)
print(len(ALLE_TABELLEN), "Tabellen in", os.path.join(ORDNER, "alle_wertetabellen.xlsx"))
