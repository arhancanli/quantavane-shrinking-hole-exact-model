"""Exact shrinking solutions of the spherically symmetric Einstein equation with the two-dimensional Polyakov tensor.
Part 1: the constants of the paper, in rational arithmetic where they are rational.
Part 2: numerical integration (floating point): spectral elements in r, Runge-Kutta of fourth order in v.
No step of a proof rests on this program. Units: K = 1. The letter R stands for Phi in the paper, tr for the transient. Last line: RESULT ALL CHECKS PASSED, or an error."""
import sys, time
from fractions import Fraction as F
import numpy as np
from numpy.polynomial import legendre as L

T0 = time.time(); BAD = []
def check(name, ok, text=""):
    print(("ok      " if ok else "FAILED  ") + name + ("   " + text if text else ""), flush=True)
    if not ok: BAD.append(name)

# ---------------------------------------------------------------- Part 1: constants
def pmul(a, b):
    c = [F(0)]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for k, y in enumerate(b): c[i+k] += x*y
    return c
def padd(a, b, t=F(1)):
    n = max(len(a), len(b)); return [(a[i] if i < len(a) else F(0)) + t*(b[i] if i < len(b) else F(0)) for i in range(n)]
def zero(a): return all(c == 0 for c in a)
P = lambda *c: [F(x) for x in c]
def constants():
    sig = P(1, 2, 3)                                   # 16 m^2 S as a polynomial in x = 2m/r
    lhs = pmul(P(F(-1, 2), F(1, 2)), P(2, 6)); rhs = padd([-c for c in sig], P(0, 0, 6))      # (1/2) f S_r = -(2m/r^2) S + 3m/r^4, times 16 m^2 r/x
    check("static equation for S", zero(padd(lhs, rhs, F(-1))))
    one = P(1, 1); e0 = padd(padd([-c for c in pmul(one, sig)], P(0, 0, 0, 24)), pmul(one, P(4, F(-7, 2))), F(-1))   # E_0 = x^3 e0/(256 m^5)
    check("source of the next order", zero(padd(e0, P(-5, F(-7, 2), F(-3, 2), 21), F(-1))))
    Q = P(-1, -2, 2, 5, 7); q2 = pmul(pmul(P(1, -1), P(1, -1)), Q); dq = [k*q2[k] for k in range(1, len(q2))]
    check("derivative of (1-x)^2 Q", zero(padd(dq, pmul(P(0, -2, 2), e0), F(-1))))
    cinf = 16*Q[0]/128; check("next order at infinity is -1/8", cinf == F(-1, 8))
    mom = lambda n: 12*(F(1, n+3) - F(1, n+4)); lg = 12*(F(1, 9) - F(1, 16))                  # weight 12 x^2 (1-x) dx: moments of x^n, of -ln x
    c1 = -F(1, 8) - mom(2)/8; c2 = mom(2)/2; c3 = (lg + F(7, 2) - 2*mom(1) - F(3, 2)*mom(2))/8
    I = lambda n: F(1, n+3) - 2*F(1, n+4); Ilog = F(1, 9) - F(2, 16)                          # integrals of (1-2x) x^2 x^n and of (1-2x) x^2 (-ln x)
    c4 = F(12, 32)*(2*I(-1) - 7*I(0) + 2*Ilog - 2*I(1) + 7*I(2))
    check("next order at the horizon is 3/8", c1 + c2 + c3 + c4 == F(3, 8), "%s %s %s %s" % (c1, c2, c3, c4))
    check("the two next orders are consistent", F(3, 8) + F(5, 32) == cinf + F(7, 16) + F(7, 32))
    x = np.linspace(0, 1, 200001); out = .195 + x**4/16 - x**3*(1-x)/8; check("comparison function outside", out.min() > .19, "%.5f against 0.095" % out.min())
    x = np.linspace(1, 60, 600001); ins = .194 - .002*x**2 - .125*x**3 + .0571*x**4; check("comparison function inside", ins.min() > .05, "%.5f" % ins.min())
    r = 2.2; b = 3/(2*(r*r-1)*(1-.5/r**2)); C = 3/(16*(1-b)*(1-1/r**2)**2); loss = C/r*(2+np.log(r*r/2/C))
    check("loss of mass for r_c = 2.2", b < 1 and loss < .846 and .5*np.sqrt(r*r-1) > .979, "%.5f of %.5f" % (loss, .5*np.sqrt(r*r-1)))

# ---------------------------------------------------------------- Part 2: integration
class Grid:                                            # Legendre-Gauss-Lobatto elements
    def __init__(g, edges, p):
        c = np.zeros(p+1); c[p] = 1; x = np.concatenate([[-1.], np.sort(L.legroots(L.legder(c)).real), [1.]])
        V = L.legvander(x, p); g.Vi = np.linalg.inv(V); E = np.eye(p+1); g.p = p; g.dx = x[1]-x[0]
        g.D = np.stack([L.legval(x, L.legder(E[k])) for k in range(p+1)], 1) @ g.Vi
        g.I = np.stack([L.legval(1., L.legint(E[k])) - L.legval(x, L.legint(E[k])) for k in range(p+1)], 1) @ g.Vi
        e = np.asarray(edges, float); g.e = e; g.J = (e[1:]-e[:-1])[:, None]/2; g.r = (e[1:]+e[:-1])[:, None]/2 + g.J*x
        g.r[:, 0] = e[:-1]; g.r[:, -1] = e[1:]; r = g.r; g.a = 1/((r-1)*(r+1)); g.h = np.sqrt((r-1)*(r+1))/r
    def d(g, y): return (y @ g.D.T)/g.J
    def tail(g, y):                                    # integral from r to the end of the grid
        q = (y @ g.I.T)*g.J; t = np.cumsum(q[::-1, 0])[::-1]; return q + np.append(t[1:], 0)[:, None]
    def at(g, y, r0):
        i = min(max(int(np.searchsorted(g.e, r0))-1, 0), len(g.e)-2); X = (r0-(g.e[i]+g.e[i+1])/2)/g.J[i, 0]
        return float(L.legvander(np.array([X]), g.p)[0] @ (g.Vi @ y[i]))
    def root(g, y):                                    # last zero of y (from - to +) and number of sign changes
        z = y.ravel(); r = g.r.ravel(); k = np.nonzero(np.sign(z[:-1])*np.sign(z[1:]) < 0)[0]
        if len(k) == 0: return None, 0
        lo, hi = r[k[-1]], r[k[-1]+1]
        for _ in range(60):
            mid = .5*(lo+hi)
            if g.at(y, mid) < 0: lo = mid
            else: hi = mid
        return .5*(lo+hi), len(k)

class Hole:                                            # y = (R, ln j, r - s): equations (A), (B), (C) and the ray equations
    def __init__(o, M, g, wrong=0): o.M, o.g, o.wrong, o.v = M, g, wrong, 0.; o.ray = None; o.y = np.zeros((3,)+g.r.shape)
    def fields(o, R):
        g = o.g; psi = -g.tail(R/g.r); E = np.exp(psi); mu = (o.M - .5*g.tail(g.h*R*E))/E; m = mu/g.h; return psi, E, mu, m, 1-2*m/g.r
    def rhs(o, y):
        g = o.g; R = y[0]; psi, E, mu, m, f = o.fields(R); c = .5*E*f; dy = -c*(y @ g.D.T)/g.J; w = g.I[0, 0]
        dy[:, 1:, 0] -= np.maximum(c[1:, 0], 0)/(g.J[1:, 0]*w)*(y[:, 1:, 0]-y[:, :-1, -1])
        dy[:, :-1, -1] -= np.maximum(-c[:-1, -1], 0)/(g.J[:-1, 0]*w)*(y[:, :-1, -1]-y[:, 1:, 0])
        am = E*g.a*m; dy[0] += 3*am*g.a - E*g.a*(2*m + (0. if o.wrong else .5)*f/g.r)*R; dy[1] += am; dy[2] += c; return dy
    def speed(o): psi, E, mu, m, f = o.fields(o.y[0]); return .5*E*f
    def step(o, dt):                                   # o.ray: radius of one marked outgoing ray, followed by its own equation
        c0 = o.speed() if o.ray else None; y = o.y; k1 = o.rhs(y); k2 = o.rhs(y+.5*dt*k1); k3 = o.rhs(y+.5*dt*k2); k4 = o.rhs(y+dt*k3)
        o.y = y + dt/6*(k1+2*k2+2*k3+k4); o.v += dt
        if o.ray: a = o.g.at(c0, o.ray); o.ray += .5*dt*(a + o.g.at(o.speed(), o.ray+dt*a))
    def horizon(o):
        g = o.g; psi, E, mu, m, f = o.fields(o.y[0]); rA, n = g.root(f)
        if rA is None: return None
        pA = g.at(psi, rA); hA = np.sqrt(1-1/rA**2); hT = -1.5*g.at(g.tail(g.h*E*E*f*m*g.a**2), rA)
        return rA, pA, hA*np.exp(-pA)*hT, n            # r_A, psi_A, dm_A/dv = h_A^2 e^-psi_A T_A, number of zeros of f
    def transient(o): s = o.g.r-o.y[2]; hs = np.sqrt(1-1/s**2); return S(s, o.M/hs)*hs/o.g.h*np.exp(-2*o.y[1])

def S(r, m): x = 2*m/r; return (1+2*x+3*x*x)/(16*m*m)
def Qf(x): return -1-2*x+2*x**2+5*x**3+7*x**4
def edges(M, rin, vend, near, far):
    e = [rin]; rf = vend/2+25*M
    while e[-1] < rf: e.append(e[-1]+(near if e[-1] < 5*M else far))
    d = far
    while e[-1] < 1e6: d *= 1.35; e.append(e[-1]+d)
    return e

def to_infinity(o, r0):                                # along the rays from the last v to future null infinity: Bondi time, mass, R, dm/du
    g = o.g; psi, E, mu, m, f = o.fields(o.y[0]); k = np.nonzero(g.e[:-1] >= r0)[0][0]; r = g.r[k:]; Y = np.stack([o.y[0][k:], mu[k:], 0*r]); X = 1/r
    def G(x, Y):
        R, u, _ = Y; h = np.sqrt(1-x*x); m = u/h; f = 1-2*m*x
        return np.stack([-2/(1-x*x)*(3*m*x*x/(1-x*x)-(2*m+f*x/2)*R)/f, 3*(m*x/3-m*m*x*x/2)/f, -2*m/(1-x*x)/f])
    n = 40; dx = -X/n; x = X.copy()
    for i in range(n):
        a = G(x, Y); b = G(x+dx/2, Y+dx/2*a); c = G(x+dx/2, Y+dx/2*b); d = G(np.maximum(x+dx, 0), Y+dx*c); Y = Y+dx/6*(a+2*b+2*c+d); x = np.maximum(x+dx, 0)
    sub = Grid(g.e[k:], g.p); W = 2*sub.tail(np.exp(Y[2])); s = r-o.y[2][k:]; s4 = 4*o.M
    for _ in range(20): s4 = 4*o.M/np.sqrt(1-1/s4**2)
    r4, _ = sub.root(s-s4); U = W-sub.at(W, r4); return U, Y[1], Y[0], sub.d(Y[1])/(-2*np.exp(Y[2])), r

def run(M, vend, p=10, near=1., far=2., cfl=1., rin=None, wrong=0, sample=None, each=None, stop=None):
    rin = .8*2*M if rin is None else rin; g = Grid(edges(M, rin, vend, near*M, far*M), p); o = Hole(M, g, wrong)
    dt = cfl*M*g.dx*min(near, far*.6); n = int(np.ceil(vend/dt)); dt = vend/n; k = max(1, int(round((sample or M)/dt))); H = []
    for i in range(n+1):
        if i % k == 0 or i == n:
            z = o.horizon()
            if z is not None: H.append((o.v,)+z)
            if each: each(o, z)
            if z is not None and stop and z[0] <= stop: break
        if i < n: o.step(dt)
    return o, np.array(H), dt

def law_at_horizon(H, i=-1): v, rA, pA, rate = H[i][:4]; m = rA/2; return (-64*m*m*rate*np.exp(-pA)-1)*m*m   # should tend to 3/8
def rate_by_differences(H, i): dv = H[i+1, 0]-H[i, 0]; m = H[:, 1]/2; return (m[i-2]-8*m[i-1]+8*m[i+1]-m[i+2])/12/dv

def field_equations(o, dt):                            # residuals of the four field equations from r and rho alone, by numerical differentiation
    g = o.g; ys = [o.y.copy()]
    for _ in range(8): o.step(dt); ys.append(o.y.copy())
    rho, c, j = [], [], []
    for y in ys: psi, E, mu, m, f = o.fields(y[0]); rho.append(.5*(y[1]+psi)); c.append(.5*E*f); j.append(np.exp(y[1]))
    D = lambda q, i: (q[i-2]-8*q[i-1]+8*q[i+1]-q[i+2])/(12*dt) + c[i]*g.d(q[i])
    Dr = [D(rho, i) if 2 <= i <= 6 else None for i in range(9)]; i = 4; r = g.r; q = j[i]; ru = -q/2
    ruv = D([-z/2 for z in j], i); rhouv = ru*g.d(Dr[i]); rhou = ru*g.d(rho[i]); rhouu = ru*g.d(rhou); ruu = ru*g.d(ru); rvv = D(c, i); rhovv = D(Dr, i); e2 = np.exp(2*rho[i])
    tuu, tvv, tuv = rhouu-rhou**2, rhovv-Dr[i]**2, -rhouv; w = (r > g.e[1]) & (r < 40*o.M); mx = lambda q: np.abs(q[w]).max()
    return (mx(((ruu-2*rhou*ru)*r+tuu)/q**2)/mx(tuu/q**2), mx((rvv-2*Dr[i]*c[i])*r+tvv)/mx(tvv), mx((r*ruv+ru*c[i]+e2/4-tuv)/q)/mx(tuv/q),
            mx((r*rhouv+ruv)/q)/mx(ruv/q), mx(q*(1-g.d(ys[4][2]))-1))

def main():
    constants(); print("-- part 1: %.1f s" % (time.time()-T0))
    res = []
    for p, cfl in ((6, 1.), (8, 1.), (10, 1.), (12, .5)):
        o, H, dt = run(12., 360., p=p, cfl=cfl); res.append((H[-1, 1]/2, law_at_horizon(H)))
    e = [[abs(res[i][k]-res[3][k]) for k in range(2)] for i in range(3)]
    check("convergence, M = 12, v = 30 M", e[2][0] < 1e-7 and e[2][1] < 1e-3 and e[0][0] > e[2][0], "errors of m_A: " + " ".join("%.1e" % q[0] for q in e) + "  of the coefficient: " + " ".join("%.1e" % q[1] for q in e))
    for v0 in (3., 30.):
        o, H, dt = run(12., v0*12., p=12, near=.7, far=1.2, cfl=.5); q = field_equations(o, 4*dt)
        check("the four field equations, v = %g M" % v0, max(q) < 1e-4, "relative residuals uu %.1e vv %.1e uv %.1e thth %.1e, rays %.1e" % q)
    e = []
    for wrong in (0, 1): o, H, dt = run(4., 40., p=12, near=.7, far=1.2, cfl=.5, wrong=wrong); e.append(max(field_equations(o, 4*dt)[:4]))
    check("control, M = 4: a wrong transport equation is found", e[0] < 1e-4 and e[1] > 1e-3, "largest residual %.1e, with the wrong equation %.1e" % tuple(e))
    print("-- convergence and controls: %.1f s" % (time.time()-T0))

    # Theorem 2 on its whole domain: M = 12 down to m_A = 11
    M = 12.; w = dict(a=0., t=0., b=0., psi=-1., R=1., z=0, vf=None, n=0)
    def each(o, z):
        g = o.g; r = g.r; psi, E, mu, m, f = o.fields(o.y[0]); R = o.y[0]
        if z is not None:
            w['z'] = max(w['z'], z[3])
            if w['vf'] is None and z[0] <= 22.: w['vf'] = o.v; o.ray = z[0]
        before = w['vf'] is None; dom = (r >= 10) if before else (r >= o.ray)
        tr = o.transient(); w['a'] = max(w['a'], (np.abs(R-S(r, m)+tr)/(.39/m**4+2/r**4))[dom & (r < 1e5)].max())
        n4 = dom & (r <= 4*m); w['t'] = max(w['t'], (tr/(3*S(r, m)*np.exp(-o.v/9/M)))[n4].max() if n4.any() else 0)
        ma = np.where(r >= z[0], m, z[0]/2) if before else m; bd = (1.31+1.04*np.log(ma))/ma**2 + (np.where(r < z[0], .77/r**2, 0) if before else 0)
        w['b'] = max(w['b'], (-psi/bd)[dom].max()); w['psi'] = max(w['psi'], psi[dom].max()); w['n'] += 1
        if o.v > 0: w['R'] = min(w['R'], R[dom & (r < 1e4)].min())
    o, H, dt = run(M, 11000., rin=10., sample=40., each=each)
    vf = w['vf']; HH = H[H[:, 0] <= vf]; mA = HH[:, 1]/2; dd = np.abs(HH[1:, 3]+np.exp(HH[1:, 2])/64/mA[1:]**2)*55*mA[1:]**4
    print("        M = 12: m_A = 11 at v = %.0f; %d nodes, step %.3f, %d times examined" % (vf, o.g.r.size, dt, w['n']))
    check("Theorem 2 (a), interior and exterior", w['a'] <= 1, "largest quotient %.3f" % w['a'])
    check("Theorem 2 (a), transient", w['t'] <= 1, "largest quotient %.3f" % w['t'])
    check("Theorem 2 (b)", w['b'] <= 1 and w['psi'] <= 1e-12, "largest quotient %.3f" % w['b'])
    check("Theorem 2 (d), horizon", dd.max() <= 1, "largest quotient %.3f" % dd.max())
    i = len(HH)//2; q = abs(rate_by_differences(H, i)/H[i, 3]-1); check("rate at the horizon by differences in time", q < 1e-6, "relative difference %.1e" % q)
    check("one apparent horizon, shrinking; T_uu > 0", w['z'] == 1 and np.all(np.diff(H[:, 1]) < 0) and np.all(H[1:, 3] < 0) and w['R'] > 0)
    U, mB, Ri, rt, r = to_infinity(o, 480.); u = (U >= 0) & (r >= o.ray); u0 = 9*M*np.log(40*M*M); U, mB, Ri, rt = U[u], mB[u], Ri[u], rt[u]; late = U >= u0
    print("        Bondi time from %.0f to %.0f, Bondi mass from %.5f to %.5f" % (U.min(), U.max(), mB.max(), mB.min()))
    q = np.abs(rt/(-Ri/4)-1)[U > 5].max(); check("Bondi mass: dm/du by differences and -R/4", q < 1e-4, "%.1e" % q)
    bd = .0975/mB**4+.1/M**2*np.exp(-U/9/M); q = np.abs(rt+1/64/mB**2)/bd; check("Theorem 2 (c), infinity", q.max() <= 1, "largest quotient %.3f" % q.max())
    q = np.abs(64*mB**2*rt+1)*mB**2/6.4; check("Theorem 2 (c), after the time 9 M ln(40 M^2)", q[late].max() <= 1, "largest quotient %.3f" % q[late].max())
    q = np.abs(mB**3-M**3+3*U/64)/(25*M); check("m^3 = M^3 - 3u/64 + error", q.max() <= 1 and 0 <= M-mB.max() <= .38/M and mB.min() < 11, "largest quotient %.3f" % q.max())
    q = np.abs(rt+1/32/mB**2)/bd; check("control: the coefficient 1/32 is excluded", q[late].min() > 1, "smallest quotient %.1f" % q[late].min())
    print("-- M = 12: %.1f s" % (time.time()-T0))

    # Theorem 3: next order
    def Qcheck(o, rad, name, tol):
        psi, E, mu, m, f = o.fields(o.y[0]); D0 = 128*m**4*(o.y[0]-S(o.g.r, m)); D1 = D0+128*m**4*o.transient(); X = Qf(2*m/o.g.r)
        q = [(o.g.at(D1, r), o.g.at(X, r), o.g.at(D0, r)) for r in rad]
        check(name, all(abs(a-b) < tol*(1+abs(b)) for a, b, c in q), "; ".join("%.4f (Q = %.4f)" % z[:2] for z in q)); return q
    o, H, dt = run(12., 480., cfl=.7); mA = H[-1, 1]/2; q = Qcheck(o, (2*mA, 4*mA, 10*mA), "128 m^4 (R - S + transient) at 2, 4, 10 m, M = 12, v = 40 M", .08)
    check("control: without the transient no agreement at 10 m", abs(q[2][2]-q[2][1]) > .5, "%.4f" % q[2][2])
    ci = []; ca = []; Ms = (12., 24., 48.)
    for M in Ms:
        o, H, dt = run(M, 200*M, p=12, near=.7, far=1.4, cfl=.5, sample=4*M); U, mB, Ri, rt, r = to_infinity(o, 30*M); i = np.argmin(np.abs(U-80*M).ravel()); ci.append(((16*mB**2*Ri-1)*mB**2).ravel()[i]); ca.append(law_at_horizon(H))
    mA = H[-1, 1]/2; Qcheck(o, (2*mA, 4*mA, 20*mA), "the same at 2, 4, 20 m, M = 48, v = 200 M", .01)
    ri, ra = (4*ci[2]-ci[1])/3, (4*ca[2]-ca[1])/3
    check("next order at infinity, -1/8", abs(ri+.125) < .001, "M = 12, 24, 48: " + " ".join("%.5f" % z for z in ci) + "  extrapolated %.5f" % ri)
    check("next order at the horizon, 3/8", abs(ra-.375) < .001, "M = 12, 24, 48: " + " ".join("%.5f" % z for z in ca) + "  extrapolated %.5f" % ra)
    print("-- next order: %.1f s" % (time.time()-T0))

    # Theorem 1 and Proposition 4 for small masses
    for M, stop in ((1., 1.3), (2., 1.6)):
        t = dict(mu=9., R=1., n=0)
        def each(o, z):
            g = o.g; psi, E, mu, m, f = o.fields(o.y[0])
            if z is not None: t['n'] = max(t['n'], z[3])
            if o.v > 0: t['R'] = min(t['R'], o.y[0][g.r < 1e4].min())
            if o.ray is None and z is not None and z[0] <= 2.21: o.ray = t['rc'] = z[0]
            if o.ray: t['mu'] = min(t['mu'], g.at(mu, o.ray))
        one = M == 1.; o, H, dt = run(M, 40. if one else 200., p=8, near=.1/M, far=.6 if one else .5, cfl=.12 if one else .25, rin=1.12 if one else 1.3, sample=.004 if one else .25, each=each, stop=stop)
        ok = np.all(np.diff(H[:, 1]) < 0) and np.all(H[1:, 3] < 0) and t['n'] == 1 and t['R'] > 0 and H[-1, 1] <= stop
        check("Theorem 1, M = %g" % M, ok, "one horizon, r_A from %.4f to %.4f at v = %.3f" % (H[0, 1], H[-1, 1], H[-1, 0]))
        check("Proposition 4, M = %g: a ray that crosses near 2.2" % M, t['mu'] > .13 and o.ray > t['rc'], "crossed at %.4f; at the end r = %.2f, least h m = %.4f" % (t['rc'], o.ray, t['mu']))
    print("-- time: %.1f s" % (time.time()-T0))
    if BAD: print("not passed: " + "; ".join(BAD)); sys.exit(1)
    print("RESULT ALL CHECKS PASSED")
main()
