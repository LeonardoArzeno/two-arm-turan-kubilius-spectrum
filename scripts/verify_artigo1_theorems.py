import math
import os
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

# ==============================================================================
# VERIFICACAO RIGOROSA DOS TEOREMAS DO ARTIGO 1 (TEORIA DOS NUMEROS):
#   1) Lei exata de variancia em 3 regimes V(pq / X) para deslocamento par h = 2, 4, 6:
#        - t <= 1      : V(t) = 0                          (CRT super-ortogonal)
#        - 1 < t <= 2  : V(t) = (1/t)*(2/t - 1)*(1 - 1/t)  (poco antitetico: ZERA em t=1 e t=2!)
#        - t > 2       : V(t) = 1 - 2/t                    (emergencia de Marchenko-Pastur -> 1)
#   2) Formula assintotica exata do 2o momento Tr(Delta_cruz^2) comparada contra a soma
#      teorica sum_{p, q} V(pq/X) / (2X) (sem aproximar V por 1!).
#   3) Quociente de Rayleigh explicito no vetor teste v_Q(p) = 1_{p in (sqrt(X), z], p == +-1 mod Q}
#      para Q = 30, 210 (mostrando analiticamente a amplificacao pelos primos com p +- 1 friavel!).
# ==============================================================================


def V_three_regime(t):
    """
    Lei universal exata de variancia normalizada 2X * E[Delta_cruz^2] para todo t = pq / X > 0:
      V(t) = t * min({1/t}, 1 - {1/t}) * |1 - 2*{1/t}|
    Em particular:
      - t > 2      : V(t) = 1 - 2/t                 (emergencia de Marchenko-Pastur -> 1)
      - 1 < t <= 2 : V(t) = (2 - t) * (1 - 1/t)     (poco antitetico: pico 3-2*sqrt(2)=0.1716 em sqrt(2), ZERA em t=1 e t=2!)
      - t <= 1     : V(t) = O(t) com zeros exatos em todo t = 2/m (m = 2, 3, 4, ...)!
    """
    t = np.asarray(t, dtype=np.float64)
    beta = np.mod(1.0 / t, 1.0)
    return t * np.minimum(beta, 1.0 - beta) * np.abs(1.0 - 2.0 * beta)


def build_cross_sparse_shift_h(X, z, h=2):
    """
    Constroi EXATAMENTE Delta_cruz^(h)(X, z) sobre primos p <= z com p nmid h (h par >= 2).
    """
    assert h % 2 == 0 and h >= 2
    N_tot = X + h
    spf = np.arange(N_tot + 1, dtype=np.int32)
    spf[0] = 0
    for p in range(2, int(N_tot ** 0.5) + 1):
        if spf[p] == p:
            spf[p * p : N_tot + 1 : p] = np.minimum(spf[p * p : N_tot + 1 : p], p)

    primes = np.array([p for p in range(3, z + 1) if spf[p] == p and (h % p) != 0], dtype=np.int64)
    M = len(primes)
    p_to_idx = np.full(z + 1, -1, dtype=np.int32)
    p_to_idx[primes] = np.arange(M, dtype=np.int32)

    MAX_F = 6
    fac_mat = np.full((N_tot + 1, MAX_F), -1, dtype=np.int32)
    fac_cnt = np.zeros(N_tot + 1, dtype=np.int8)

    rem = np.arange(N_tot + 1, dtype=np.int32)
    # Remove todos os divisores primos de h de rem
    tmp_h = h
    for pf in range(2, h + 1):
        if tmp_h % pf == 0:
            while tmp_h % pf == 0:
                tmp_h //= pf
            while True:
                dv = (rem > 0) & ((rem % pf) == 0)
                if not np.any(dv):
                    break
                rem[dv] //= pf

    for _ in range(MAX_F):
        alive = rem > 1
        if not np.any(alive):
            break
        idx_al = np.nonzero(alive)[0]
        ps_cur = spf[rem[idx_al]]
        in_z = ps_cur <= z
        if np.any(in_z):
            ia_z = idx_al[in_z]
            p_z = ps_cur[in_z]
            c_z = fac_cnt[ia_z]
            fac_mat[ia_z, c_z] = p_to_idx[p_z]
            fac_cnt[ia_z] = c_z + 1
        r_al = rem[idx_al]
        while True:
            div = (r_al % ps_cur) == 0
            if not np.any(div):
                break
            r_al[div] //= ps_cur[div]
        rem[idx_al] = r_al

    ns = np.arange(1, X + 1, dtype=np.int32)
    fa = fac_mat[ns]
    fb = fac_mat[ns + h]
    rows_l, cols_l = [], []
    for a_s in range(MAX_F):
        ia = fa[:, a_s]
        ma = ia >= 0
        if not np.any(ma):
            break
        for b_s in range(MAX_F):
            ib = fb[:, b_s]
            mab = ma & (ib >= 0)
            if not np.any(mab):
                continue
            rows_l.append(ia[mab])
            cols_l.append(ib[mab])
    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    r_sym = np.concatenate([rows, cols])
    c_sym = np.concatenate([cols, rows])
    C_sp = coo_matrix((np.ones(len(r_sym), dtype=np.float64), (r_sym, c_sym)), shape=(M, M)).tocsr()
    C_sp.sum_duplicates()

    mu_A = 1.0 / primes.astype(np.float64)
    mu = 2.0 * mu_A
    std = np.sqrt(mu * (1.0 - mu))
    inv_std = 1.0 / std
    cnt_A = np.array([X // int(p) for p in primes], dtype=np.float64)
    cnt_B = np.array([(X + h) // int(p) - (h // int(p)) for p in primes], dtype=np.float64)

    u_vec = mu_A * inv_std
    w_vec = ((cnt_A + cnt_B) / float(X)) * inv_std
    d_diag = 2.0 * (u_vec ** 2) - 2.0 * (w_vec * u_vec)

    S_coo = C_sp.tocoo()
    S_sp = coo_matrix((S_coo.data * inv_std[S_coo.row] * inv_std[S_coo.col] / float(X),
                       (S_coo.row, S_coo.col)), shape=(M, M)).tocsr()

    def matvec(v):
        uv = float(np.dot(u_vec, v))
        wv = float(np.dot(w_vec, v))
        return S_sp.dot(v) + (2.0 * uv - wv) * u_vec - uv * w_vec - d_diag * v

    linop = LinearOperator((M, M), matvec=matvec, rmatvec=matvec, dtype=np.float64)

    s_frob2 = float(np.sum(S_sp.data ** 2))
    Su = S_sp.dot(u_vec)
    tr_SR = 2.0 * float(np.dot(u_vec, Su)) - 2.0 * float(np.dot(w_vec, Su))
    uu = float(np.dot(u_vec, u_vec))
    ww = float(np.dot(w_vec, w_vec))
    uw = float(np.dot(u_vec, w_vec))
    r_frob2 = 4.0 * uu * uu + 2.0 * ww * uu + 2.0 * uw * uw - 8.0 * uu * uw
    rmd_frob2 = r_frob2 - float(np.sum(d_diag ** 2))
    tr2_exact = max(s_frob2 + 2.0 * tr_SR + rmd_frob2, 0.0)
    return primes, S_sp, u_vec, w_vec, d_diag, linop, tr2_exact


def run_test_1_three_regime_law(X=100000, z=2500):
    print("=" * 98)
    print(f"TESTE 1: VERIFICACAO DA LEI EXATA DE 3 REGIMES V(pq/X) (X = {X:,}, z = {z:,}, h = 2)")
    print("=" * 98)
    ps, S_sp, u_v, w_v, d_d, _, tr2_ex = build_cross_sparse_shift_h(X, z, h=2)
    M = len(ps)
    # Reconstroi densa M x M (M = 366 -> < 1 MB!)
    Dc = S_sp.toarray() + 2.0 * np.outer(u_v, u_v) - np.outer(w_v, u_v) - np.outer(u_v, w_v)
    np.fill_diagonal(Dc, 0.0)

    T_mat = np.outer(ps, ps) / float(X)
    off = ~np.eye(M, dtype=bool)
    bins = [(0.2, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.7), (1.7, 1.95), (1.95, 2.05),
            (2.05, 2.4), (2.4, 3.0), (3.0, 4.5), (4.5, 7.0), (7.0, 15.0), (15.0, 40.0)]
    print("  Faixa t = pq/X  | #pares  | 2X*E[Dc^2] medido | V_teo(t) exato | diff")
    for lo, hi in bins:
        mk = off & (T_mat > lo) & (T_mat <= hi)
        cnt = int(np.sum(mk))
        if cnt == 0:
            continue
        emp = 2.0 * X * float(np.mean(Dc[mk] ** 2))
        teo = float(np.mean(V_three_regime(T_mat[mk])))
        print(f"   ({lo:4.2f}, {hi:5.2f}]  | {cnt:7d} |      {emp:8.5f}     |     {teo:8.5f}   | {emp - teo:+8.5f}")

    # Compara soma total Tr(Dc^2) exata vs soma exata de V(pq/X)/(2X) sobre todos os pares!
    tr2_teo = float(np.sum(V_three_regime(T_mat[off]))) / (2.0 * X)
    print(f"\n  [Check global Tr(Dc^2)]: exato = {tr2_ex:.5f} vs sum V(pq/X)/(2X) = {tr2_teo:.5f} "
          f"(erro rel = {100*(tr2_ex - tr2_teo)/tr2_teo:+.2f}%)")


def run_test_2_universality_h(X=100000, z=2500):
    print("\n" + "=" * 98)
    print(f"TESTE 2: UNIVERSALIDADE PARA DESLOCAMENTOS PARES h = 2, 4, 6, 10 (X = {X:,}, z = {z:,})")
    print("=" * 98)
    print("    h  |  M  | Tr(Dc^2) exato | sum V/(2X) teo | err_rel |  l_min   |  l_max   | Wigner_2 | lmax/Wig")
    for h in [2, 4, 6, 10]:
        ps, _, _, _, _, linop, tr2_ex = build_cross_sparse_shift_h(X, z, h=h)
        M = len(ps)
        T_mat = np.outer(ps, ps) / float(X)
        off = ~np.eye(M, dtype=bool)
        tr2_teo = float(np.sum(V_three_regime(T_mat[off]))) / (2.0 * X)
        lmax = float(eigsh(linop, k=1, which='LA', tol=1e-6, return_eigenvectors=False)[0])
        lmin = float(eigsh(linop, k=1, which='SA', tol=1e-6, return_eigenvectors=False)[0])
        wig = 2.0 * math.sqrt(tr2_ex / float(M))
        print(f"   {h:2d}  | {M:3d} |    {tr2_ex:8.5f}    |    {tr2_teo:8.5f}    | {100*(tr2_ex-tr2_teo)/tr2_teo:+6.2f}% | "
              f"{lmin:+8.5f} | {lmax:+8.5f} |  {wig:6.4f}  |  {lmax/wig:6.2f}x")


def run_test_3_rayleigh_smooth_primes(X=400000, z=14115):
    print("\n" + "=" * 98)
    print(f"TESTE 3: QUOCIENTE DE RAYLEIGH NOS PRIMOS COM p +- 1 FRIAVEL (X = {X:,}, z = {z:,}, u = 1.35, h = 2)")
    print("=" * 98)
    ps, S_sp, u_v, w_v, d_d, linop, tr2_ex = build_cross_sparse_shift_h(X, z, h=2)
    M = len(ps)
    wig = 2.0 * math.sqrt(tr2_ex / float(M))
    lmax, vmax = eigsh(linop, k=1, which='LA', tol=1e-7)
    lmax = float(lmax[0]); vmax = vmax[:, 0]

    # Testa vetores deterministicos simples suportados em p in (2*sqrt(X), z] com p == r mod Q!
    mask_hi = ps > 2.0 * math.sqrt(X)
    print(f"  Referencia: Borda Wigner = {wig:.5f} | lmax verdadeiro = {lmax:.5f} ({lmax/wig:.2f}x Wigner)")
    for Q in [6, 30, 210]:
        print(f"\n  [Modulo Q = {Q}: quociente de Rayleigh R(v) = v^T Dc v / ||v||^2 em p > 2*sqrt(X), p == r mod {Q}:]")
        best_r, best_val = None, -1e9
        vals_r = []
        for r in range(1, Q):
            if math.gcd(r, Q) != 1:
                continue
            mk = mask_hi & ((ps % Q) == r)
            cnt = int(np.sum(mk))
            if cnt < 5:
                continue
            v = np.zeros(M, dtype=np.float64)
            v[mk] = 1.0 / math.sqrt(float(cnt))
            rq = float(np.dot(v, linop.matvec(v)))
            # Tambem mede alinhamento |<v, vmax>| com o verdadeiro autovetor outlier!
            ov = abs(float(np.dot(v, vmax)))
            vals_r.append((rq, r, cnt, ov))
            if rq > best_val:
                best_val, best_r = rq, r
        vals_r.sort(reverse=True)
        # Mostra top-3 e bottom-2 classes mod Q
        for rq, r, cnt, ov in vals_r[:3]:
            tag = " <-- p+1 == 0 mod Q!" if r == Q - 1 else (" <-- p-1 == 0 mod Q!" if r == 1 else "")
            print(f"    TOP  r = {r:3d} mod {Q:3d} ({cnt:4d} primos) | Rayleigh = {rq:+.5f} ({rq/wig:5.2f}x Wig) | |<v,v_max>| = {ov:.3f}{tag}")
        for rq, r, cnt, ov in vals_r[-2:]:
            print(f"    BOT  r = {r:3d} mod {Q:3d} ({cnt:4d} primos) | Rayleigh = {rq:+.5f} ({rq/wig:5.2f}x Wig) | |<v,v_max>| = {ov:.3f}")


if __name__ == "__main__":
    run_test_1_three_regime_law(X=100000, z=2500)
    run_test_2_universality_h(X=100000, z=2500)
    run_test_3_rayleigh_smooth_primes(X=400000, z=14115)
