"""b5.py - Phase 3 B wave 5 (SemiSL B, WSL B, UNSUP B), first-pass check (S).

    python p3/b5.py --model crest
Long-tailed SemiSL (crest darp abc daso saw): Crop36-LT - the fixed 10 % labelled / 90 % unlabelled split of
  semisl.py, both sub-sampled with an exponential class profile (imbalance ratio 10, class order fixed by seed 777);
  test set balanced. All five are FixMatch (threshold 0.95, mu 4) plus the method's re-balancing. Metric: test top-1
  (= balanced accuracy). Reference: the same ClsNet trained on the long-tailed labelled crops only.
crmatch: Crop36 10 % labelled (as semisl.py), reference supervised on the 10 %.
ladder, m2: on frozen ImageNet ResNet-18 crop features (data/crop36_r18.npz, PCA 50), 10 % labelled; reference
  logistic regression on the labelled 10 %.
scargc, mclassification: drifting-Gaussian stream of semisl_stream.py (only step 0 labelled); reference static
  5-NN on step 0. CPU, no training loss (S-fit).
dawid_skene: label model on the programmatic-weak-supervision task of wsl_prog.py (same 10 LFs, same end model);
  reference majority vote. CPU (S-fit).
dsn: domain adaptation Crop36 -> Crop36-C (uda.py); reference source-only model.
clustergan: Crop36 clustering (deep_cluster.py rule: NMI > random assignment + 0.05).
Pass (trained models): loss decreased and metric above the reference. Compact Workshop implementations; see NOTES.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, common, finish, loss_decreased, make_run, nmi, nmi_chance, cluster_acc, seed  # noqa: E402
from semisl import ClsNet, acc_of, strong_img, supervised_cls, weak_img  # noqa: E402

NOTES = {
    "crest": "CReST (Wei et al. 2021): FixMatch for half the steps, then the unlabelled crops pseudo-labelled by the "
             "model are added to the labelled set with class-rebalancing inclusion rates mu_k = (n_(K+1-k) / n_1)^(1/3) "
             "(rarest class highest), FixMatch continues for the second half (2 generations)",
    "darp": "DARP (Kim et al. 2020): every 500 steps the soft pseudo-labels of all unlabelled crops are refined by "
            "iterative scaling to the class distribution of the labelled set (assumed shared), hard refined labels "
            "and their confidence feed the FixMatch loss",
    "abc": "ABC (Lee et al. 2021): auxiliary balanced classifier head on the shared features, trained on labelled crops "
           "and confident pseudo-labels with Bernoulli masks p_k = n_min / n_k (plus FixMatch on the main head); the "
           "balanced head is evaluated",
    "daso": "DASO (Oh et al. 2022): pseudo-label = blend of the linear prediction and a semantic prediction (cosine to "
            "EMA class prototypes of labelled features, T 0.3), semantic weight v_k = sqrt(n^_k / max n^) from the EMA "
            "pseudo-label counts",
    "saw": "SAW (Lai et al. 2022): FixMatch with smoothed adaptive class weights on the unlabelled loss, "
           "w_k = (max n^ / n^_k)^0.5 normalised to mean 1, n^ = EMA counts of confident pseudo-labels",
    "crmatch": "CR-Match (Fan et al. 2023): FixMatch + rotation prediction head on unlabelled crops + feature-level "
               "consistency (cosine between projected weak / strong features, weight 1)",
    "ladder": "Ladder Network (Rasmus et al. 2015) on R18 features (PCA 50): MLP 50-256-128-36 with Gaussian noise "
              "0.3 in the corrupted path, simplified vanilla combinator (sigmoid + linear mean, sigmoid gate), denoising costs (1000, 10, 0.1, 0.1) "
              "on all crops + CE on the labelled",
    "m2": "M2 (Kingma et al. 2014) on R18 features (PCA 50, standardised): q(y|x), q(z|x,y), p(x|y,z) Gaussian, "
          "latent 16; labelled ELBO + unlabelled ELBO marginalised over y + alpha 0.1 N CE",
    "scargc": "SCARGC (Souza et al. 2015): pool of labelled points; every step k-means (K = 4, initialised at the "
              "previous centroids) on the new batch, clusters matched to the nearest previous labelled centroid, "
              "points classified by 1-NN on the pool, the pool replaced by the newly labelled batch",
    "mclassification": "MClassification (Souza et al. 2015): micro-clusters (centre, radius, label, count); a point "
                       "inside the radius of its nearest micro-cluster takes its label and updates it, otherwise a "
                       "new micro-cluster with that label is created (max 200, oldest removed)",
    "dawid_skene": "Dawid-Skene (1979) EM label model: per-LF class-conditional confusion (abstain handled as a third "
                   "outcome), class prior; posterior used to train the same end model as wsl_prog.py",
    "dsn": "DSN (Bousmalis et al. 2016): shared encoder + private source / target encoders, shared decoder on "
           "[shared + private] codes, losses: source CE + 0.1 reconstruction + 0.05 difference (soft orthogonality) "
           "+ 0.25 DANN similarity on the shared codes",
    "clustergan": "ClusterGAN (Mukherjee et al. 2019): z = [z_n (30-d, sigma 0.1), one-hot c (36)], DCGAN generator / "
                  "discriminator (non-saturating), encoder E(x) -> (z_n, c) with 10 ||z_n - z^_n||^2 + CE(c, c^); "
                  "clusters = argmax of E's c. Logged loss = the encoder / generator inversion loss",
}
LT = ("crest", "darp", "abc", "daso", "saw")


def lt_split(ytr, lab, n_cls=36, ratio=10.0):
    fix = np.random.default_rng(777)
    order = fix.permutation(n_cls)
    keep = {int(c): ratio ** (-r / (n_cls - 1)) for r, c in enumerate(order)}
    y = ytr.cpu().numpy()
    unl = np.setdiff1d(np.arange(len(y)), lab)

    def sub(idx):
        out = []
        for c in range(n_cls):
            ic = idx[y[idx] == c]
            if len(ic) == 0:
                continue
            out.append(fix.choice(ic, max(1, int(round(len(ic) * keep[c]))), replace=False))
        return np.concatenate(out)
    return sub(lab), sub(unl)


def run_lt(m, a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    lab = np.random.default_rng(777).choice(len(xtr), len(xtr) // 10, replace=False)
    li, ui = lt_split(ytr, lab)
    xl, yl, xu = xtr[li], ytr[li], xtr[ui]
    counts = torch.bincount(yl, minlength=36).float()
    ref_net = supervised_cls(xl, yl, 36, a.steps, a.bs, dev, np.random.default_rng(s + 1))
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net = ClsNet(36).to(dev)
    abc_head = nn.Linear(128, 36).to(dev)
    params = list(net.parameters()) + (list(abc_head.parameters()) if m == "abc" else [])
    opt = torch.optim.SGD(params, 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
    n_hat = torch.ones(36, device=dev)
    protos = torch.zeros(36, 128, device=dev)
    refined = None
    step = 0
    for step in range(a.steps):
        if m == "crest" and step == a.steps // 2:                        # generation 2: add rebalanced pseudo-labels
            net.eval()
            with torch.no_grad():
                pu = torch.cat([F.softmax(net(xu[k:k + 1024])[0], 1) for k in range(0, len(xu), 1024)])
            net.train()
            conf, yh = pu.max(1)
            rank = counts.argsort(descending=True)
            mu_k = torch.zeros(36, device=dev)
            for r, c in enumerate(rank):
                mu_k[c] = (counts[rank[35 - r]] / counts[rank[0]]) ** (1 / 3)
            add = []
            for c in range(36):
                ic = torch.where(yh == c)[0]
                if len(ic):
                    k_ = max(1, int(mu_k[c] * len(ic)))
                    add.append(ic[conf[ic].argsort(descending=True)[:k_]])
            add = torch.cat(add) if add else torch.zeros(0, dtype=torch.long, device=dev)
            xl, yl = torch.cat([xl, xu[add]]), torch.cat([yl, yh[add]])
        if m == "darp" and step % 500 == 0 and step > 0:
            net.eval()
            with torch.no_grad():
                pu = torch.cat([F.softmax(net(xu[k:k + 1024])[0], 1) for k in range(0, len(xu), 1024)])
            net.train()
            target = counts / counts.sum() * len(xu)
            q = pu.clone()
            for _ in range(20):
                q = q * (target / q.sum(0).clamp_min(1e-6))[None]
                q = q / q.sum(1, keepdim=True)
            refined = q
        i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
        j = torch.from_numpy(rng.choice(len(xu), a.bs * 4)).to(dev)
        x_l, y_l, x_u = xl[i], yl[i], xu[j]
        h_l = net.f(weak_img(x_l))
        loss = F.cross_entropy(net.head(h_l), y_l)
        with torch.no_grad():
            h_w = net.f(weak_img(x_u))
            pw = F.softmax(net.head(h_w), 1)
            if m == "darp" and refined is not None:
                pw = refined[j]
            if m == "daso":
                protos = 0.99 * protos + 0.01 * torch.stack(
                    [F.normalize(h_l[y_l == c].mean(0), dim=0) if (y_l == c).any() else protos[c] for c in range(36)])
                ps = F.softmax(F.normalize(h_w, dim=1) @ F.normalize(protos, dim=1).T / 0.3, 1)
                v = (n_hat / n_hat.max()).sqrt()[None]
                pw = (1 - v) * pw + v * ps
                pw = pw / pw.sum(1, keepdim=True)
            conf, yh = pw.max(1)
            mask = (conf >= 0.95).float()
            n_hat = 0.99 * n_hat + 0.01 * torch.bincount(yh[mask > 0], minlength=36).float() * 36 / max(1, len(yh))
        h_s = net.f(strong_img(x_u))
        lu = F.cross_entropy(net.head(h_s), yh, reduction="none") * mask
        if m == "saw":
            w = (n_hat.max() / n_hat.clamp_min(1e-3)).sqrt()
            w = w / w.mean()
            lu = lu * w[yh]
        loss = loss + lu.mean()
        if m == "abc":
            pk = (counts.clamp_min(1).min() / counts.clamp_min(1)).clamp(0, 1)
            ml = torch.bernoulli(pk[y_l])
            la = (F.cross_entropy(abc_head(h_l), y_l, reduction="none") * ml).sum() / ml.sum().clamp_min(1)
            mu_ = torch.bernoulli(pk[yh]) * mask
            lau = (F.cross_entropy(abc_head(h_s), yh, reduction="none") * mu_).sum() / mu_.sum().clamp_min(1)
            loss = loss + la + lau
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    if m == "abc":
        net.eval()
        with torch.no_grad():
            p = torch.cat([abc_head(net.f(xte[k:k + 1024])).argmax(1) for k in range(0, len(xte), 1024)])
        val = (p == yte).float().mean().item()
    else:
        val = acc_of(net, xte, yte)
    return val, ref, f"; Crop36-LT: {len(li)} labelled (max {int(counts.max())} / min {int(counts.min())} per class), " \
                     f"{len(ui)} unlabelled, {step + 1} steps"


def run_crmatch(a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    lab = np.random.default_rng(777).choice(len(xtr), len(xtr) // 10, replace=False)
    xl, yl = xtr[lab], ytr[lab]
    xu = xtr[np.setdiff1d(np.arange(len(xtr)), lab)]
    ref_net = supervised_cls(xl, yl, 36, a.steps, a.bs, dev, np.random.default_rng(s + 1))
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net = ClsNet(36).to(dev)
    rot, proj = nn.Linear(128, 4).to(dev), nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev)
    opt = torch.optim.SGD(list(net.parameters()) + list(rot.parameters()) + list(proj.parameters()), 0.03,
                          momentum=0.9, nesterov=True, weight_decay=5e-4)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
        j = torch.from_numpy(rng.choice(len(xu), a.bs * 4)).to(dev)
        loss = F.cross_entropy(net(weak_img(xl[i]))[0], yl[i])
        hw = net.f(weak_img(xu[j]))
        hs = net.f(strong_img(xu[j]))
        with torch.no_grad():
            pw = F.softmax(net.head(hw), 1)
            conf, yh = pw.max(1)
        loss = loss + (F.cross_entropy(net.head(hs), yh, reduction="none") * (conf >= 0.95).float()).mean()
        loss = loss + (1 - F.cosine_similarity(proj(hs), proj(hw).detach(), dim=1)).mean()
        xr_ = xu[j[: a.bs]]
        r = torch.randint(0, 4, (len(xr_),), device=dev)
        xr = torch.stack([torch.rot90(t, int(k), dims=(1, 2)) for t, k in zip(xr_, r)])
        loss = loss + F.cross_entropy(rot(net.f(xr)), r)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    return acc_of(net, xte, yte), ref, f"; {step + 1} steps"


def feats50():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    z = np.load(DATA / "crop36_r18.npz")
    sc = StandardScaler().fit(z["f_train"])
    pca = PCA(50, random_state=777).fit(sc.transform(z["f_train"]))
    xtr, xte = pca.transform(sc.transform(z["f_train"])), pca.transform(sc.transform(z["f_test"]))
    s2 = StandardScaler().fit(xtr)
    return s2.transform(xtr).astype(np.float32), z["y_train"], s2.transform(xte).astype(np.float32), z["y_test"]


def run_feat(m, a, run, dev, rng, s):
    from sklearn.linear_model import LogisticRegression
    xtr, ytr, xte, yte = feats50()
    lab = np.random.default_rng(777).choice(len(xtr), len(xtr) // 10, replace=False)
    ref = float((LogisticRegression(max_iter=2000).fit(xtr[lab], ytr[lab]).predict(xte) == yte).mean())
    X, Xt = torch.from_numpy(xtr).to(dev), torch.from_numpy(xte).to(dev)
    Y = torch.from_numpy(ytr).long().to(dev)
    L = torch.from_numpy(lab).to(dev)
    torch.manual_seed(s)
    step = 0
    if m == "ladder":
        dims = [50, 256, 128, 36]
        Ws = nn.ModuleList([nn.Linear(dims[k], dims[k + 1]) for k in range(3)])
        bns = nn.ModuleList([nn.BatchNorm1d(d, affine=False) for d in dims[1:]])
        Vs = nn.ModuleList([nn.Linear(dims[k + 1], dims[k]) for k in range(3)])
        comb = nn.ParameterList([nn.Parameter(torch.tensor([0., 1., 0., 0., 1.]).repeat(d, 1)) for d in dims])
        mods = nn.ModuleList([Ws, bns, Vs]).to(dev)
        comb = comb.to(dev)
        lam = [1000.0, 10.0, 0.1, 0.1]

        def enc(x, noise):
            zs, h = [x + noise * torch.randn_like(x)], x + noise * torch.randn_like(x)
            for k in range(3):
                z = bns[k](Ws[k](h))
                z = z + noise * torch.randn_like(z)
                zs.append(z)
                h = F.relu(z) if k < 2 else z
            return h, zs

        def g(zt, u, k):
            a_ = comb[k]
            mu = a_[:, 0] * torch.sigmoid(a_[:, 1] * u + a_[:, 2]) + a_[:, 3] * u + a_[:, 4] * 0
            return (zt - mu) * torch.sigmoid(a_[:, 2]) + mu
        opt = torch.optim.Adam(list(mods.parameters()) + list(comb.parameters()), 2e-3)
        for step in range(a.steps):
            bi = torch.from_numpy(rng.choice(len(X), 256)).to(dev)
            li = L[torch.from_numpy(rng.integers(0, len(L), 64)).to(dev)]
            xb = torch.cat([X[li], X[bi]])
            yc, zc = enc(xb, 0.3)
            with torch.no_grad():
                _, zcl = enc(xb, 0.0)
            loss = F.cross_entropy(yc[:64], Y[li])
            u = yc
            for k in range(3, -1, -1):
                zh = g(zc[k], u, k)
                tgt = zcl[k]
                loss = loss + lam[k] / zh.shape[1] * F.mse_loss(zh, tgt, reduction="sum") / len(xb)
                if k > 0:
                    u = Vs[k - 1](zh)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        mods.eval()
        with torch.no_grad():
            val = float((enc(Xt, 0.0)[0].argmax(1) == torch.from_numpy(yte).to(dev)).float().mean())
    else:                                                                     # m2
        zd = 16
        qy = nn.Sequential(nn.Linear(50, 256), nn.ReLU(), nn.Linear(256, 36)).to(dev)
        qz = nn.Sequential(nn.Linear(50 + 36, 256), nn.ReLU(), nn.Linear(256, 2 * zd)).to(dev)
        px = nn.Sequential(nn.Linear(zd + 36, 256), nn.ReLU(), nn.Linear(256, 100)).to(dev)
        opt = torch.optim.Adam(list(qy.parameters()) + list(qz.parameters()) + list(px.parameters()), 1e-3)

        def neg_elbo(x, yo):
            mu, lv = qz(torch.cat([x, yo], 1)).chunk(2, 1)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            xm, xlv = px(torch.cat([z, yo], 1)).chunk(2, 1)
            xlv = xlv.clamp(-6, 4)
            rec = 0.5 * (((x - xm) ** 2) / xlv.exp() + xlv).sum(1)
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)
            return rec + kl + np.log(36)
        for step in range(a.steps):
            li = L[torch.from_numpy(rng.integers(0, len(L), 64)).to(dev)]
            ui = torch.from_numpy(rng.choice(len(X), 128)).to(dev)
            xl_, yl_ = X[li], Y[li]
            l_lab = neg_elbo(xl_, F.one_hot(yl_, 36).float()).mean()
            xu_ = X[ui]
            py = F.softmax(qy(xu_), 1)
            ne = torch.stack([neg_elbo(xu_, F.one_hot(torch.full((len(xu_),), c, device=dev), 36).float())
                              for c in range(36)], 1)
            l_unl = ((py * ne).sum(1) + (py * py.clamp_min(1e-8).log()).sum(1)).mean()
            loss = (l_lab + l_unl) / 50 + 0.1 * 10 * F.cross_entropy(qy(xl_), yl_)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            val = float((qy(Xt).argmax(1) == torch.from_numpy(yte).to(dev)).float().mean())
    return val, ref, f"; {len(lab)} labelled / {len(X)} crops (R18 features, PCA 50), {step + 1} steps"


def run_stream(m):
    from semisl_stream import K, knn_pred, stream
    data = stream(np.random.default_rng(777))
    x0, y0 = data[0]
    ref = float(np.mean([(knn_pred(x0, y0, x) == y).mean() for x, y in data[1:]]))
    accs = []
    if m == "scargc":
        from sklearn.cluster import KMeans
        pool_x, pool_y = x0, y0
        cent = np.stack([x0[y0 == c].mean(0) for c in range(K)])
        cl = np.arange(K)
        for x, y in data[1:]:
            pred = knn_pred(pool_x, pool_y, x, k=1)
            km = KMeans(K, init=cent, n_init=1).fit(x)
            new = km.cluster_centers_
            lab_new = np.array([cl[np.argmin(((cent - c) ** 2).sum(1))] for c in new])
            cl_of_point = lab_new[km.labels_]
            pred = np.where(cl_of_point == pred, pred, cl_of_point)
            accs.append((pred == y).mean())
            pool_x, pool_y, cent, cl = x, pred, new, lab_new
    else:                                                                      # mclassification
        C = [x0[y0 == c].mean(0) for c in range(K)] + list(x0)
        L = list(range(K)) + list(y0)
        R = [0.6] * K + [0.3] * len(x0)
        N = [int((y0 == c).sum()) for c in range(K)] + [1] * len(x0)
        for x, y in data[1:]:
            pred = []
            for p in x:
                Ca = np.array(C)
                d = np.sqrt(((Ca - p) ** 2).sum(1))
                k = int(d.argmin())
                lbl = L[k]
                pred.append(lbl)
                if d[k] <= R[k]:
                    N[k] += 1
                    C[k] = C[k] + (p - C[k]) / N[k]
                else:
                    C.append(p.copy())
                    L.append(lbl)
                    R.append(max(0.3, R[k]))
                    N.append(1)
                    if len(C) > 200:
                        for lst in (C, L, R, N):
                            del lst[0]
            accs.append((np.array(pred) == y).mean())
    return float(np.mean(accs)), ref, "; 4 rotating Gaussian classes, 100 steps x 200 points, only step 0 labelled"


def run_ds():
    import wsl_prog as W
    from sklearn.decomposition import PCA
    z = np.load(DATA / "crop36_r18.npz")
    names = [str(c) for c in z["classes"]]
    fashion = sorted(i for i, c in enumerate(names) if len(c) > 1)
    pos = set(fashion[:5])
    tr_sel, te_sel = np.isin(z["y_train"], fashion), np.isin(z["y_test"], fashion)
    Ftr, Fte = z["f_train"][tr_sel].astype(np.float64), z["f_test"][te_sel].astype(np.float64)
    ytr = np.isin(z["y_train"][tr_sel], list(pos)).astype(int)
    yte = np.isin(z["y_test"][te_sel], list(pos)).astype(int)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    pca = PCA(50, random_state=0).fit((Ftr - mu) / sd)
    Xtr, Xte = pca.transform((Ftr - mu) / sd), pca.transform((Fte - mu) / sd)
    fix = np.random.default_rng(777)
    dev_i = fix.choice(len(Xtr), 100, replace=False)
    un_i = np.setdiff1d(np.arange(len(Xtr)), dev_i)
    L = W.lfs(Xtr[dev_i], ytr[dev_i], Xtr[un_i], np.random.default_rng(777))
    ref, _ = W.end_model(Xtr[un_i], W.majority(L), Xte, yte)
    out = {-1: 0, 0: 1, 1: 2}
    Lo = np.vectorize(out.get)(L)                                            # 0 neg, 1 abstain, 2 pos
    p = (W.majority(L) > 0.5).astype(float)
    T = np.stack([1 - p, p], 1)
    for _ in range(100):
        prior = T.mean(0)
        conf = np.zeros((L.shape[1], 2, 3))
        for j in range(L.shape[1]):
            for o in range(3):
                conf[j, :, o] = T[Lo[:, j] == o].sum(0)
        conf = (conf + 0.1) / (conf + 0.1).sum(2, keepdims=True)
        logp = np.log(prior)[None] + sum(np.log(conf[j][:, Lo[:, j]]).T for j in range(L.shape[1]))
        T = np.exp(logp - logp.max(1, keepdims=True))
        T /= T.sum(1, keepdims=True)
    val, _ = W.end_model(Xtr[un_i], T[:, 1], Xte, yte)
    return val, ref, f"; {len(un_i)} unlabelled / {len(Xte)} test crops, 10 LFs"


def run_dsn(a, run, dev, rng, s):
    from uda import K, Feat, GRL, accuracy, corrupt, sample, train_source
    data, _ = common.load_crops(dev)
    xs, ys = data["train"]
    xt = corrupt(xs)
    xte, yte = corrupt(data["test"][0]), data["test"][1]
    f0, h0 = train_source(xs, ys, a.steps, 128, np.random.default_rng(s + 1), dev)
    ref = accuracy(f0, h0, xte, yte)
    del f0, h0
    sh, ps, pt = Feat().to(dev), Feat().to(dev), Feat().to(dev)
    head = nn.Linear(128, K).to(dev)
    dec = nn.Sequential(nn.Linear(128, 128 * 4 * 4), nn.ReLU(), nn.Unflatten(1, (128, 4, 4)),
                        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1),
                        nn.Tanh()).to(dev)
    disc = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1)).to(dev)
    mods = [sh, ps, pt, head, dec, disc]
    opt = torch.optim.Adam([p for m_ in mods for p in m_.parameters()], 1e-3)

    def diff(a_, b_):
        a_, b_ = a_ - a_.mean(0), b_ - b_.mean(0)
        return ((F.normalize(a_, dim=0).T @ F.normalize(b_, dim=0)) ** 2).mean()
    step = 0
    for step in range(a.steps):
        x, y = sample(xs, 128, rng, ys)
        xtb = sample(xt, 128, rng)
        s_s, s_t, p_s, p_t = sh(x), sh(xtb), ps(x), pt(xtb)
        cls = F.cross_entropy(head(s_s), y)
        rec = F.mse_loss(dec(s_s + p_s), x) + F.mse_loss(dec(s_t + p_t), xtb)
        dl = diff(s_s, p_s) + diff(s_t, p_t)
        lam = 2 / (1 + np.exp(-10 * step / a.steps)) - 1
        d = disc(GRL.apply(torch.cat([s_s, s_t]), lam))[:, 0]
        sim = F.binary_cross_entropy_with_logits(d, torch.cat([torch.ones(128), torch.zeros(128)]).to(dev))
        loss_all = cls + 0.1 * rec + 0.05 * dl + 0.25 * sim
        opt.zero_grad()
        loss_all.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=cls.item(), rec=rec.item(), diff=dl.item())
        if run.out_of_time():
            break
    return accuracy(sh, head, xte, yte), ref, f"; {step + 1} steps, logged loss = source CE"


def run_clustergan(a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr = data["train"][0]
    xte, yte = data["test"]
    nz, nc = 30, 36
    G = nn.Sequential(nn.ConvTranspose2d(nz + nc, 128, 8), nn.BatchNorm2d(128), nn.ReLU(),
                      nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                      nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                      nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
    conv = lambda o: nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),  # noqa: E731
                                   nn.BatchNorm2d(64), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1),
                                   nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Conv2d(128, o, 8), nn.Flatten())
    D, E = conv(1).to(dev), conv(nz + nc).to(dev)
    og = torch.optim.Adam(list(G.parameters()) + list(E.parameters()), 1e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.5, 0.9))
    step = 0
    for step in range(a.steps):
        x = xtr[torch.from_numpy(rng.choice(len(xtr), 64)).to(dev)]
        c = torch.randint(0, nc, (64,), device=dev)
        zn = 0.1 * torch.randn(64, nz, device=dev)
        fake = G(torch.cat([zn, F.one_hot(c, nc).float()], 1)[..., None, None])
        dl = F.softplus(-D(x)).mean() + F.softplus(D(fake.detach())).mean()
        od.zero_grad()
        dl.backward()
        od.step()
        e = E(fake)
        inv = 10 * F.mse_loss(e[:, :nz], zn) + F.cross_entropy(e[:, nz:], c)
        gl = F.softplus(-D(fake)).mean() + inv
        og.zero_grad()
        gl.backward()
        og.step()
        if step % 25 == 0:
            run.log(step, loss=inv.item(), disc=dl.item(), adv=gl.item() - inv.item())
        if run.out_of_time():
            break
    E.eval()
    with torch.no_grad():
        pred = torch.cat([E(xte[k:k + 512])[:, nz:].argmax(1) for k in range(0, len(xte), 512)]).cpu().numpy()
    yt = yte.cpu().numpy()
    v, ch = nmi(yt, pred), nmi_chance(yt, pred)
    return v, ch, f"; ACC {cluster_acc(yt, pred):.3f}, {len(np.unique(pred))} clusters used, {step + 1} steps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    fit = m in ("scargc", "mclassification", "dawid_skene")
    pre = "wslb_" if m == "dawid_skene" else "uab_" if m == "dsn" else "unsb_" if m == "clustergan" else "semib_"
    run = make_run(pre + m, "B5", "S-fit" if fit else "S-train", a.max_min)
    notes = NOTES[m]
    if m in LT:
        val, ref, extra = run_lt(m, a, run, dev, rng, s)
        metric = "balanced test top-1 (36 classes, long-tailed training)"
    elif m == "crmatch":
        val, ref, extra = run_crmatch(a, run, dev, rng, s)
        metric = "test top-1 (36 classes)"
    elif m in ("ladder", "m2"):
        val, ref, extra = run_feat(m, a, run, dev, rng, s)
        metric = "test top-1 (36 classes, R18 features)"
    elif m in ("scargc", "mclassification"):
        val, ref, extra = run_stream(m)
        metric = "mean stream accuracy (steps 1-99)"
    elif m == "dawid_skene":
        val, ref, extra = run_ds()
        metric = "end-model test accuracy (binary)"
    elif m == "dsn":
        val, ref, extra = run_dsn(a, run, dev, rng, s)
        metric = "target test accuracy"
    else:
        val, ref, extra = run_clustergan(a, run, dev, rng, s)
        metric = "NMI"
    if fit:
        ok = val > ref
        reason = "above the reference" if ok else "not above the reference"
    else:
        conv = loss_decreased(run)
        better = val > ref + (0.05 if m == "clustergan" else 0.0)
        ok = conv and better
        reason = "converged, above the reference" if ok else ("no loss decrease" if not conv else "not above the reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes + extra)


if __name__ == "__main__":
    main()
