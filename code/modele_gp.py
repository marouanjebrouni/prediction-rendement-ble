"""Le modèle principal : un processus gaussien hiérarchique.

Idée simple : deux situations qui se ressemblent doivent avoir des rendements qui se
ressemblent. Le « noyau » mesure cette ressemblance entre deux lignes du tableau. Ici,
elle additionne plusieurs raisons de se ressembler :

  - même état de la végétation, de l'eau et des températures (images + météo) ;
  - même province (sols, irrigation, savoir-faire) et même espèce ;
  - même année (sécheresse nationale, prix, maladies), avec des voisins qui comptent plus.

Le modèle règle lui-même l'importance de chaque raison, et il donne une incertitude.
"""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

GROUPES = {
    "vegetation": ["ndvi_"],
    "eau": ["pluie_", "eau_", "secheresse_"],
    "chaleur": ["tmax_", "degres_", "jours_chauds"],
}
# nom du réglage : valeur de départ (en t/ha pour les amplitudes)
DEPART = {"a_forme": 0.5, "l_vegetation": 1.5, "l_eau": 1.5, "l_chaleur": 1.5, "a_lineaire": 0.4,
          "a_province": 0.3, "a_espece": 0.15, "a_annee": 0.3, "a_voisins": 0.3, "l_voisins": 1.0,
          "a_province_annee": 0.2, "bruit": 0.3, "bruit_petit": 1.0}
NOMS = list(DEPART)


def colonnes(table):
    return {g: [c for c in table.columns if any(c.startswith(p) for p in prefixes)] for g, prefixes in GROUPES.items()}


class GPHierarchique:
    def __init__(self, iterations=60):
        self.iterations = iterations

    # ---- préparation ----
    def _x(self, d):
        """Variables centrées et réduites, une matrice par groupe."""
        return [torch.tensor(((d[c].fillna(self.mediane[c]) - self.moy[c]) / self.ect[c]).to_numpy(float))
                for c in self.cols.values()]

    @staticmethod
    def _cles(d):
        return {k: np.asarray(d[k]).astype(str) for k in ("adm_id", "ble_dur", "campagne")}, \
            torch.tensor(d[["lat", "lon"]].to_numpy(float))

    # ---- noyau : la ressemblance entre les lignes a et b ----
    def _noyau(self, p, A, B, cle_a, cle_b):
        s = dict(zip(NOMS, torch.exp(p)))
        ka, pa = cle_a
        kb, pb = cle_b
        # un groupe vide (ablation de l'étape 7b) ne compte pas : sinon on diviserait par zéro
        d2 = sum(torch.cdist(a, b) ** 2 / a.shape[1] / s[f"l_{g}"] ** 2 for g, a, b in zip(self.cols, A, B) if a.shape[1])
        K = s["a_forme"] ** 2 * torch.exp(-0.5 * d2)                              # effet courbe des variables
        if A[0].shape[1]:
            K = K + s["a_lineaire"] ** 2 * (A[0] @ B[0].T) / A[0].shape[1]        # effet droit du NDVI
        meme = {k: torch.tensor(ka[k][:, None] == kb[k][None, :]) for k in ka}
        K = K + s["a_province"] ** 2 * meme["adm_id"]
        K = K + s["a_espece"] ** 2 * (meme["adm_id"] & meme["ble_dur"])
        dist = torch.cdist(pa, pb)
        K = K + s["a_annee"] ** 2 * meme["campagne"]
        K = K + s["a_voisins"] ** 2 * meme["campagne"] * torch.exp(-dist / s["l_voisins"])
        K = K + s["a_province_annee"] ** 2 * (meme["campagne"] & meme["adm_id"])
        return K

    @staticmethod
    def _bruit(p, surface):
        s = dict(zip(NOMS, torch.exp(p)))
        return s["bruit"] ** 2 * (1 + s["bruit_petit"] * 1000 / torch.tensor(np.asarray(surface, float)))

    # ---- apprentissage ----
    def fit(self, d):
        d = d.reset_index(drop=True)
        self.cols = colonnes(d)
        tout = [c for g in self.cols.values() for c in g]
        self.cols = {g: [c for c in cs if d[c].notna().any() and d[c].std() > 1e-9] for g, cs in self.cols.items()}
        tout = [c for g in self.cols.values() for c in g]
        self.mediane, self.moy, self.ect = d[tout].median(), d[tout].mean(), d[tout].std()
        self.y_moy = d.rendement.mean()
        y = torch.tensor((d.rendement - self.y_moy).to_numpy())
        self.X, self.cle = self._x(d), self._cles(d)
        p0 = torch.log(torch.tensor(list(DEPART.values())))
        p = p0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([p], max_iter=self.iterations, line_search_fn="strong_wolfe", tolerance_change=1e-5)

        def cout():
            """Vraisemblance négative + rappel doux vers les valeurs de départ (évite le surapprentissage)."""
            opt.zero_grad()
            K = self._noyau(p, self.X, self.X, self.cle, self.cle) + torch.diag(self._bruit(p, d.surface_ha))
            C = torch.linalg.cholesky(K)
            z = torch.linalg.solve_triangular(C, y[:, None], upper=False)
            c = 0.5 * (z ** 2).sum() + torch.log(torch.diag(C)).sum() + 0.5 * ((p - p0) ** 2).sum()
            c.backward()
            return c

        opt.step(cout)
        self.p = p.detach()
        self.C = torch.linalg.cholesky(self._noyau(self.p, self.X, self.X, self.cle, self.cle)
                                       + torch.diag(self._bruit(self.p, d.surface_ha)))
        self.alpha = torch.cholesky_solve(y[:, None], self.C)[:, 0]
        self.entrainement = d
        return self

    # ---- prévision ----
    def predict(self, d, ecart_type=False):
        d = d.reset_index(drop=True)
        X, cle = self._x(d), self._cles(d)
        K = self._noyau(self.p, X, self.X, cle, self.cle)
        m = (K @ self.alpha).numpy() + self.y_moy
        if not ecart_type:
            return m
        v = torch.linalg.solve_triangular(self.C, K.T, upper=False)
        s = dict(zip(NOMS, torch.exp(self.p)))
        k0 = (sum(s[a] ** 2 for a in ("a_forme", "a_province", "a_espece", "a_annee", "a_voisins", "a_province_annee"))
              + s["a_lineaire"] ** 2 * (X[0] ** 2).sum(1) / max(X[0].shape[1], 1))
        var = k0 - (v ** 2).sum(0) + self._bruit(self.p, d.surface_ha)
        return m, torch.sqrt(torch.clamp(var, min=1e-6)).numpy()

    def reglages(self):
        return {n: float(v) for n, v in zip(NOMS, torch.exp(self.p))}
