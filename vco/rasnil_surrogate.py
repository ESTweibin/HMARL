import numpy as np
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel


class IncrementalKriging:
    """
    Kriging with explicit block-inverse incremental update.

    Model:
        y(x) = mu + r(x)^T R^{-1} (y - 1*mu)

    where R_ij = k(x_i, x_j) + noise*I.
    Hyperparameters are fixed between full retrains; incremental updates only
    append one sample and update R^{-1} with block matrix inverse.
    """

    def __init__(self, random_state=0, noise=1e-8):
        self.random_state = random_state
        self.noise = float(noise)

        self.kernel = None
        self.theta = None

        self.X = None
        self.y = None
        self.R = None
        self.R_inv = None
        self.mu = 0.0

    def _build_kernel(self):
        return C(1.0, (1e-4, 1e4)) * RBF(length_scale=1.0, length_scale_bounds=(1e-4, 1e4)) + WhiteKernel(1e-6, (1e-10, 1e-1))

    def _kernel_eval(self, Xa, Xb):
        # Use fitted kernel (fixed hyperparameters between full retrains)
        return self.kernel(Xa, Xb)

    def _recompute_mu(self):
        n = self.X.shape[0]
        one = np.ones((n, 1), dtype=float)
        yv = self.y.reshape(-1, 1)

        a = float(one.T @ self.R_inv @ yv)
        b = float(one.T @ self.R_inv @ one)
        self.mu = a / (b + 1e-18)

    def fit_full(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        self.X, self.y = X, y

        # Fit kernel hyperparameters once (full retrain)
        from sklearn.gaussian_process import GaussianProcessRegressor

        gpr = GaussianProcessRegressor(
            kernel=self._build_kernel(),
            normalize_y=False,
            random_state=self.random_state,
            n_restarts_optimizer=2,
        )
        gpr.fit(X, y)
        self.kernel = gpr.kernel_

        self.R = self._kernel_eval(X, X)
        self.R = 0.5 * (self.R + self.R.T)
        self.R[np.diag_indices_from(self.R)] += self.noise

        self.R_inv = np.linalg.pinv(self.R)
        self._recompute_mu()

    def update_incremental(self, x_new, y_new):
        x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
        y_new = float(y_new)

        if self.X is None or len(self.X) == 0:
            self.fit_full(x_new, np.array([y_new], dtype=float))
            return

        A = self._kernel_eval(self.X, x_new).reshape(-1, 1)
        B = float(self._kernel_eval(x_new, x_new)[0, 0] + self.noise)

        # Block inverse update:
        # R~ = [[R, A], [A^T, B]]
        # R~^-1 = [[R^-1 + R^-1 A C^-1 A^T R^-1,  -R^-1 A C^-1],
        #          [-C^-1 A^T R^-1,                 C^-1       ]]
        # C = B - A^T R^-1 A
        RA = self.R_inv @ A
        C_schur = B - float(A.T @ RA)
        if abs(C_schur) < 1e-14:
            C_schur = 1e-14 if C_schur >= 0 else -1e-14
        C_inv = 1.0 / C_schur

        top_left = self.R_inv + (RA @ RA.T) * C_inv
        top_right = -RA * C_inv
        bottom_left = -RA.T * C_inv
        bottom_right = np.array([[C_inv]], dtype=float)

        self.R_inv = np.block([[top_left, top_right], [bottom_left, bottom_right]])

        # maintain R optionally for debug/consistency
        n_old = self.R.shape[0]
        R_new = np.zeros((n_old + 1, n_old + 1), dtype=float)
        R_new[:n_old, :n_old] = self.R
        R_new[:n_old, n_old:] = A
        R_new[n_old:, :n_old] = A.T
        R_new[n_old, n_old] = B
        self.R = R_new

        self.X = np.vstack([self.X, x_new])
        self.y = np.hstack([self.y, y_new])
        self._recompute_mu()

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        r = self._kernel_eval(self.X, X)  # (n, m)
        one = np.ones((self.X.shape[0], 1), dtype=float)
        yc = (self.y.reshape(-1, 1) - one * self.mu)
        pred = self.mu + r.T @ self.R_inv @ yc
        return pred.reshape(-1)

    def predict_with_std(self, X):
        X = np.asarray(X, dtype=float)
        y = self.predict(X)

        r = self._kernel_eval(self.X, X)  # (n, m)
        kxx = self._kernel_eval(X, X)
        v = self.R_inv @ r
        var = np.diag(kxx) - np.sum(r * v, axis=0)
        var = np.maximum(var, 1e-12)
        return y, np.sqrt(var)


class HybridSurrogate:
    """
    Hybrid-fidelity surrogate:
      y_h(x) ≈ rho * y_l(x) + delta(x)

    - full retrain: refit LF Kriging + residual Kriging
    - incremental LF: update LF Kriging by block-inverse; refresh rho/delta targets
    - incremental HF: update residual Kriging by block-inverse; refresh rho
    """

    def __init__(self, random_state=0):
        self.random_state = random_state
        self.lf_model = IncrementalKriging(random_state=random_state)
        self.delta_model = IncrementalKriging(random_state=random_state + 1234)
        self.rho = 1.0

        self.X_lf = None
        self.y_lf = None
        self.X_hf = None
        self.y_hf = None

    def _fit_delta_model_and_rho_full(self):
        y_lf_on_hf = self.lf_model.predict(self.X_hf)
        denom = float(np.dot(y_lf_on_hf, y_lf_on_hf)) + 1e-12
        self.rho = float(np.dot(self.y_hf, y_lf_on_hf) / denom)
        delta = self.y_hf - self.rho * y_lf_on_hf
        self.delta_model.fit_full(self.X_hf, delta)

    def fit_full(self, X_lf, y_lf, X_hf, y_hf):
        self.X_lf = np.asarray(X_lf, dtype=float)
        self.y_lf = np.asarray(y_lf, dtype=float)
        self.X_hf = np.asarray(X_hf, dtype=float)
        self.y_hf = np.asarray(y_hf, dtype=float)

        self.lf_model.fit_full(self.X_lf, self.y_lf)
        self._fit_delta_model_and_rho_full()

    def update_lf_incremental(self, x_new, y_new):
        x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
        y_new = float(y_new)

        self.X_lf = np.vstack([self.X_lf, x_new])
        self.y_lf = np.hstack([self.y_lf, y_new])

        # True incremental update on LF inverse matrix
        self.lf_model.update_incremental(x_new, y_new)

        # refresh rho and residual targets; keep residual kernel hyperparameters fixed
        y_lf_on_hf = self.lf_model.predict(self.X_hf)
        denom = float(np.dot(y_lf_on_hf, y_lf_on_hf)) + 1e-12
        self.rho = float(np.dot(self.y_hf, y_lf_on_hf) / denom)

        delta_new_targets = self.y_hf - self.rho * y_lf_on_hf
        # keep same X_hf, only target changed -> full on residual is acceptable in this branch
        self.delta_model.fit_full(self.X_hf, delta_new_targets)

    def update_hf_incremental(self, x_new, y_new):
        x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
        y_new = float(y_new)

        self.X_hf = np.vstack([self.X_hf, x_new])
        self.y_hf = np.hstack([self.y_hf, y_new])

        y_lf_on_hf = self.lf_model.predict(self.X_hf)
        denom = float(np.dot(y_lf_on_hf, y_lf_on_hf)) + 1e-12
        self.rho = float(np.dot(self.y_hf, y_lf_on_hf) / denom)

        # incremental append of residual sample (x_new, delta_new)
        delta_new = y_new - self.rho * self.lf_model.predict(x_new)[0]
        if self.delta_model.X is None or len(self.delta_model.X) == 0:
            delta_all = self.y_hf - self.rho * y_lf_on_hf
            self.delta_model.fit_full(self.X_hf, delta_all)
        else:
            self.delta_model.update_incremental(x_new, delta_new)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        y_lf = self.lf_model.predict(X)
        d = self.delta_model.predict(X)
        return self.rho * y_lf + d

    def predict_with_std(self, X):
        X = np.asarray(X, dtype=float)
        y_lf, s_lf = self.lf_model.predict_with_std(X)
        d, s_d = self.delta_model.predict_with_std(X)
        y = self.rho * y_lf + d
        s = np.sqrt((self.rho * s_lf) ** 2 + s_d**2)
        return y, s
