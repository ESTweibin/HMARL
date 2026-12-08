import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel


class HybridSurrogate:
    """
    Hybrid-fidelity Kriging-like surrogate:
      y_h(x) ≈ rho * y_l(x) + delta(x)

    This implementation provides:
    - full retraining
    - LF-only incremental update API
    - HF-only incremental update API

    Note: sklearn GP has no true matrix-inverse incremental update API,
    so "incremental" here reuses historical data split and retrains only
    the required component (LF GP or delta GP), matching paper workflow intent.
    """

    def __init__(self, random_state=0):
        self.random_state = random_state
        self.lf_model = None
        self.delta_model = None
        self.rho = 1.0

        self.X_lf = None
        self.y_lf = None
        self.X_hf = None
        self.y_hf = None

    def _build_gp(self):
        kernel = (
            C(1.0, (1e-4, 1e4))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-4, 1e4))
            + WhiteKernel(1e-6, (1e-10, 1e-1))
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            random_state=self.random_state,
            n_restarts_optimizer=2,
        )

    def _fit_lf_model(self):
        self.lf_model = self._build_gp()
        self.lf_model.fit(self.X_lf, self.y_lf)

    def _fit_delta_model_and_rho(self):
        y_lf_on_hf = self.lf_model.predict(self.X_hf)
        denom = float(np.dot(y_lf_on_hf, y_lf_on_hf)) + 1e-12
        self.rho = float(np.dot(self.y_hf, y_lf_on_hf) / denom)

        delta = self.y_hf - self.rho * y_lf_on_hf
        self.delta_model = self._build_gp()
        self.delta_model.fit(self.X_hf, delta)

    def fit_full(self, X_lf, y_lf, X_hf, y_hf):
        self.X_lf = np.asarray(X_lf, dtype=float)
        self.y_lf = np.asarray(y_lf, dtype=float)
        self.X_hf = np.asarray(X_hf, dtype=float)
        self.y_hf = np.asarray(y_hf, dtype=float)

        self._fit_lf_model()
        self._fit_delta_model_and_rho()

    def update_lf_incremental(self, x_new, y_new):
        x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
        y_new = np.asarray([y_new], dtype=float)

        self.X_lf = np.vstack([self.X_lf, x_new])
        self.y_lf = np.hstack([self.y_lf, y_new])

        # LF updated -> refit LF model and refresh (rho, delta)
        self._fit_lf_model()
        self._fit_delta_model_and_rho()

    def update_hf_incremental(self, x_new, y_new):
        x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
        y_new = np.asarray([y_new], dtype=float)

        self.X_hf = np.vstack([self.X_hf, x_new])
        self.y_hf = np.hstack([self.y_hf, y_new])

        # HF updated -> keep LF model, refresh (rho, delta)
        self._fit_delta_model_and_rho()

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        y_lf = self.lf_model.predict(X)
        d = self.delta_model.predict(X)
        return self.rho * y_lf + d

    def predict_with_std(self, X):
        X = np.asarray(X, dtype=float)
        y_lf, s_lf = self.lf_model.predict(X, return_std=True)
        d, s_d = self.delta_model.predict(X, return_std=True)
        y = self.rho * y_lf + d
        s = np.sqrt((self.rho * s_lf) ** 2 + s_d**2)
        return y, s
