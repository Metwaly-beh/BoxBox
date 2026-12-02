"""Person 2 unit tests: finite-difference gradient checking (NumPy NN) & sequence models.

Verifies every differentiable layer (Dense, Conv1D valid/symmetric/causal, LayerNorm,
Dropout, LastTimestep), activation, NaN-masked loss, full Sequential MLP & Conv1D
networks, optimizers/schedulers, pure-NumPy MLP & Temporal CNN, and PyTorch 1D-CNN & GRU.

Run with ``python -m unittest discover -s tests -v``.
"""
from __future__ import annotations

import unittest
import warnings

import numpy as np

from pitwall.clean import clean_laps
from pitwall.config import Config
from pitwall.features import build_features, feature_columns
from pitwall.models import Persistence, masked_mae
from pitwall.nn import (
    Adam,
    Conv1D,
    CosineAnnealingLR,
    Dense,
    Dropout,
    HuberLoss,
    LastTimestep,
    LayerNorm,
    LeakyReLU,
    Linear,
    MAELoss,
    MLPConfig,
    MSELoss,
    NumPyCNNConfig,
    NumPyMLPRegressor,
    NumPyTemporalCNNRegressor,
    ReLU,
    ReduceLROnPlateau,
    SGD,
    Sequential,
    SiLU,
    Sigmoid,
    StepLR,
    Tanh,
    clip_grad_norm,
)
from pitwall.pit_loss import circuit_pit_loss, estimate_stop_losses, lookup_pit_loss
from pitwall.sequence import (
    SequenceConfig,
    SequencePaceRegressor,
    build_stint_sequences,
    torch_available,
)
from pitwall.splits import apply_split, make_split
from pitwall.strategy import fresh_deg_prior, recommend, scenario_from_row
from pitwall.synthetic import make_season


def numerical_grad(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient of scalar ``fn()`` w.r.t. mutable array ``arr``."""
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        pos = float(fn())
        arr[idx] = orig - eps
        neg = float(fn())
        arr[idx] = orig
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def max_rel_error(analytical: np.ndarray, numeric: np.ndarray, floor: float = 1e-8) -> float:
    denom = np.maximum(np.abs(analytical) + np.abs(numeric), floor)
    return float(np.max(np.abs(analytical - numeric) / denom))


class TestNumericalGradientChecking(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)

    def test_dense_gradients_input_weights_bias(self):
        layer = Dense(5, 4, init="xavier", seed=7)
        x = self.rng.normal(size=(6, 5))
        proj = self.rng.normal(size=(6, 4))

        def scalar_loss():
            return float((layer.forward(x) * proj).sum())

        layer.forward(x)
        dx_ana = layer.backward(proj)
        self.assertLess(max_rel_error(dx_ana, numerical_grad(scalar_loss, x)), 1e-6)
        self.assertLess(max_rel_error(layer.W.grad, numerical_grad(scalar_loss, layer.W.value)), 1e-6)
        self.assertLess(max_rel_error(layer.b.grad, numerical_grad(scalar_loss, layer.b.value)), 1e-6)

    def test_conv1d_gradients_valid_symmetric_and_causal(self):
        for padding in (0, 1, (2, 0)):
            with self.subTest(padding=padding):
                conv = Conv1D(4, 3, kernel_size=3, padding=padding, init="xavier", seed=9)
                x = self.rng.normal(size=(3, 6, 4))
                out = conv.forward(x)
                proj = self.rng.normal(size=out.shape)

                def scalar_loss():
                    return float((conv.forward(x) * proj).sum())

                dx_ana = conv.backward(proj)
                self.assertLess(max_rel_error(dx_ana, numerical_grad(scalar_loss, x)), 1e-6)
                self.assertLess(max_rel_error(conv.W.grad, numerical_grad(scalar_loss, conv.W.value)), 1e-6)
                self.assertLess(max_rel_error(conv.b.grad, numerical_grad(scalar_loss, conv.b.value)), 1e-6)

    def test_layernorm_gradients_2d_and_3d(self):
        for shape in ((5, 6), (3, 4, 6)):
            with self.subTest(shape=shape):
                ln = LayerNorm(6)
                ln.gamma.value[...] = self.rng.uniform(0.5, 1.5, size=6)
                ln.beta.value[...] = self.rng.normal(scale=0.3, size=6)
                x = self.rng.normal(size=shape)
                proj = self.rng.normal(size=shape)

                def scalar_loss():
                    return float((ln.forward(x) * proj).sum())

                ln.forward(x)
                dx_ana = ln.backward(proj)
                self.assertLess(max_rel_error(dx_ana, numerical_grad(scalar_loss, x)), 1e-6)
                self.assertLess(max_rel_error(ln.gamma.grad, numerical_grad(scalar_loss, ln.gamma.value)), 1e-6)
                self.assertLess(max_rel_error(ln.beta.grad, numerical_grad(scalar_loss, ln.beta.value)), 1e-6)

    def test_dropout_eval_is_identity_and_train_scales_expectation(self):
        drop = Dropout(p=0.25, seed=0)
        x = np.ones((2000, 10))
        y_train = drop.train().forward(x)
        self.assertAlmostEqual(float(y_train.mean()), 1.0, delta=0.05)
        np.testing.assert_allclose(drop.backward(np.ones_like(x)), y_train)
        np.testing.assert_allclose(drop.eval().forward(x), x)

    def test_all_activations_pass_numerical_gradient_check(self):
        x_base = self.rng.normal(size=(4, 5))
        x_base = np.where(np.abs(x_base) < 0.05, 0.25, x_base)
        proj = self.rng.normal(size=(4, 5))

        for act in (Sigmoid(), Tanh(), ReLU(), LeakyReLU(0.05), SiLU(), Linear()):
            x = x_base.copy()

            def scalar_loss():
                return float((act.forward(x) * proj).sum())

            act.forward(x)
            dx_ana = act.backward(proj)
            self.assertLess(max_rel_error(dx_ana, numerical_grad(scalar_loss, x)), 1e-6, type(act).__name__)

    def test_all_losses_with_nan_masks_pass_gradient_check_and_invariance(self):
        y_true = self.rng.normal(size=(6, 5))
        y_true[0, 3:] = np.nan
        y_true[4, 4] = np.nan

        for loss_fn in (MSELoss(), MAELoss(), HuberLoss(delta=0.6)):
            y_pred = np.where(np.isfinite(y_true), y_true, 0.0) + self.rng.choice(
                [-0.9, -0.25, 0.25, 0.9], size=(6, 5)
            )
            grad_ana = loss_fn.backward(y_pred, y_true)
            grad_num = numerical_grad(lambda lf=loss_fn, yp=y_pred: lf.forward(yp, y_true), y_pred)
            self.assertLess(max_rel_error(grad_ana, grad_num), 1e-6, type(loss_fn).__name__)
            self.assertEqual(float(np.abs(grad_ana[np.isnan(y_true)]).max()), 0.0)

            # Perturbing predictions at NaN target locations must have zero effect on loss or gradient.
            y_pert = y_pred.copy()
            y_pert[np.isnan(y_true)] = 1e6
            self.assertEqual(loss_fn.forward(y_pred, y_true), loss_fn.forward(y_pert, y_true))
            np.testing.assert_array_equal(grad_ana, loss_fn.backward(y_pert, y_true))

    def test_all_nan_batch_is_safe_and_warning_free(self):
        y_nan = np.full((3, 5), np.nan)
        pred = np.ones((3, 5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for loss_fn in (MSELoss(), MAELoss(), HuberLoss(1.0)):
                self.assertEqual(loss_fn.forward(pred, y_nan), 0.0)
                np.testing.assert_array_equal(loss_fn.backward(pred, y_nan), np.zeros_like(pred))
        self.assertEqual(caught, [])

    def test_full_deep_mlp_and_causal_conv1d_sequential_gradient_checks(self):
        loss_fn = HuberLoss(delta=0.8)
        y = self.rng.normal(size=(4, 3))
        y[2, 2] = np.nan

        # 1. Deep MLP
        mlp_net = Sequential([
            Dense(4, 6, init="xavier", seed=1, name="fc1"),
            LayerNorm(6, name="ln1"),
            SiLU(),
            Dense(6, 5, init="xavier", seed=2, name="fc2"),
            Tanh(),
            Dense(5, 3, init="xavier", seed=3, name="head"),
        ])
        x_mlp = self.rng.normal(size=(4, 4))
        mlp_net.backward(loss_fn.backward(mlp_net.forward(x_mlp), y))
        for p in mlp_net.parameters():
            num = numerical_grad(lambda: loss_fn.forward(mlp_net.forward(x_mlp), y), p.value)
            self.assertLess(max_rel_error(p.grad.copy(), num), 1e-6, f"MLP param {p.name}")

        # 2. Causal Conv1D sequence network in pure NumPy
        cnn_net = Sequential([
            Conv1D(3, 4, kernel_size=3, padding=(2, 0), init="xavier", seed=4, name="conv1"),
            LayerNorm(4, name="ln1"),
            Tanh(),
            Conv1D(4, 4, kernel_size=3, padding=(2, 0), init="xavier", seed=5, name="conv2"),
            SiLU(),
            LastTimestep(),
            Dense(4, 3, init="xavier", seed=6, name="head"),
        ])
        x_seq = self.rng.normal(size=(4, 5, 3))
        cnn_net.backward(loss_fn.backward(cnn_net.forward(x_seq), y))
        for p in cnn_net.parameters():
            num = numerical_grad(lambda: loss_fn.forward(cnn_net.forward(x_seq), y), p.value)
            self.assertLess(max_rel_error(p.grad.copy(), num), 1e-6, f"CNN param {p.name}")


class TestOptimizersAndSchedulers(unittest.TestCase):
    def test_sgd_and_adam_converge_on_quadratic_regression(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 3))
        Y = X[:, [0]] ** 2 - 0.5 * X[:, [1]] + 0.3 * X[:, [2]]
        loss_fn = MSELoss()

        for opt_cls, lr in ((SGD, 0.05), (Adam, 0.02)):
            net = Sequential([Dense(3, 16, init="he", seed=0), ReLU(), Dense(16, 1, init="xavier", seed=1)])
            opt = opt_cls(net.parameters(), lr=lr, weight_decay=1e-4)
            init_loss = loss_fn.forward(net.forward(X), Y)
            for _ in range(120):
                net.backward(loss_fn.backward(net.forward(X), Y))
                clip_grad_norm(net.parameters(), 5.0)
                opt.step()
            self.assertLess(loss_fn.forward(net.forward(X), Y), 0.1 * init_loss, opt_cls.__name__)

    def test_decoupled_weight_decay_shrinks_weights_not_biases(self):
        layer = Dense(3, 2, seed=0)
        layer.W.value[...] = 4.0
        layer.b.value[...] = 4.0
        opt = Adam(layer.parameters(), lr=0.1, weight_decay=0.5, decoupled_wd=True)
        opt.zero_grad()
        opt.step()
        self.assertTrue(np.all(layer.W.value < 4.0))
        np.testing.assert_allclose(layer.b.value, 4.0)

    def test_schedulers_adjust_learning_rate(self):
        layer = Dense(2, 2, seed=0)
        opt = Adam(layer.parameters(), lr=1e-2)
        cos = CosineAnnealingLR(opt, t_max=10, eta_min=1e-4)
        lrs = [cos.step() for _ in range(10)]
        self.assertGreater(lrs[0], lrs[-1])
        self.assertAlmostEqual(lrs[-1], 1e-4, places=8)

        opt2 = Adam(layer.parameters(), lr=1e-2)
        step = StepLR(opt2, step_size=3, gamma=0.5)
        for _ in range(3):
            step.step()
        self.assertAlmostEqual(opt2.lr, 5e-3, places=8)

        opt3 = Adam(layer.parameters(), lr=1e-2)
        plat = ReduceLROnPlateau(opt3, factor=0.5, patience=2)
        plat.step(1.0)
        plat.step(1.0)
        plat.step(1.0)
        self.assertAlmostEqual(opt3.lr, 5e-3, places=8)


class TestPart2ModelsOnSyntheticRaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config()
        cls.raw = make_season(n_races=10, seed=5)
        clean, _ = clean_laps(cls.raw, cls.cfg)
        cls.data = build_features(clean, cls.cfg)
        cls.parts = apply_split(cls.data, make_split(cls.data, cls.cfg))
        cls.numeric, cls.cat = feature_columns(cls.data, cls.cfg)
        cls.feats = [*cls.numeric, *cls.cat]

    def test_numpy_mlp_and_numpy_cnn_beat_persistence_and_plug_into_strategy(self):
        X_tr, Y_tr = self.parts["train"][self.feats], self.parts["train"][self.cfg.target_cols].to_numpy(dtype=float)
        X_va, Y_va = self.parts["val"][self.feats], self.parts["val"][self.cfg.target_cols].to_numpy(dtype=float)
        X_te, Y_te = self.parts["test"][self.feats], self.parts["test"][self.cfg.target_cols].to_numpy(dtype=float)
        naive_mae = masked_mae(Y_te, Persistence(self.cfg.horizon).predict(X_te))

        mlp = NumPyMLPRegressor(
            self.numeric, self.cat, horizon=self.cfg.horizon,
            mlp_cfg=MLPConfig(hidden_dims=(64, 32), epochs=30, patience=8, seed=42),
        ).fit(X_tr, Y_tr, X_va, Y_va)
        pred_mlp = mlp.predict(X_te)
        self.assertEqual(pred_mlp.shape, Y_te.shape)
        self.assertTrue(np.isfinite(pred_mlp).all())
        self.assertLess(masked_mae(Y_te, pred_mlp), naive_mae)

        np_cnn = NumPyTemporalCNNRegressor(
            self.numeric, self.cat, horizon=self.cfg.horizon,
            cnn_cfg=NumPyCNNConfig(channels=24, seq_len=5, epochs=18, patience=6, seed=42),
        ).fit(self.parts["train"], Y_tr, self.parts["val"], Y_va)
        pred_cnn = np_cnn.predict(self.parts["test"])
        self.assertEqual(pred_cnn.shape, Y_te.shape)
        self.assertTrue(np.isfinite(pred_cnn).all())
        self.assertLess(masked_mae(Y_te, pred_cnn), naive_mae)

        # Verify both models plug cleanly into Person 1's pit-wall simulator.
        pit_table = circuit_pit_loss(estimate_stop_losses(self.raw, self.cfg))
        deg_prior = fresh_deg_prior(self.parts["train"])
        sample = self.parts["test"][self.parts["test"]["Stint"] == 1].iloc[10]
        pit_loss = lookup_pit_loss(pit_table, sample["circuit"], self.cfg)
        for model in (mlp, np_cnn):
            sc = scenario_from_row(self.parts["test"], sample.name, model, self.feats, self.cfg, pit_loss, deg_prior)
            rec = recommend(sc, self.cfg.window_tolerance_s)
            self.assertEqual(sc.forecast.shape, (self.cfg.horizon,))
            self.assertIn(rec.action, ("BOX", "STAY_OUT"))

    def test_stint_sequence_builder_is_strictly_causal_and_stint_isolated(self):
        df = self.parts["val"].head(80).copy()
        x_flat = np.arange(len(df) * 2, dtype=np.float32).reshape(len(df), 2)
        seq = build_stint_sequences(df, x_flat, seq_len=4)
        self.assertEqual(seq.shape, (len(df), 4, 3))
        np.testing.assert_allclose(seq[:, -1, :2], x_flat)
        np.testing.assert_allclose(seq[:, -1, 2], np.ones(len(df)))
        for _, g in df.groupby(["race_id", "Driver", "Stint"]):
            first_idx = int(g.sort_values("LapNumber").index[0])
            self.assertEqual(float(seq[first_idx, :-1, 2].sum()), 0.0)

    @unittest.skipUnless(torch_available(), "PyTorch not installed")
    def test_temporal_cnn_and_gru_beat_persistence(self):
        Y_tr = self.parts["train"][self.cfg.target_cols].to_numpy(dtype=float)
        Y_va = self.parts["val"][self.cfg.target_cols].to_numpy(dtype=float)
        Y_te = self.parts["test"][self.cfg.target_cols].to_numpy(dtype=float)
        naive_mae = masked_mae(Y_te, Persistence(self.cfg.horizon).predict(self.parts["test"][self.feats]))

        for arch in ("cnn", "gru"):
            model = SequencePaceRegressor(
                self.numeric, self.cat, horizon=self.cfg.horizon,
                seq_cfg=SequenceConfig(arch=arch, seq_len=8, hidden_dim=32, num_layers=2, epochs=15, patience=6, seed=42),
            ).fit(self.parts["train"], Y_tr, self.parts["val"], Y_va)
            pred = model.predict(self.parts["test"])
            self.assertEqual(pred.shape, Y_te.shape)
            self.assertTrue(np.isfinite(pred).all())
            self.assertLess(masked_mae(Y_te, pred), naive_mae, f"{arch} did not beat persistence")


if __name__ == "__main__":
    unittest.main()
