"""Unit tests and finite-difference gradient checks for Part 2 (neural library, MLP, Temporal 1D-CNN)."""
import unittest
import warnings

import numpy as np
import pandas as pd

from pitwall.activations import (
    linear,
    linear_backward,
    relu,
    relu_backward,
    sigmoid,
    sigmoid_backward,
    tanh,
    tanh_backward,
)
from pitwall.clean import clean_laps
from pitwall.config import Config
from pitwall.evaluate import cumulative_mae
from pitwall.features import build_features, feature_columns
from pitwall.layers import Conv1D, Dense
from pitwall.losses import (
    masked_huber,
    masked_huber_grad,
    masked_mae,
    masked_mae_grad,
    masked_mse,
    masked_mse_grad,
)
from pitwall.neural import NumpyMLP, TemporalCNN, _FeatureEncoder, build_stint_sequences
from pitwall.optimizers import Adam, SGD
from pitwall.pit_loss import circuit_pit_loss, estimate_stop_losses, lookup_pit_loss
from pitwall.splits import apply_split, make_split
from pitwall.strategy import fresh_deg_prior, recommend, scenario_from_row
from pitwall.synthetic import make_season


def numerical_gradient(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Centered finite-difference gradient of scalar function `fn()` w.r.t. array `arr` (mutated in-place)."""
    grad = np.zeros_like(arr, dtype=float)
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


class TestGradients(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_dense_gradients_match_finite_differences(self):
        x = self.rng.normal(size=(5, 4))
        w_out = self.rng.normal(size=(5, 3))
        layer = Dense(4, 3, rng=self.rng)

        y = layer.forward(x)
        dx = layer.backward(w_out)

        num_dx = numerical_gradient(lambda: np.sum(layer.forward(x) * w_out), x)
        num_dw = numerical_gradient(lambda: np.sum(layer.forward(x) * w_out), layer.W)
        num_db = numerical_gradient(lambda: np.sum(layer.forward(x) * w_out), layer.b)

        np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(layer.dW, num_dw, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(layer.db, num_db, rtol=1e-5, atol=1e-6)

    def test_conv1d_gradients_valid_and_causal(self):
        for padding in (0, (2, 0), 1):
            with self.subTest(padding=padding):
                x = self.rng.normal(size=(3, 6, 4))
                conv = Conv1D(4, 3, kernel_size=3, padding=padding, rng=self.rng)
                out = conv.forward(x)
                upstream = self.rng.normal(size=out.shape)
                dx = conv.backward(upstream)

                num_dx = numerical_gradient(lambda: np.sum(conv.forward(x) * upstream), x)
                num_dw = numerical_gradient(lambda: np.sum(conv.forward(x) * upstream), conv.W)
                num_db = numerical_gradient(lambda: np.sum(conv.forward(x) * upstream), conv.b)

                np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(conv.dW, num_dw, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(conv.db, num_db, rtol=1e-5, atol=1e-6)

    def test_activation_gradients_match_finite_differences(self):
        x = np.array([[-1.3, -0.4, 0.5, 1.7], [0.2, -0.9, 1.1, -0.3]])
        upstream = self.rng.normal(size=x.shape)
        for fwd, bwd in (
            (relu, relu_backward),
            (tanh, tanh_backward),
            (sigmoid, sigmoid_backward),
            (linear, linear_backward),
        ):
            with self.subTest(act=fwd.__name__):
                got = bwd(upstream, x)
                want = numerical_gradient(lambda f=fwd: np.sum(f(x) * upstream), x)
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_masked_loss_gradients_match_finite_differences(self):
        y = np.array([[1.0, np.nan, -0.5], [0.2, 2.0, np.nan], [-1.2, 0.3, 0.8]])
        pred = np.array([[0.4, 9.0, 0.1], [1.9, -0.3, -4.0], [-0.4, 1.8, -0.2]])

        for loss_fn, grad_fn in (
            (masked_mse, masked_mse_grad),
            (masked_mae, masked_mae_grad),
            (masked_huber, masked_huber_grad),
        ):
            with self.subTest(loss=loss_fn.__name__):
                got = grad_fn(y, pred)
                self.assertTrue(np.all(got[~np.isfinite(y)] == 0.0))
                want = numerical_gradient(lambda lf=loss_fn: lf(y, pred), pred)
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_empty_mask_loss_is_safe_and_warning_free(self):
        y = np.full((3, 5), np.nan)
        pred = np.ones((3, 5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for loss_fn, grad_fn in (
                (masked_mse, masked_mse_grad),
                (masked_mae, masked_mae_grad),
                (masked_huber, masked_huber_grad),
            ):
                self.assertEqual(loss_fn(y, pred), 0.0)
                np.testing.assert_array_equal(grad_fn(y, pred), np.zeros_like(pred))
        self.assertEqual(caught, [])

    def test_end_to_end_mlp_and_cnn_parameter_gradients(self):
        x = self.rng.normal(size=(4, 5))
        y = np.array([[0.2, np.nan, 0.4], [-0.1, 0.3, 0.0], [0.5, -0.2, np.nan], [0.1, 0.2, -0.3]])
        mlp = NumpyMLP(hidden=(6, 4), activation="tanh", loss="huber", seed=1)
        mlp._init_layers(5, 3, self.rng)
        pred = mlp._forward(x, cache=True)
        mlp._backward(masked_huber_grad(y, pred))
        for i, layer in enumerate(mlp._layers()):
            for pname, (param, grad) in zip(("W", "b"), layer.parameters()):
                want = numerical_gradient(lambda: masked_huber(y, mlp._forward(x, cache=False)), param)
                np.testing.assert_allclose(grad, want, rtol=1e-5, atol=1e-6, err_msg=f"mlp layer {i} {pname}")

        seq = self.rng.normal(size=(4, 5, 3))
        cnn = TemporalCNN(channels=4, seq_len=5, kernel_size=3, activation="tanh", loss="mse", seed=1)
        cnn._init_layers(3, 3, self.rng)
        pred_c = cnn._forward(seq, cache=True)
        cnn._backward(masked_mse_grad(y, pred_c))
        for i, layer in enumerate(cnn._layers()):
            for pname, (param, grad) in zip(("W", "b"), layer.parameters()):
                want = numerical_gradient(lambda: masked_mse(y, cnn._forward(seq, cache=False)), param)
                np.testing.assert_allclose(grad, want, rtol=1e-5, atol=1e-6, err_msg=f"cnn layer {i} {pname}")


class TestOptimizers(unittest.TestCase):
    def test_sgd_momentum_and_adam_minimize_quadratic(self):
        target = np.array([2.5, -1.5, 0.8])
        for opt in (SGD(lr=0.1, momentum=0.9), Adam(lr=0.1)):
            w = np.zeros(3, dtype=float)
            for _ in range(150):
                grad = 2.0 * (w - target)
                opt.step([(w, grad)])
            np.testing.assert_allclose(w, target, atol=1e-2)

    def test_weight_decay_shrinks_weights_toward_zero(self):
        for opt in (SGD(lr=0.1, momentum=0.0, weight_decay=0.5), Adam(lr=0.1, weight_decay=0.5)):
            w = np.array([4.0, -4.0])
            opt.step([(w, np.zeros_like(w))])
            self.assertTrue(np.all(np.abs(w) < 4.0))


class TestNeuralModels(unittest.TestCase):
    def test_masked_targets_ignore_nan_positions(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40), "Compound": ["SOFT"] * 40})
        Y = np.column_stack([0.5 * X["a"] - 0.2 * X["b"] + h for h in range(5)])
        Y[::3, 2:] = np.nan

        pred = rng.normal(size=Y.shape)
        pred_perturbed = pred.copy()
        pred_perturbed[~np.isfinite(Y)] = 1e6
        for loss_fn, grad_fn in (
            (masked_mse, masked_mse_grad),
            (masked_mae, masked_mae_grad),
            (masked_huber, masked_huber_grad),
        ):
            self.assertEqual(loss_fn(Y, pred), loss_fn(Y, pred_perturbed))
            np.testing.assert_array_equal(grad_fn(Y, pred), grad_fn(Y, pred_perturbed))

        m1 = NumpyMLP(hidden=16, epochs=25, seed=9).fit(X, Y)
        m2 = NumpyMLP(hidden=16, epochs=25, seed=9).fit(X, Y.copy())
        self.assertTrue(np.isfinite(m1.predict(X)).all())
        np.testing.assert_allclose(m1.predict(X), m2.predict(X))

    def test_encoder_uses_training_stats_only_and_handles_all_nan_column(self):
        train = pd.DataFrame({"x": [0.0, 2.0, np.nan], "empty": [np.nan, np.nan, np.nan], "Compound": ["SOFT", "HARD", "SOFT"]})
        test = pd.DataFrame({"x": [100.0], "empty": [np.nan], "Compound": ["MEDIUM"]})
        enc = _FeatureEncoder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x_tr = enc.fit_transform(train)
        self.assertEqual(caught, [])
        self.assertTrue(np.isfinite(x_tr).all())
        x_te = enc.transform(test)
        self.assertEqual(x_te.shape[1], x_tr.shape[1])
        self.assertGreater(x_te[0, 0], 50.0)   # scaled by train mean/std, not test

    def test_early_stopping_on_validation_halts_before_max_epochs(self):
        rng = np.random.default_rng(11)
        X_tr = rng.normal(size=(60, 4))
        Y_tr = np.tile(X_tr[:, :1], (1, 5)) + 0.1 * rng.normal(size=(60, 5))
        X_va = rng.normal(size=(40, 4))
        Y_va = rng.normal(size=(40, 5)) * 2.0   # unrelated val targets trigger plateau/early stop
        mlp = NumpyMLP(hidden=32, epochs=200, lr=0.05, lr_decay=0.01, patience=5, seed=3)
        mlp.fit(X_tr, Y_tr, X_va, Y_va)
        self.assertLess(len(mlp.history_), 200)
        self.assertLessEqual(mlp.best_epoch_, len(mlp.history_) - 1)

    def test_build_stint_sequences_is_causal_and_stint_isolated(self):
        df = pd.DataFrame({
            "race_id": ["r1"] * 5,
            "Driver": ["VER"] * 5,
            "Stint": [1, 1, 1, 2, 2],
            "LapNumber": [2, 3, 4, 6, 7],
            "feat": [10.0, 20.0, 30.0, 100.0, 200.0],
        })
        enc = _FeatureEncoder()
        enc.fit_transform(df[["feat"]])
        seqs = build_stint_sequences(df, enc, ["feat"], seq_len=3)
        self.assertEqual(seqs.shape, (5, 3, 2))
        # Row 0 (lap 2, stint 1): 2 padded steps (valid=0), 1 real step (valid=1)
        np.testing.assert_array_equal(seqs[0, :, 1], [0.0, 0.0, 1.0])
        # Row 3 (lap 6, stint 2): must NOT see stint 1 laps (only 1 valid step)
        np.testing.assert_array_equal(seqs[3, :, 1], [0.0, 0.0, 1.0])
        # Row 4 (lap 7, stint 2): sees lap 6 and lap 7 only
        np.testing.assert_array_equal(seqs[4, :, 1], [0.0, 1.0, 1.0])

    def test_mlp_and_temporal_cnn_beat_persistence_and_produce_pit_recommendation(self):
        cfg = Config()
        raw = make_season(n_races=8, seed=5)
        clean, _ = clean_laps(raw, cfg)
        data = build_features(clean, cfg)
        parts = apply_split(data, make_split(data, cfg))
        numeric, cat = feature_columns(data, cfg)
        feats = [*numeric, *cat]

        X_tr, Y_tr = parts["train"][feats], parts["train"][cfg.target_cols].to_numpy()
        X_va, Y_va = parts["val"][feats], parts["val"][cfg.target_cols].to_numpy()
        X_te, Y_te = parts["test"][feats], parts["test"][cfg.target_cols].to_numpy()

        naive = np.repeat(X_te[["lag_delta_0"]].to_numpy(dtype=float), cfg.horizon, axis=1)
        naive_mae = masked_mae(Y_te, naive)

        mlp = NumpyMLP(hidden=32, epochs=80, patience=15, seed=cfg.seed).fit(X_tr, Y_tr, X_va, Y_va)
        mlp_pred = mlp.predict(X_te)
        self.assertEqual(mlp_pred.shape, Y_te.shape)
        self.assertLess(masked_mae(Y_te, mlp_pred), naive_mae)
        self.assertLess(cumulative_mae(Y_te, mlp_pred), cumulative_mae(Y_te, naive))

        cnn = TemporalCNN(channels=24, seq_len=5, epochs=80, patience=15, seed=cfg.seed).fit_df(
            parts["train"], feats, cfg.target_cols, parts["val"]
        )
        cnn_pred = cnn.predict_df(parts["test"])
        self.assertEqual(cnn_pred.shape, Y_te.shape)
        self.assertLess(masked_mae(Y_te, cnn_pred), naive_mae)
        self.assertLess(cumulative_mae(Y_te, cnn_pred), cumulative_mae(Y_te, naive))

        # Both models plug into the Part 1 pit-wall simulator cleanly
        pit_table = circuit_pit_loss(estimate_stop_losses(raw, cfg))
        deg_prior = fresh_deg_prior(parts["train"])
        sample = parts["test"][parts["test"]["Stint"] == 1].iloc[len(parts["test"]) // 4]
        pit_loss = lookup_pit_loss(pit_table, sample["circuit"], cfg)
        for model in (mlp, cnn):
            sc = scenario_from_row(data, sample.name, model, feats, cfg, pit_loss, deg_prior)
            rec = recommend(sc, cfg.window_tolerance_s)
            self.assertEqual(sc.forecast.shape, (cfg.horizon,))
            self.assertIn(rec.action, ("BOX", "STAY_OUT"))


if __name__ == "__main__":
    unittest.main()
