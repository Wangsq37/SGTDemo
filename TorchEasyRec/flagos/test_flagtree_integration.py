import os
import unittest
from unittest import mock

import torch
from torch import nn

from flagos import backend
from flagos.flagtree_impl import flagtree_bridge
from flagos.flagtree_impl.flagtree_mlp_backend import flagtree_perceptron


class FlagTreeBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        backend.is_flaggems_available.cache_clear()
        backend._has_distribution.cache_clear()
        backend.is_flagtree_runtime_available.cache_clear()

    def tearDown(self) -> None:
        self.setUp()

    @mock.patch("flagos.backend.importlib_metadata.distribution")
    def test_runtime_available_when_flagtree_distribution_exists(
        self,
        mock_distribution,
    ) -> None:
        mock_distribution.return_value = object()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(backend.is_flagtree_runtime_available())

    @mock.patch(
        "flagos.backend.importlib_metadata.distribution",
        side_effect=backend.importlib_metadata.PackageNotFoundError,
    )
    @mock.patch("flagos.backend.importlib.util.find_spec", return_value=object())
    def test_plain_triton_does_not_count_as_flagtree_runtime(
        self,
        _mock_find_spec,
        _mock_distribution,
    ) -> None:
        with mock.patch.dict(os.environ, {"FLAGTREE_BACKEND": "ascend"}, clear=True):
            self.assertFalse(backend.is_flagtree_runtime_available())

    @mock.patch(
        "flagos.backend.importlib_metadata.distribution",
        side_effect=backend.importlib_metadata.PackageNotFoundError,
    )
    @mock.patch("flagos.backend.importlib.util.find_spec", return_value=None)
    def test_runtime_unavailable_without_distribution_or_triton(
        self,
        _mock_find_spec,
        _mock_distribution,
    ) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(backend.is_flagtree_runtime_available())

    def test_resolve_auto_prefers_flagtree_when_available(self) -> None:
        with mock.patch.object(backend, "is_flaggems_available", return_value=False):
            with mock.patch.object(backend, "is_flagtree_configured", return_value=True):
                self.assertEqual(
                    backend.resolve_mlp_backend(),
                    backend.OpBackend.FLAGTREE,
                )


class FlagTreeBridgeTest(unittest.TestCase):
    def setUp(self) -> None:
        flagtree_bridge.get_flagtree_bridge.cache_clear()

    def tearDown(self) -> None:
        self.setUp()

    def test_env_target_loads_bridge_class(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "TZREC_FLAGTREE_BRIDGE": (
                    "flagos.flagtree_impl.flagtree_bridge:PytorchFlagTreeBridge"
                )
            },
            clear=True,
        ):
            bridge = flagtree_bridge.get_flagtree_bridge()
        self.assertIsInstance(bridge, flagtree_bridge.PytorchFlagTreeBridge)
        self.assertTrue(bridge.is_fallback)

    def test_runtime_shim_bridge_is_used_when_flagtree_exists(self) -> None:
        fake_triton = mock.Mock()
        fake_triton.__name__ = "triton"

        with mock.patch(
            "flagos.flagtree_impl.flagtree_bridge.is_flagtree_runtime_available",
            return_value=True,
        ):
            with mock.patch(
                "flagos.flagtree_impl.flagtree_bridge.importlib.import_module",
                return_value=fake_triton,
            ):
                bridge = flagtree_bridge._default_bridge(backend_name=None)
        self.assertIsInstance(bridge, flagtree_bridge.FlagTreeTritonBridge)
        self.assertFalse(bridge.is_fallback)
        self.assertTrue(bridge.uses_flagtree_runtime)

    @mock.patch(
        "flagos.flagtree_impl.flagtree_bridge.is_flagtree_runtime_available",
        return_value=False,
    )
    def test_strict_mode_rejects_pytorch_fallback(
        self,
        _mock_runtime_available,
    ) -> None:
        with mock.patch.dict(
            os.environ,
            {"TZREC_FLAGTREE_STRICT": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "TZREC_FLAGTREE_BRIDGE"):
                flagtree_bridge.get_flagtree_bridge()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Triton kernels.")
    def test_explicit_triton_bridge_matches_pytorch_perceptron(self) -> None:
        activation_variants = [
            nn.Sequential(nn.ReLU()),
            nn.Sequential(nn.SiLU()),
            nn.Sequential(nn.GELU()),
            nn.Sequential(nn.GELU(approximate="tanh")),
        ]

        for post_modules in activation_variants:
            with self.subTest(activation=post_modules[0].__class__.__name__):
                torch.manual_seed(0)
                x = torch.randn(
                    (8, 16),
                    device="cuda",
                    dtype=torch.float16,
                    requires_grad=True,
                )
                x_ref = x.detach().clone().requires_grad_(True)

                linear = nn.Linear(16, 12, bias=True, device="cuda", dtype=torch.float16)
                linear_ref = nn.Linear(16, 12, bias=True, device="cuda", dtype=torch.float16)
                linear_ref.load_state_dict(linear.state_dict())

                post_modules_ref = nn.Sequential(*[module for module in post_modules])

                with mock.patch.dict(
                    os.environ,
                    {
                        "TZREC_FLAGTREE_BRIDGE": (
                            "flagos.flagtree_impl.flagtree_bridge:FlagTreeTritonBridge"
                        )
                    },
                    clear=True,
                ):
                    flagtree_bridge.get_flagtree_bridge.cache_clear()
                    out = flagtree_perceptron(x, linear, post_modules)

                out_ref = post_modules_ref(linear_ref(x_ref))
                self.assertTrue(
                    torch.allclose(out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
                )

                grad = torch.randn_like(out)
                out.backward(grad)
                out_ref.backward(grad)

                self.assertTrue(
                    torch.allclose(x.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)
                )
                self.assertTrue(
                    torch.allclose(
                        linear.weight.grad.float(),
                        linear_ref.weight.grad.float(),
                        atol=3e-2,
                        rtol=3e-2,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        linear.bias.grad.float(),
                        linear_ref.bias.grad.float(),
                        atol=3e-2,
                        rtol=3e-2,
                    )
                )


if __name__ == "__main__":
    unittest.main()
