import importlib.util
import tempfile
import unittest
from pathlib import Path

torch_available = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(torch_available, "PyTorch is required for model tensor tests")
class TorchModelTests(unittest.TestCase):
    def test_radial_spectral_mixer_starts_as_exact_identity(self):
        import torch

        from nesy_cvt.model import SpectralMixer

        mixer = SpectralMixer(channels=16, num_bands=8)
        for hw in (8, 16, 32, 56):
            pixels = torch.randn(2, 16, hw, hw)
            output, spectral_loss = mixer(pixels)
            self.assertEqual(output.shape, pixels.shape)
            self.assertTrue(torch.allclose(output, pixels, atol=1e-5))
            self.assertAlmostEqual(float(spectral_loss.detach()), 0.0, places=5)

    def test_model_forward_backward_224_and_cifar32(self):
        import torch

        from nesy_cvt import nesy_cvt_nano

        # Native 224x224 standard mode (e.g., TEM Virus / ImageNet)
        m224 = nesy_cvt_nano(num_classes=22, image_size=224, reasoning_mode="soft_logic")
        out224 = m224(
            torch.randn(2, 3, 224, 224),
            labels=torch.tensor([0, 21]),
            return_feature_maps=True,
        )
        self.assertEqual(tuple(out224.logits.shape), (2, 22))
        self.assertEqual(
            [tuple(f.shape[-2:]) for f in out224.feature_maps],
            [(56, 56), (28, 28), (14, 14), (7, 7)],
        )
        self.assertTrue(torch.isfinite(out224.loss))
        out224.loss.backward()
        self.assertIsNotNone(m224.concept_head.weight.grad)

        # Native 32x32 CIFAR mode
        m32 = nesy_cvt_nano(num_classes=100, image_size=32, reasoning_mode="cifar100_taxonomy")
        out32 = m32(
            torch.randn(2, 3, 32, 32),
            labels=torch.tensor([3, 99]),
            return_feature_maps=True,
        )
        self.assertEqual(tuple(out32.logits.shape), (2, 100))
        self.assertEqual(tuple(out32.concept_logits.shape), (2, 20))
        self.assertEqual(
            [tuple(f.shape[-2:]) for f in out32.feature_maps],
            [(32, 32), (16, 16), (8, 8), (4, 4)],
        )
        self.assertIn("rule", out32.loss_components)
        self.assertIn("concept", out32.loss_components)

    def test_model_ablation_flags_keep_finite_forward_and_loss(self):
        import torch

        from nesy_cvt import NesyCVTConfig, NesyCVTForImageClassification

        config = NesyCVTConfig(
            image_size=32,
            stem_mode="cifar",
            num_classes=10,
            dims=(16, 32, 64, 128),
            depths=(1, 1, 1, 1),
            num_heads=(0, 0, 4, 8),
            use_spectral_mixer=False,
            use_transformer=False,
            use_rope=False,
            use_se=False,
            use_multiscale_head=False,
            reasoning_mode="none",
            classifier_type="linear",
        )
        model = NesyCVTForImageClassification(config)
        output = model(torch.randn(2, 3, 32, 32), labels=torch.tensor([1, 3]))

        self.assertEqual(tuple(output.logits.shape), (2, 10))
        self.assertTrue(torch.isfinite(output.loss))

    def test_named_size_constructors(self):
        import torch

        from nesy_cvt import (
            nesy_cvt_base,
            nesy_cvt_large,
            nesy_cvt_nano,
            nesy_cvt_small,
            nesy_cvt_tiny,
            nesy_cvt_xl,
        )

        for size, constructor, expected_last_dim in (
            ("nano", nesy_cvt_nano, 384),
            ("tiny", nesy_cvt_tiny, 512),
            ("small", nesy_cvt_small, 640),
            ("base", nesy_cvt_base, 768),
            ("large", nesy_cvt_large, 1024),
            ("xl", nesy_cvt_xl, 1280),
        ):
            model = constructor(num_classes=10, image_size=32).eval()
            output = model(torch.rand(1, 3, 32, 32), labels=torch.tensor([7]))
            self.assertEqual(model.config.model_size, size)
            self.assertEqual(model.config.embed_dim, expected_last_dim)
            self.assertEqual(tuple(output.logits.shape), (1, 10))
            self.assertTrue(torch.isfinite(output.loss))

    def test_reset_classifier_and_explain_prediction(self):
        import torch

        from nesy_cvt import nesy_cvt_nano

        model = nesy_cvt_nano(num_classes=100, image_size=64)
        virus_families = tuple(i % 11 for i in range(22))
        model.reset_classifier(
            num_classes=22,
            reasoning_mode="taxonomy",
            concept_dim=11,
            taxonomy_map=virus_families,
        )
        out = model(torch.randn(2, 3, 64, 64), labels=torch.tensor([1, 20]))
        self.assertEqual(tuple(out.logits.shape), (2, 22))
        self.assertEqual(tuple(out.concept_logits.shape), (2, 11))

        model.reset_classifier(num_classes=2, reasoning_mode="soft_logic", concept_dim=16)
        out2 = model(torch.randn(2, 3, 64, 64))
        explanation = model.reasoner.explain_prediction(out2.reasoning_trace, sample_idx=0, top_k=3)
        self.assertEqual(len(explanation["top_supporting_concepts"]), 3)
        self.assertEqual(len(explanation["top_excluding_concepts"]), 3)

    def test_from_pretrained_loads_saved_folder(self):
        import torch

        from nesy_cvt import NesyCVTForImageClassification, nesy_cvt_nano

        model = nesy_cvt_nano(num_classes=10, image_size=32).eval()
        with tempfile.TemporaryDirectory() as temp_dir:
            model.save_pretrained(Path(temp_dir) / "nano")
            restored = NesyCVTForImageClassification.from_pretrained(
                temp_dir, subfolder="nano"
            ).eval()

        with torch.inference_mode():
            sample = torch.rand(1, 3, 32, 32)
            self.assertTrue(torch.allclose(restored(sample).logits, model(sample).logits))

    def test_taxonomy_benchmark_reports_reasoning_metrics(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        from nesy_cvt.comparison import _evaluate
        from nesy_cvt.model_factory import nesy_cvt_nano

        model = nesy_cvt_nano(
            num_classes=100,
            image_size=32,
            reasoning_mode="cifar100_taxonomy",
        ).eval()
        labels = torch.tensor([0, 1, 2, 3])
        coarse = model.fine_to_coarse[labels]
        loader = DataLoader(
            TensorDataset(torch.rand(4, 3, 32, 32), labels, coarse),
            batch_size=2,
        )

        scores = _evaluate(model, loader, torch.device("cpu"), warmup_batches=0)

        self.assertIn("coarse_top1", scores)
        self.assertIn("taxonomy_agreement", scores)
        self.assertIn("hierarchy_consistency_mae", scores)


if __name__ == "__main__":
    unittest.main()
