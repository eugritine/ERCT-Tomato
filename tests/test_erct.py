"""Test the model, data split and training loop without external files."""

import io
import unittest
from PIL import Image
import torch

from erct.data import events, validation_views
from erct.engine import PARAMETERS, ROLES
from erct.training import TrainBank, make_CPU_training_engine
from erct.__main__ import metrics, evaluate


def artificial():
    gen = torch.Generator().manual_seed(10)
    rgb = torch.randn(6, 1280, generator=gen)
    features = [[rgb, torch.randn(6, 1280, generator=gen)] for _ in range(3)]
    return TrainBank(
        features, torch.randn(3, 6, 2, 5, generator=gen), torch.arange(6) % 2, features[0][1]
    )


class TestERCT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.bank = artificial()

    def test_split(self):
        rows = events()
        groups = []
        for k, count, pots, virus in [("train", 985, 100, 523), ("validation", 338, 33, 188)]:
            ids = rows[k]
            self.assertEqual(len(set(ids)), count)
            self.assertEqual(sum("/Virus/" in e for e in ids), virus)
            groups.append({e.rsplit("/", 2)[0] for e in ids})
            self.assertEqual(len(groups[-1]), pots)
        self.assertFalse(groups[0] & groups[1])

    def test_measurement(self):
        pair = []
        for mode in ("RGB", "L"):
            b = io.BytesIO()
            Image.new(mode, (80, 40), 128).save(b, format="PNG")
            pair.append(b.getvalue())
        _, states, q = validation_views(pair, "example")
        self.assertEqual(q.shape, (11, 2, 5))
        self.assertTrue(torch.equal(states[1], validation_views(pair, "example")[1][1]))
        self.assertFalse(torch.equal(states[0], states[1]))
        for image in states:
            self.assertEqual(image[:, :56].count_nonzero(), 0)
            self.assertTrue(torch.equal(image[0], image[1]))

    def test_roles(self):
        data = {
            "features": self.bank.features[:1] * 11,
            "quality": self.bank.quality[:1].repeat(11, 1, 1, 1),
            "labels": self.bank.labels,
        }
        for role, n in zip(ROLES, PARAMETERS):
            with self.subTest(role=role):
                e = make_CPU_training_engine(role, 17, self.bank)
                self.assertEqual(sum(p.numel() for p in e.model.parameters()), n)
                self.assertEqual([e.advance()["condition_index"] for _ in range(3)], [0, 1, 2])
                result = evaluate(e.model, data)
                self.assertAlmostEqual(result["clean"]["macro_f1"], result["mean_degraded_f1"])

    def test_restore(self):
        a = make_CPU_training_engine("full", 17, self.bank)
        a.advance()
        b = make_CPU_training_engine("full", 17, self.bank)
        b.restore(a.snapshot())
        a.run_until(3)
        b.run_until(3)
        self.assertEqual(a.signature(), b.signature())

    def test_correction(self):
        model = make_CPU_training_engine("full", 17, self.bank).model
        x = self.bank.features[0]
        q = self.bank.quality[0].unbind(1)
        mask = torch.ones((6, 2), dtype=torch.bool)
        result = model(x, q, mask)
        self.assertIsNone(result["error_NLL"])
        self.assertTrue(torch.equal(result["estimate"] - x[1], result["transport"]))
        self.assertTrue((result["P"] * result["R"] > result["C"].square()).all())
        self.assertEqual(model.classifier.in_features, 3852)

    def test_scores(self):
        y = torch.tensor([0, 0, 1, 1])
        out = metrics(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]), y)
        self.assertEqual(out["confusion"], [[1, 1], [2, 0]])
        self.assertAlmostEqual(out["macro_f1"], 0.2)


if __name__ == "__main__":
    unittest.main()
