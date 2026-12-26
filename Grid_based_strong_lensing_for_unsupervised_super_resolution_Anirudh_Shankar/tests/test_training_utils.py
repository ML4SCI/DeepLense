import unittest

import torch

from training_utils import collect_validation_losses


class TestCollectValidationLosses(unittest.TestCase):
    def test_validation_uses_eval_mode_no_grad_and_restores_training(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 1))
        model.train()
        running_mean = model[0].running_mean.clone()
        batches = [torch.full((4, 2), 5.0), torch.full((4, 2), 9.0)]

        def loss_for_batch(batch):
            self.assertFalse(model.training)
            self.assertFalse(torch.is_grad_enabled())
            return model(batch).square().mean()

        validation_losses = collect_validation_losses(model, batches, loss_for_batch)

        self.assertEqual(len(validation_losses), len(batches))
        self.assertTrue(all(loss >= 0 for loss in validation_losses))
        self.assertTrue(model.training)
        torch.testing.assert_close(model[0].running_mean, running_mean)

    def test_validation_restores_mode_when_loss_calculation_fails(self):
        model = torch.nn.BatchNorm1d(2)
        model.train()

        def fail(_batch):
            raise RuntimeError("bad validation batch")

        with self.assertRaisesRegex(RuntimeError, "bad validation batch"):
            collect_validation_losses(model, [torch.ones(2, 2)], fail)

        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
