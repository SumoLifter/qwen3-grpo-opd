"""CPU-only checks with a toy embedding table. No problem data or downloads."""
import copy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch
from torch import nn

if __package__:
    from .update import Attempt, answer_hidden, kl_terms, make_examples, reference_for_screen, topk_metrics, update
else:
    from update import Attempt, answer_hidden, kl_terms, make_examples, reference_for_screen, topk_metrics, update


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)

    def forward(self, input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=self.embed(input_ids).cumsum(1))


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.lm_head = nn.Linear(8, 32)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.eos = (30, 31)
        self.ref = Attempt("train", (7, 30), "screen", True)
        self.good = Attempt("train", (8, 9, 31), "online", True)
        self.bad = Attempt("train", (2, 3, 30), "wrong", False, "assert f() == 1")
        self.messages = [{"role": "user", "content": "problem"}]

    def examples(self, attempts):
        def render(messages):
            return list(messages[-1]["content"])
        return make_examples(self.messages, attempts, self.ref, render, self.eos)

    def test_screen(self):
        for n in range(5):
            rows = [self.good] * n + [self.bad] * (4 - n)
            ref = reference_for_screen(rows, self.eos)
            self.assertEqual(ref, self.good if n in (1, 2, 3) else None)
        self.assertIs(reference_for_screen([self.good, self.ref, self.bad, self.bad], self.eos), self.ref)
        long = replace(self.good, ids=(8,) * 768 + (30,))
        self.assertIsNone(reference_for_screen([long] + [self.bad] * 3, self.eos))

    def test_no_hint_on_student_and_no_retokenization(self):
        longer = replace(self.good, ids=(1, 2, 3, 31), text="longer")
        group = [longer, self.good, self.bad, replace(self.ref, repeated=True)]
        examples = self.examples(group)
        self.assertEqual(len(examples), 3)
        self.assertIn("longer", "".join(examples[0][1]))
        sp, tp, ans = examples[-1]
        self.assertEqual("".join(sp), "problem")
        self.assertEqual(self.messages[-1]["content"], "problem")
        self.assertIn("online", "".join(tp))
        self.assertIn("assert f()", "".join(tp))
        self.assertNotIn("screen", "".join(tp))
        self.assertIs(ans, self.bad.ids)

    def test_fallback_and_cross_task_guard(self):
        rows = [self.bad] * 3 + [replace(self.good, capped=True)]
        result = self.examples(rows)
        self.assertEqual(len(result), 3)
        self.assertTrue(all("screen" in "".join(tp) for _, tp, _ in result))
        with self.assertRaises(ValueError):
            self.examples([replace(self.bad, task="different")] + rows[1:])

    def test_alignment_first_through_eos(self):
        model = ToyLM()
        for p in [(2,), (1, 5, 4, 3)]:
            a = (8, 9, 30)
            hidden = answer_hidden(model, p, a)
            for i in range(len(a)):
                ids = torch.tensor([(*p, *a[:i])])
                expected = model.model(ids, use_cache=False).last_hidden_state[0, -1]
                torch.testing.assert_close(hidden[i], expected)

    def test_student_support_and_tail(self):
        p = torch.tensor([[0.6, 0.3, 0.1]]).log().requires_grad_()
        q = torch.tensor([[0.2, 0.1, 0.7]]).log().requires_grad_()
        loss, reverse, forward = kl_terms(p, q, 1)
        ref = 0.6 * torch.log(torch.tensor(3.0)) + 0.4 * torch.log(torch.tensor(0.5))
        torch.testing.assert_close(loss[0], ref)
        self.assertLess(loss.item(), reverse.item())
        torch.testing.assert_close(reverse, (p.exp() * (p - q)).sum(-1))
        torch.testing.assert_close(forward, (q.exp() * (q - p)).sum(-1))
        overlap, coverage = topk_metrics(p, q, 1)
        self.assertEqual(overlap.item(), 0)
        self.assertAlmostEqual(coverage.item(), 0.2)
        loss.backward()
        self.assertIsNone(q.grad)
        self.assertGreater(p.grad.norm().item(), 0)

    def test_saturated_distribution(self):
        x = torch.tensor([[1000.0, -200.0, -300.0]], requires_grad=True)
        loss = kl_terms(x, -x, 1)[0]
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all() and torch.isfinite(x.grad).all())

    def test_chunk_invariance_and_detached_ema(self):
        first = ToyLM()
        examples = [((1, 2), (1, 2, 3), (10, 31)), ((3,), (3, 4), (3, 5, 6, 30))]
        for chunk in (1, 64):
            student, teacher = copy.deepcopy(first), copy.deepcopy(first)
            optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
            stats = update(student, teacher, optimizer, examples, chunk_size=chunk)
            self.assertGreater(stats["grad_norm"], 0)
            for old, s, t in zip(first.parameters(), student.parameters(), teacher.parameters()):
                torch.testing.assert_close(t, old.lerp(s, 0.01))
                self.assertIsNone(t.grad)
            if chunk == 1:
                expected = student
            else:
                for s, e in zip(student.parameters(), expected.parameters()):
                    torch.testing.assert_close(s.grad, e.grad, rtol=1e-5, atol=1e-6)

    def test_shared_teacher_rejected(self):
        model = ToyLM()
        with self.assertRaises(ValueError):
            update(model, model, None, [((1,), (2,), (3, 30))])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
