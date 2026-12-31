import itertools
import math
from types import SimpleNamespace
import unittest
import torch

from baseline import TerminalCRF
from dataio import assign, check, read_raw, prepare, LABELS
from events import validate, redact, as_edges
from knowledge import Builder, Graph, batch, vocab, tokens
from metrics import classification, ranking
from model import EconSent, VARIANTS, window_mean


class MockGLM(torch.nn.Module):
    """Checks the adapter contract, not the real pretrained model."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.emb = torch.nn.Embedding(128, 12)

    def embedding(self, ids):
        return self.emb(ids).transpose(0, 1)

    def forward(self, input_ids, inputs_embeds, position_ids, full_attention_mask, **kwargs):
        b, n = input_ids.shape
        assert inputs_embeds.shape == (n,b,12)
        assert position_ids.shape == (b,n)
        assert full_attention_mask.shape == (b,1,n,n)
        assert not full_attention_mask.diagonal(dim1=-2, dim2=-1).any()
        return SimpleNamespace(hidden_states=[inputs_embeds*i for i in range(1,6)])


class Tests(unittest.TestCase):
    def setUp(self):
        self.edges = [dict(head=a, relation="to", tail=b)
                      for a,b in [("sales","revenue"), ("sales","cash"), ("cash","equity")]]
        self.g = Graph(self.edges)
        self.rows = [dict(text="Sales up", split="train"), dict(text="none", split="train")]
        self.v = vocab(self.rows, self.edges)
        self.c = dict(dim=16, heads=4, length=32, window=16, variant="Full", branches=3,
                      cap=8, fusion=.3, dropout=.1)

    def features(self):
        return [Builder(self.g, self.v, self.c)(r) for r in self.rows]

    def test_mask(self):
        fs = self.features()
        ids, pos, seg, valid, trunk, mask, hops = batch(fs)
        self.assertEqual(pos[0].tolist(), [0,1,2,3,2,3,2])
        self.assertTrue(mask[0,1,2])
        self.assertFalse(mask[0,2,4])
        self.assertFalse(mask[0,0,2])
        self.assertFalse(mask[1,1,-1])
        self.assertEqual((hops[0]>0).sum(-1).tolist(), [2,1])
        self.assertEqual(tokens("利润 Growth"), ["利","润","growth"])

    def test_variants(self):
        for v in VARIANTS:
            self.c["variant"] = v
            net = EconSent(self.c, len(self.v), len(self.g.nodes))
            x = net(batch(self.features()))
            self.assertEqual(x.shape, (2,3))
            x.sum().backward()
            for p in net.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_glm_contract(self):
        net = EconSent(self.c, len(self.v), len(self.g.nodes), MockGLM().requires_grad_(False))
        net(batch(self.features())).sum().backward()
        self.assertTrue(net.adapter.weight.grad.abs().sum()>0)

    def test_padding(self):
        net = EconSent(self.c, len(self.v), len(self.g.nodes)).eval()
        fs = self.features()
        with torch.no_grad():
            torch.testing.assert_close(net(batch(fs))[1], net(batch(fs[1:]))[0], atol=1e-5, rtol=1e-5)
        self.assertEqual(window_mean(torch.tensor([[[2.],[4.],[5.],[99.]]]),
                                     torch.tensor([[True,True,True,False]]), 2).item(), 4.)

    def test_crf(self):
        crf = TerminalCRF()
        crf.transitions.data.normal_()
        x = torch.randn(1,3,3)
        y = crf(x, torch.ones(1,3,dtype=torch.bool))[0].softmax(0)
        brute = torch.zeros(3)
        for a,b,c in itertools.product(range(3),repeat=3):
            brute[c] += torch.exp(x[0,0,a]+x[0,1,b]+x[0,2,c]+crf.transitions[a,b]+crf.transitions[b,c])
        torch.testing.assert_close(y, brute/brute.sum())

    def test_ranking(self):
        r = [dict(id=str(i), qid="q", rel=y) for i,y in enumerate([0,2,1])]
        result = ranking(r,[3,2,1])
        self.assertAlmostEqual(result["MRR"], .5)
        self.assertAlmostEqual(result["nDCG@5"], (2/math.log2(3)+.5)/(2+1/math.log2(3)))
        self.assertEqual(ranking(r,[0,2,1])["nDCG@10"],1)

    def test_classification(self):
        result = classification([0,1,2,2],[0,0,2,1])
        self.assertEqual(result["ACC"],.5)
        self.assertAlmostEqual(result["F1"],4/9)

    def test_readers(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"fpb.txt"
            p.write_text("Résultat @ 2.5@positive\n", encoding="latin1")
            row = next(read_raw(p, "fpb", "FPB"))
            self.assertEqual(row["text"], "Résultat @ 2.5")
            p.write_text("123\tnegative\tDemand fell\n", encoding="utf8")
            self.assertEqual(next(read_raw(p, "semeval", "S"))["label"], "negative")
        with self.assertRaises(ValueError):
            prepare([{"text":"news", "label":"true"}], "snopes", 42)

    def test_split(self):
        rows = [dict(id=str(i), text=f"news {i}", label=LABELS[i%3], source=str(i%2)) for i in range(8600)]
        assign(rows, 42)
        check(rows, "classify")
        self.assertEqual([sum(r["split"]==s for r in rows) for s in ("train","val","test")], [6880,860,860])
        r = next(r for r in rows if r["split"] != rows[0]["split"])
        r["text"] = rows[0]["text"]
        with self.assertRaises(ValueError):
            check(rows,"classify")

    def test_evidence(self):
        text = redact("Acme: costs reduced profit", ["Acme"])
        self.assertNotIn("Acme",text)
        chain = dict(events=[dict(stage=k, anchor=a, sentiment="negative", evidence=a)
                             for k,a in [("trigger","costs"), ("result","profit")]],
                     links=[dict(src=0,dst=1,type="causal",evidence="costs reduced profit")])
        self.assertEqual(next(as_edges(validate(chain,text)))["head"], "costs")
        with self.assertRaises(ValueError):
            validate(chain, "Different story")
        chain["links"][0]["evidence"] = "costs，reduced profit"
        validate(chain, "costs,reduced profit")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
