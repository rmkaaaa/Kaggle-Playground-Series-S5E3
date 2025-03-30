import unittest
import train as t
import numpy as np
import pandas as pd

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = t.read("sample_submission")


class Checks(unittest.TestCase):
    def test_scores(self):
        self.assertFalse(s.isna().any().any())

    def test_training_size(self):
        self.assertTrue(len(t.read("train")) == 2190)

    def test_candidate_count(self):
        self.assertTrue(len(s)==5)

    def test_auc_bounds(self):
        self.assertTrue(s.auc.between(0,1).all())

    def test_fold_count(self):
        self.assertTrue(len(pd.read_csv("folds.csv"))==25)

    def test_identifier_exclusion(self):
        self.assertTrue("id" not in t.features(t.read("train")))

    def test_target_exclusion(self):
        self.assertTrue("rainfall" not in t.features(t.read("train")))

    def test_probability_bounds(self):
        self.assertTrue(out.rainfall.between(0,1).all())

    def test_template_schema(self):
        self.assertTrue(list(out)==list(template))

    def test_row_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_finite_predictions(self):
        self.assertTrue(np.isfinite(out.iloc[:,1:]).all().all())
