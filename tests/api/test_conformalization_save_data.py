# -*- coding: utf-8 -*-
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import numpy as np
from sklearn import linear_model

from deel.puncc.api import nonconformity_scores
from deel.puncc.api import prediction_sets
from deel.puncc.api.calibration import BaseCalibrator
from deel.puncc.api.conformalization import ConformalPredictor
from deel.puncc.api.prediction import BasePredictor
from deel.puncc.api.splitting import IdSplitter


def _fitted_id_conformal_predictor():
    rng = np.random.default_rng(0)
    X_fit = rng.normal(size=(20, 2))
    y_fit = X_fit[:, 0] + rng.normal(scale=0.1, size=20)
    X_calib = rng.normal(size=(20, 2))
    y_calib = X_calib[:, 0] + rng.normal(scale=0.1, size=20)

    cp = ConformalPredictor(
        predictor=BasePredictor(linear_model.LinearRegression()),
        calibrator=BaseCalibrator(
            nonconf_score_func=nonconformity_scores.absolute_difference,
            pred_set_func=prediction_sets.constant_interval,
        ),
        splitter=IdSplitter(X_fit, y_fit, X_calib, y_calib),
    )
    cp.fit(X_fit, y_fit)
    return cp


def test_save_data_true_preserves_cached_split(tmp_path):
    cp = _fitted_id_conformal_predictor()
    path = tmp_path / "cp_keep.pkl"

    cp.save(str(path), save_data=True)
    loaded = ConformalPredictor.load(str(path))

    assert loaded.splitter._split is not None
    assert len(loaded.splitter._split) == 1


def test_save_data_false_removes_cached_split_without_mutating_original(tmp_path):
    cp = _fitted_id_conformal_predictor()
    path = tmp_path / "cp_drop.pkl"

    cp.save(str(path), save_data=False)
    loaded = ConformalPredictor.load(str(path))

    assert loaded.splitter._split is None
    assert cp.splitter._split is not None
