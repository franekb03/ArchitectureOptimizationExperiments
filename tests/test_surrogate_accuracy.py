"""
Licensed under the GNU General Public License, Version 3.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.gnu.org/licenses/gpl-3.0.html.en

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Copyright: (c) 2024, Deutsches Zentrum fuer Luft- und Raumfahrt e.V.
Contact: jasper.bussemaker@dlr.de
"""

import os
import pytest
import numpy as np
import pandas as pd
from pymoo.core.variable import Real
from pymoo.core.population import Population
from pymoo.algorithms.moo.nsga2 import NSGA2

from arch_opt_exp.experiments.experimenter import *
from arch_opt_exp.metrics.performance import *

try:
    import openturns as ot
    from sb_arch_opt.uncertainty import *
    from sb_arch_opt.stochastic_problem import StochasticArchOptProblem
except ImportError:
    pytest.skip('SBArchOpt with uncertainty support not installed', allow_module_level=True)


class StepProblem(StochasticArchOptProblem):
    """
    f0 = (x0 - u)^2 + x1: polynomial in u, so a PCE fits it exactly
    f1 = x1 + step(u - x0): a jump in u, which a PCE cannot fit exactly
    g0 = x0 + x1 - 1.5: does not depend on u
    """

    def __init__(self, uq_method=None):
        super().__init__([Real(bounds=(0., 1.)), Real(bounds=(0., 1.))],
                         param_space=StochasticParameterSpace([StochasticParameter('u', ot.Uniform(0., 1.))]),
                         uq_method=uq_method or PolynomialChaos(degree=2, n_evaluations=20, seed=42),
                         n_obj=2, n_ieq_constr=1)

    def _is_conditionally_active(self):
        return [False, False]

    def _correct_x(self, x, is_active):
        pass

    def _arch_evaluate_sample(self, x, is_active, f_out, g_out, h_out, parameters, *args, **kwargs):
        u = parameters[0]
        f_out[:, 0] = (x[:, 0] - u)**2 + x[:, 1]
        f_out[:, 1] = x[:, 1] + (u > x[:, 0]).astype(float)
        g_out[:, 0] = x[:, 0] + x[:, 1] - 1.5


class _Algo:
    def __init__(self, pop):
        self.pop = pop


def _eval_pop(problem, x):
    from pymoo.core.evaluator import Evaluator
    return Evaluator().eval(problem, Population.new(X=x))


def test_metric_values():
    problem = StepProblem()
    metric = SurrogateAccuracyMetric.from_problem(problem)
    assert metric.value_names == ['min', 'mean', 'median', 'frac_below_thr', 'frac_nan', 'pop_min', 'pop_mean',
                                  'f0_mean', 'f1_mean', 'g0_mean']

    pop = _eval_pop(problem, np.array([[.2, .5], [.5, .5], [.8, .1]]))
    metric.calculate_step(_Algo(pop))
    values = {key: value[-1] for key, value in metric.values.items()}

    assert values['f0_mean'] == pytest.approx(1.)
    assert values['f1_mean'] < .95
    assert values['g0_mean'] == 1.  # constant response
    assert values['min'] < .95
    assert values['frac_below_thr'] == pytest.approx(1/3)  # f1 of each point
    assert values['frac_nan'] == 0.
    assert values['pop_min'] == pytest.approx(values['min'])

    # The cumulative values cover all points evaluated so far, the pop values only the current population
    pop2 = _eval_pop(problem, np.array([[.5, .5]]))
    metric.calculate_step(_Algo(pop2))
    assert metric.values['min'][-1] == pytest.approx(values['min'])
    assert metric.values['pop_min'][-1] >= values['min']


def test_metric_without_r2():
    # Monte Carlo trains no surrogate
    problem = StepProblem(uq_method=MonteCarlo(n_evaluations=20, seed=42))
    metric = SurrogateAccuracyMetric.from_problem(problem)
    metric.calculate_step(_Algo(_eval_pop(problem, np.array([[.2, .5], [.5, .5]]))))

    values = {key: value[-1] for key, value in metric.values.items()}
    assert values['frac_nan'] == 1.
    assert all(np.isnan(value) for key, value in values.items() if key != 'frac_nan')

    # A population without R2 at all (deterministic problem)
    metric = SurrogateAccuracyMetric(n_obj=2)
    metric.calculate_step(_Algo(Population.new(X=np.zeros((3, 2)), F=np.zeros((3, 2)))))
    assert all(np.isnan(value[-1]) for key, value in metric.values.items() if key != 'frac_nan')


def test_registered_for_stochastic_problems():
    try:
        from arch_opt_exp.experiments.metrics import get_exp_metrics
    except ImportError as e:  # The convergence metrics need an older pymoo than stochastic problems do
        pytest.skip(f'Experiment metrics not importable: {e}')

    pf = np.array([[0., 0.]])
    metrics = get_exp_metrics(StepProblem(), pf=pf, including_convergence=False)
    assert any(isinstance(metric, SurrogateAccuracyMetric) for metric in metrics)


def test_accuracy_columns_in_saved_results():
    problem = StepProblem()
    metrics = [MaxConstraintViolationMetric(), SurrogateAccuracyMetric.from_problem(problem)]
    exp = Experimenter(problem, NSGA2(pop_size=10), n_eval_max=30, metrics=metrics, problem_name='step')

    for i in range(2):
        exp.run_effectiveness(repeat_idx=i)

    files_before = set(os.listdir(exp.get_problem_algo_results_path()))

    agg_result = exp.get_aggregate_effectiveness_results()
    csv_path = exp.get_problem_algo_results_path('results.csv')
    agg_result.save_csv(csv_path)

    df = pd.read_csv(csv_path, index_col='#')
    for value_name in metrics[1].value_names:
        for post in ['', '_q25', '_q75']:
            assert f'surr_r2_{value_name}{post}' in df.columns

    assert np.allclose(df['surr_r2_f0_mean'], 1.)
    assert np.all(df['surr_r2_f1_mean'] < .95)
    assert np.all(df['surr_r2_frac_nan'] == 0.)

    # Only the files the experimenter always writes
    assert set(os.listdir(exp.get_problem_algo_results_path())) - files_before == {'result_agg.pkl', 'results.csv'}
