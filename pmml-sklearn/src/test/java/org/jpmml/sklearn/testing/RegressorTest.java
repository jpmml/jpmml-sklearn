/*
 * Copyright (c) 2015 Villu Ruusmann
 *
 * This file is part of JPMML-SkLearn
 *
 * JPMML-SkLearn is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * JPMML-SkLearn is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with JPMML-SkLearn.  If not, see <http://www.gnu.org/licenses/>.
 */
package org.jpmml.sklearn.testing;

import java.io.IOException;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;

import com.google.common.base.Equivalence;
import org.dmg.pmml.Error;
import org.jpmml.converter.FieldNameUtil;
import org.jpmml.converter.testing.Datasets;
import org.jpmml.converter.testing.Fields;
import org.jpmml.converter.testing.OptionsUtil;
import org.jpmml.evaluator.ErrorException;
import org.jpmml.evaluator.ResultField;
import org.jpmml.evaluator.Table;
import org.jpmml.evaluator.TableCollector;
import org.jpmml.evaluator.ValueCheckException;
import org.jpmml.evaluator.testing.PMMLEquivalence;
import org.jpmml.model.visitors.VisitorBattery;
import org.junit.jupiter.api.Test;
import sklearn.Estimator;
import sklearn.ensemble.hist_gradient_boosting.HasTreePredictorOptions;
import sklearn.tree.HasTreeOptions;

public class RegressorTest extends ValidatingSkLearnEncoderBatchTest implements SkLearnAlgorithms, Datasets, Fields {

	@Override
	public ValidatingSkLearnEncoderBatch createBatch(String algorithm, String dataset, Predicate<ResultField> columnFilter, Equivalence<Object> equivalence){
		ValidatingSkLearnEncoderBatch result = new ValidatingSkLearnEncoderBatch(algorithm, dataset, columnFilter, equivalence){

			@Override
			public RegressorTest getArchiveBatchTest(){
				return RegressorTest.this;
			}

			@Override
			public List<Map<String, Object>> getOptionsMatrix(){
				String algorithm = getAlgorithm();
				String dataset = getDataset();

				if(dataset != null){

					if(Objects.equals(HIST_GRADIENT_BOOSTING, algorithm)){
						Map<String, Object> options = new LinkedHashMap<>();
						options.put(HasTreePredictorOptions.OPTION_COMPACT, new Boolean[]{false, true});

						return OptionsUtil.generateOptionsMatrix(options);
					}
				} // End if

				if(Objects.equals(AUTO, dataset)){

					if(Objects.equals(DECISION_TREE, algorithm) || Objects.equals(RANDOM_FOREST, algorithm)){
						Map<String, Object> options = new LinkedHashMap<>();
						options.put(HasTreeOptions.OPTION_FLAT, new Boolean[]{false, true});
						options.put(HasTreeOptions.OPTION_INPUT_FLOAT, new Boolean[]{false, true});

						return OptionsUtil.generateOptionsMatrix(options);
					} else

					if(Objects.equals(MULTI_DECISION_TREE, algorithm) || Objects.equals(MULTI_EXTRA_TREES, algorithm) || Objects.equals(MULTI_RANDOM_FOREST, algorithm)){
						Map<String, Object> options = new LinkedHashMap<>();
						options.put(HasTreeOptions.OPTION_COMPACT, new Boolean[]{false, true});

						return OptionsUtil.generateOptionsMatrix(options);
					}
				} else

				if(Objects.equals(AUTO_NA, dataset)){

					if(Objects.equals(RANDOM_FOREST, algorithm)){
						Map<String, Object> options = new LinkedHashMap<>();
						options.put(HasTreeOptions.OPTION_COMPACT, new Boolean[]{false, true});
						options.put(HasTreeOptions.OPTION_ALLOW_MISSING, Boolean.TRUE);

						return OptionsUtil.generateOptionsMatrix(options);
					}
				}

				return super.getOptionsMatrix();
			}

			@Override
			public String getInputCsvPath(){
				String path = super.getInputCsvPath();

				path = path
					.replace("Cat", "");

				return path;
			}

			@Override
			public Table getInput() throws IOException {
				Table table = super.getInput();

				String algorithm = getAlgorithm();
				String dataset = getDataset();

				if(Objects.equals(algorithm, LINEAR_REGRESSION) && Objects.equals(dataset, AUTO_NA)){
					List<String> columns = Arrays.asList("cylinders", "model_year", "origin");

					table = table.stream()
						.map(row -> {
							Map<String, Object> result = new LinkedHashMap<>(row);

							for(String column : columns){
								result.computeIfAbsent(column, key -> -1);
							}

							return result;
						})
						.collect(new TableCollector());
				}

				return table;
			}

			@Override
			public VisitorBattery getValidators(){
				VisitorBattery visitorBattery = super.getValidators();

				String algorithm = getAlgorithm();
				String dataset = getDataset();

				modelStats:
				if(Objects.equals(AUTO, dataset) || Objects.equals(AUTO_NA, dataset) || Objects.equals(HOUSING, dataset) || Objects.equals(VISIT, dataset)){

					switch(algorithm){
						case DUMMY:
						case MULTI_DUMMY:
						case ISOTONIC_REGRESSION_DECR:
						case ISOTONIC_REGRESSION_INCR:
							break;
						default:
							visitorBattery.add(ModelStatsInspector.class);
							break;
					}
				} // End if

				modelExplanation:
				if(Objects.equals(AUTO, dataset)){

					if(algorithm.startsWith("Multi")){
						break modelExplanation;
					}

					switch(algorithm){
						case HIST_GRADIENT_BOOSTING:
						case ISOTONIC_REGRESSION_DECR:
						case ISOTONIC_REGRESSION_INCR:
						case LINEAR_REGRESSION_CHAIN:
						case TRANSFORMED_MULTI_LINEAR_REGRESSION:
							break;
						default:
							visitorBattery.add(ModelExplanationInspector.class);
							break;
					}
				}

				return visitorBattery;
			}
		};

		return result;
	}

	@Test
	public void evaluateAdaBoostAuto() throws Exception {
		evaluate(ADA_BOOST, AUTO);
	}

	@Test
	public void evaluateBayesianARDAuto() throws Exception {
		evaluate(BAYESIAN_ARD, AUTO);
	}

	@Test
	public void evaluateBayesianRidgeAuto() throws Exception {
		evaluate(BAYESIAN_RIDGE, AUTO);
	}

	@Test
	public void evaluateCQRAuto() throws Exception {
		evaluate(CQR, AUTO);
	}

	@Test
	public void evaluateDecisionTreeAuto() throws Exception {
		evaluate(DECISION_TREE, AUTO);
	}

	@Test
	public void evaluateMultiDecisionTreeAuto() throws Exception {
		evaluate(MULTI_DECISION_TREE, AUTO);
	}

	@Test
	public void evaluateDecisionTreeAutoCat() throws Exception {
		evaluate(DECISION_TREE, AUTO + "Cat");
	}

	@Test
	public void evaluateDecisionTreeAutoCatNA() throws Exception {
		evaluate(DECISION_TREE, AUTO + "CatNA");
	}

	@Test
	public void evaluateDecisionTreeAutoNA() throws Exception {
		evaluate(DECISION_TREE, AUTO_NA);
	}

	@Test
	public void evaluateDecisionTreeEnsembleAuto() throws Exception {
		evaluate(DECISION_TREE_ENSEMBLE, AUTO);
	}

	@Test
	public void evaluateTransformedDecisionTreeAuto() throws Exception {
		evaluate(TRANSFORMED_DECISION_TREE, AUTO);
	}

	@Test
	public void evaluateDummyAuto() throws Exception {
		evaluate(DUMMY, AUTO);
	}

	@Test
	public void evaluateMultiDummyAuto() throws Exception {
		evaluate(MULTI_DUMMY, AUTO);
	}

	@Test
	public void evaluateElasticNetAuto() throws Exception {
		evaluate(ELASTIC_NET, AUTO);
	}

	@Test
	public void evaluateExtraTreesAuto() throws Exception {
		evaluate(EXTRA_TREES, AUTO);
	}

	@Test
	public void evaluateExtraTreesAutoNA() throws Exception {
		evaluate(EXTRA_TREES, AUTO_NA);
	}

	@Test
	public void evaluateMultiExtraTreesAuto() throws Exception {
		evaluate(MULTI_EXTRA_TREES, AUTO);
	}

	@Test
	public void evaluateGradientBoostingAuto() throws Exception {
		evaluate(GRADIENT_BOOSTING, AUTO);
	}

	@Test
	public void evaluateHistGradientBoostingAuto() throws Exception {
		evaluate(HIST_GRADIENT_BOOSTING, AUTO);
	}

	@Test
	public void evaluateHistGradientBoostingAutoNA() throws Exception {
		evaluate(HIST_GRADIENT_BOOSTING, AUTO_NA);
	}

	@Test
	public void evaluateHuberAuto() throws Exception {
		evaluate(HUBER, AUTO);
	}

	@Test
	public void evaluateIsotonicRegressionDecrAuto() throws Exception {
		evaluate(ISOTONIC_REGRESSION_DECR, AUTO);
	}

	@Test
	public void evaluateIsotonicRegressionIncrAuto() throws Exception {
		evaluate(ISOTONIC_REGRESSION_INCR, AUTO);
	}

	@Test
	public void evaluateKernelRidgeAuto() throws Exception {
		evaluate(KERNEL_RIDGE, AUTO, new PMMLEquivalence(1e-11, 1e-11));
	}

	@Test
	public void evaluateMultiKNNAuto() throws Exception {
		evaluate(MULTI_KNN, AUTO, excludeFields(createNeighborFields(5)));
	}

	@Test
	public void evaluateLarsAuto() throws Exception {
		evaluate(LARS, AUTO);
	}

	@Test
	public void evaluateLassoAuto() throws Exception {
		evaluate(LASSO, AUTO);
	}

	@Test
	public void evaluateLassoLarsAuto() throws Exception {
		evaluate(LASSO_LARS, AUTO);
	}

	@Test
	public void evaluateLinearRegressionAuto() throws Exception {
		evaluate(LINEAR_REGRESSION, AUTO);

		List<Integer> rows = Arrays.asList(1, 10, 100);

		Error error = new Error()
			.setMessage("Field \"lookup(cylinders, origin)\" cannot accept missing value");

		evaluate(LINEAR_REGRESSION, AUTO, new PositionalValueAssignment("origin", rows, null), new ExceptionAssignment(rows, new ErrorException(error)));
	}

	@Test
	public void evaluateLinearRegressionAutoNA() throws Exception {
		String[] transformFields = {FieldNameUtil.create(Estimator.FIELD_PREDICT, AUTO_MPG), FieldNameUtil.create("cut", FieldNameUtil.create(Estimator.FIELD_PREDICT, AUTO_MPG))};

		evaluate(LINEAR_REGRESSION, AUTO_NA, excludeFields(transformFields));
	}

	@Test
	public void evaluateLinearRegressionChain() throws Exception {
		evaluate(LINEAR_REGRESSION_CHAIN, AUTO, excludeFields(FieldNameUtil.create(Estimator.FIELD_PREDICT, "acceleration")));
	}

	@Test
	public void evaluateLinearRegressionEnsembleAuto() throws Exception {
		evaluate(LINEAR_REGRESSION_ENSEMBLE, AUTO);
	}

	@Test
	public void evaluateMultiLinearRegressionAuto() throws Exception {
		evaluate(MULTI_LINEAR_REGRESSION, AUTO);
	}

	@Test
	public void evaluateOneHotEncoderAuto() throws Exception {
		evaluate("OneHotEncoder", AUTO);

		List<Integer> rows = Arrays.asList(1, 10, 100);

		evaluate("OneHotEncoder", AUTO, new PositionalValueAssignment("cylinders", rows, null), new ExceptionAssignment(rows, new ValueCheckException("Field \"cylinders\" cannot accept missing value")));
	}

	@Test
	public void evaluateOneHotEncoderAutoNA() throws Exception {
		evaluate("OneHotEncoder", AUTO_NA);
	}

	@Test
	public void evaluateOrdinalEncoderAutoNA() throws Exception {
		evaluate("OrdinalEncoder", AUTO_NA);
	}

	@Test
	public void evaluateTargetEncoderAutoNA() throws Exception {
		evaluate("TargetEncoder", AUTO_NA);
	}

	@Test
	public void evaluateTransformedLinearRegressionAuto() throws Exception {
		evaluate(TRANSFORMED_LINEAR_REGRESSION, AUTO);
	}

	@Test
	public void evaluateTransformedMultiLinearRegressionAuto() throws Exception {
		evaluate(TRANSFORMED_MULTI_LINEAR_REGRESSION, AUTO);
	}

	@Test
	public void evaluateMultiMLPAuto() throws Exception {
		evaluate(MULTI_MLP, AUTO, new PMMLEquivalence(5e-13, 5e-13));
	}

	@Test
	public void evaluateOMPAuto() throws Exception {
		evaluate(OMP, AUTO);
	}

	@Test
	public void evaluatePLSRegressionAuto() throws Exception {
		evaluate(PLS_REGRESSION, AUTO);
	}

	@Test
	public void evaluateMultiPLSRegressionAuto() throws Exception {
		evaluate(MULTI_PLS_REGRESSION, AUTO);
	}

	@Test
	public void evaluateRandomForestAuto() throws Exception {
		evaluate(RANDOM_FOREST, AUTO);
	}

	@Test
	public void evaluateMultiRandomForestAuto() throws Exception {
		evaluate(MULTI_RANDOM_FOREST, AUTO);
	}

	@Test
	public void evaluateRandomForestAutoCat() throws Exception {
		evaluate(RANDOM_FOREST, AUTO + "Cat");
	}

	@Test
	public void evaluateRandomForestAutoCatNA() throws Exception {
		evaluate(RANDOM_FOREST, AUTO + "CatNA");
	}

	@Test
	public void evaluateRandomForestAutoNA() throws Exception {
		evaluate(RANDOM_FOREST, AUTO_NA);
	}

	@Test
	public void evaluateRidgeAuto() throws Exception {
		evaluate(RIDGE, AUTO);
	}

	@Test
	public void evaluateStackingEnsembleAuto() throws Exception {
		evaluate(STACKING_ENSEMBLE, AUTO);
	}

	@Test
	public void evaluateMultiLinearSVRAuto() throws Exception {
		evaluate(MULTI_LINEAR_SVR, AUTO, new PMMLEquivalence(5e-13, 5e-13));
	}

	@Test
	public void evaluateTheilSenAuto() throws Exception {
		evaluate(THEIL_SEN, AUTO);
	}

	@Test
	public void evaluateVotingEnsembleAuto() throws Exception {
		evaluate(VOTING_ENSEMBLE, AUTO);
	}

	@Test
	public void evaluateAdaBoostHousing() throws Exception {
		evaluate(ADA_BOOST, HOUSING);
	}

	@Test
	public void evaluateBayesianRidgeHousing() throws Exception {
		evaluate(BAYESIAN_RIDGE, HOUSING);
	}

	@Test
	public void evaluateGradientBoostingHousing() throws Exception {
		evaluate(GRADIENT_BOOSTING, HOUSING);
	}

	@Test
	public void evaluateHistGradientBoostingHousing() throws Exception {
		evaluate(HIST_GRADIENT_BOOSTING, HOUSING);
	}

	@Test
	public void evaluateKNNHousing() throws Exception {
		evaluate(KNN, HOUSING);
	}

	@Test
	public void evaluateMLPHousing() throws Exception {
		evaluate(MLP, HOUSING);
	}

	@Test
	public void evaluateSGDHousing() throws Exception {
		evaluate(SGD, HOUSING);
	}

	@Test
	public void evaluateSVRHousing() throws Exception {
		evaluate(SVR, HOUSING);
	}

	@Test
	public void evaluateLinearSVRHousing() throws Exception {
		evaluate(LINEAR_SVR, HOUSING);
	}

	@Test
	public void evaluateNuSVRHousing() throws Exception {
		evaluate(NU_SVR, HOUSING);
	}

	@Test
	public void evaluateVotingEnsembleHousing() throws Exception {
		evaluate(VOTING_ENSEMBLE, HOUSING);
	}

	@Test
	public void evaluateGammaRegressionVisit() throws Exception {
		evaluate(GAMMA_REGRESSION, VISIT);
	}

	@Test
	public void evaluateGradientBoostingVisit() throws Exception {
		evaluate(GRADIENT_BOOSTING, VISIT);
	}

	@Test
	public void evaluatePoissonRegressionVisit() throws Exception {
		evaluate(POISSON_REGRESSION, VISIT);

		List<Integer> rows = Arrays.asList(1, 10, 100);

		evaluate(POISSON_REGRESSION, VISIT, new PositionalValueAssignment("edlevel", rows, null), new ExceptionAssignment(rows, new ValueCheckException("Field \"edlevel\" cannot accept missing value")));
		evaluate(POISSON_REGRESSION, VISIT, new PositionalValueAssignment("edlevel", rows, "Kindergarten"), new ExceptionAssignment(rows, new ValueCheckException("Field \"edlevel\" cannot accept invalid value \"Kindergarten\"")));
	}

	@Test
	public void evaluateTweedieRegressionVisit() throws Exception {
		evaluate(TWEEDIE_REGRESSION, VISIT);
	}

	@Test
	public void evaluateTweedieRegressionLogVisit() throws Exception {
		evaluate(TWEEDIE_REGRESSION + "Log", VISIT);
	}
}