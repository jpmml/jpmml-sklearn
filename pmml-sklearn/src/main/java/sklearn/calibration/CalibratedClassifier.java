/*
 * Copyright (c) 2023 Villu Ruusmann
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
package sklearn.calibration;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

import com.google.common.collect.Iterables;
import org.dmg.pmml.Apply;
import org.dmg.pmml.Constant;
import org.dmg.pmml.DataType;
import org.dmg.pmml.DerivedField;
import org.dmg.pmml.MiningFunction;
import org.dmg.pmml.Model;
import org.dmg.pmml.OpType;
import org.dmg.pmml.Output;
import org.dmg.pmml.OutputField;
import org.dmg.pmml.ResultFeature;
import org.dmg.pmml.mining.MiningModel;
import org.dmg.pmml.mining.Segment;
import org.dmg.pmml.mining.Segmentation;
import org.dmg.pmml.regression.RegressionModel;
import org.dmg.pmml.regression.RegressionTable;
import org.jpmml.converter.CategoricalLabel;
import org.jpmml.converter.ContinuousFeature;
import org.jpmml.converter.ExpressionUtil;
import org.jpmml.converter.Feature;
import org.jpmml.converter.FieldNameUtil;
import org.jpmml.converter.Label;
import org.jpmml.converter.ModelUtil;
import org.jpmml.converter.Schema;
import org.jpmml.converter.SchemaUtil;
import org.jpmml.converter.mining.MiningModelUtil;
import org.jpmml.converter.regression.RegressionModelUtil;
import org.jpmml.python.functions.NumPyFunctions;
import org.jpmml.python.functions.SciPySpecialFunctions;
import org.jpmml.sklearn.SkLearnEncoder;
import sklearn.Calibrator;
import sklearn.Classifier;
import sklearn.Estimator;
import sklearn.EstimatorCastException;
import sklearn.EstimatorUtil;
import sklearn.HasEstimator;
import sklearn.SkLearnClassifier;
import sklearn.VersionUtil;
import sklearn.ensemble.gradient_boosting.GradientBoostingClassifier;
import sklearn.linear_model.LinearClassifier;

public class CalibratedClassifier extends SkLearnClassifier implements HasEstimator<Classifier> {

	public CalibratedClassifier(String module, String name){
		super(module, name);
	}

	@Override
	public Model encodeModel(Schema schema){
		List<? extends Calibrator> calibrators = getCalibrators();
		@SuppressWarnings("unused")
		List<?> classes = getClasses();
		Classifier estimator = getEstimator();
		String method = getMethod();
		String sklearnVersion = getSkLearnVersion();

		SkLearnEncoder encoder = (SkLearnEncoder)schema.getEncoder();
		CategoricalLabel categoricalLabel = schema.requireCategoricalLabel();
		List<? extends Feature> features = schema.getFeatures();

		Model model = estimator.encode(this, schema);

		List<Model> models = new ArrayList<>();

		List<Feature> decisionFunctionFeatures = new ArrayList<>();

		boolean decisionFunction;
		boolean logit = false;

		if(sklearnVersion != null && VersionUtil.compareVersion(sklearnVersion, "1.10.0") >= 0){
			decisionFunction = !estimator.hasProbabilityDistribution();

			if(!decisionFunction){
				logit = Objects.equals(CalibratedClassifier.METHOD_SIGMOID, method);
			}
		} else

		{
			decisionFunction = (estimator instanceof GradientBoostingClassifier) || (estimator instanceof LinearClassifier);
		} // End if

		if(decisionFunction){

			if(model instanceof MiningModel){
				MiningModel miningModel = (MiningModel)model;

				Segmentation segmentation = miningModel.requireSegmentation();

				List<Segment> segments = segmentation.requireSegments();

				List<Segment> regressorSegments = segments.subList(0, segments.size() - 1);
				for(Segment regressorSegment : regressorSegments){
					Model decisionFunctionModel = regressorSegment.requireModel();

					if(decisionFunctionModel.requireMiningFunction() != MiningFunction.REGRESSION){
						throw new IllegalArgumentException();
					}

					Output output = decisionFunctionModel.getOutput();
					if(output == null || !output.hasOutputFields()){
						throw new IllegalArgumentException();
					}

					List<OutputField> outputFields = output.getOutputFields();

					OutputField outputField;

					if(estimator instanceof LinearClassifier){
						RegressionModel regressionModel = (RegressionModel)decisionFunctionModel;

						regressionModel.setNormalizationMethod(RegressionModel.NormalizationMethod.NONE);

						outputField = Iterables.getOnlyElement(outputFields);
					} else

					if(estimator instanceof GradientBoostingClassifier){

						if(outputFields.size() == 1){
							// Ignored
						} else

						if(outputFields.size() == 2){
							outputFields.remove(1);
						} else

						{
							throw new IllegalArgumentException();
						}

						outputField = Iterables.getOnlyElement(outputFields);
					} else

					{
						throw new EstimatorCastException(estimator, Arrays.asList(LinearClassifier.class, GradientBoostingClassifier.class));
					} // End if

					if(outputField.getResultFeature() != ResultFeature.PREDICTED_VALUE){
						throw new IllegalArgumentException();
					}

					// XXX
					outputField.setName(getDecisionFunctionField(outputField.requireName()));

					models.add(decisionFunctionModel);

					decisionFunctionFeatures.add(new ContinuousFeature(encoder, outputField));
				}

				List<Segment> classifierSegments = Collections.singletonList(segments.get(segments.size() - 1));
				for(Segment classifierSegment : classifierSegments){
					RegressionModel normalizerModel = (RegressionModel)classifierSegment.requireModel();

					if(normalizerModel.requireMiningFunction() != MiningFunction.CLASSIFICATION){
						throw new IllegalArgumentException();
					}
				}
			} else

			if(model instanceof RegressionModel){
				RegressionModel regressionModel = (RegressionModel)model;

				List<RegressionTable> regressionTables = regressionModel.getRegressionTables();

				// XXX
				if(categoricalLabel.size() == 2){
					regressionTables = regressionTables.subList(0, 1);
				}

				for(RegressionTable regressionTable : regressionTables){
					OutputField outputField = ModelUtil.createPredictedField(getDecisionFunctionField(regressionTable.requireTargetCategory()), OpType.CONTINUOUS, DataType.DOUBLE)
						.setFinalResult(false);

					Output output = new Output()
						.addOutputFields(outputField);

					regressionTable.setTargetCategory(null);

					Model decisionFunctionModel = new RegressionModel(MiningFunction.REGRESSION, ModelUtil.createMiningSchema((Label)null), null)
						.setNormalizationMethod(RegressionModel.NormalizationMethod.NONE)
						.addRegressionTables(regressionTable)
						.setOutput(output);

					models.add(decisionFunctionModel);

					decisionFunctionFeatures.add(new ContinuousFeature(encoder, outputField));
				}
			} else

			{
				throw new IllegalArgumentException();
			}
		} else

		{
			Output output = EstimatorUtil.getFinalOutput(model);
			if(output == null){
				throw new IllegalArgumentException();
			}

			List<OutputField> outputFields = output.getOutputFields();
			for(OutputField outputField : outputFields){
				ResultFeature resultFeature = outputField.getResultFeature();

				switch(resultFeature){
					case PROBABILITY:
						{
							outputField.setName(getUncalibratedProbabilityField(outputField.getValue()));

							decisionFunctionFeatures.add(new ContinuousFeature(encoder, outputField));
						}
						break;
					default:
						break;
				}
			}

			models.add(model);
		}

		RegressionModel calibratorModel;

		if(Objects.equals(CalibratedClassifier.METHOD_ISOTONIC, method) || Objects.equals(CalibratedClassifier.METHOD_SIGMOID, method)){

			if(calibrators.size() == 1){
				categoricalLabel.expectCardinality(2);

				// XXX
				if(decisionFunctionFeatures.size() == 2){
					decisionFunctionFeatures = decisionFunctionFeatures.subList(1, 2);
				}

				SchemaUtil.checkSize(1, decisionFunctionFeatures);

				Calibrator calibrator = calibrators.get(0);
				Model featureModel = models.get(0);
				Feature feature = decisionFunctionFeatures.get(0);

				Feature calibratedFeature = calibrate(calibrator, featureModel, feature, logit, encoder);

				calibratorModel = RegressionModelUtil.createBinaryLogisticClassification(Collections.singletonList(calibratedFeature), Collections.singletonList(1d), null, RegressionModel.NormalizationMethod.NONE, false, schema);
			} else

			if(calibrators.size() >= 3){
				SchemaUtil.checkSize(calibrators.size(), decisionFunctionFeatures);

				categoricalLabel.expectCardinality(calibrators.size());

				List<RegressionTable> regressionTables = new ArrayList<>();

				for(int i = 0; i < calibrators.size(); i++){
					Calibrator calibrator = calibrators.get(i);
					Model featureModel = models.size() == 1 ? models.get(0) : models.get(i);
					Feature feature = decisionFunctionFeatures.get(i);

					Feature calibratedFeature = calibrate(calibrator, featureModel, feature, logit, encoder);

					RegressionTable regressionTable = RegressionModelUtil.createRegressionTable(Collections.singletonList(calibratedFeature), Collections.singletonList(1d), null)
						.setTargetCategory(categoricalLabel.getValue(i));

					regressionTables.add(regressionTable);
				}

				calibratorModel = new RegressionModel(MiningFunction.CLASSIFICATION, ModelUtil.createMiningSchema(categoricalLabel), regressionTables)
					.setNormalizationMethod(RegressionModel.NormalizationMethod.SIMPLEMAX);
			} else

			{
				throw new IllegalArgumentException();
			}
		} else

		if(Objects.equals(CalibratedClassifier.METHOD_TEMPERATURE, method)){
			TemperatureScaling temperatureScaling = (TemperatureScaling)Iterables.getOnlyElement(calibrators);

			Number beta = temperatureScaling.getBeta();

			List<RegressionTable> regressionTables = new ArrayList<>();

			if(decisionFunctionFeatures.size() == 1){
				categoricalLabel.expectCardinality(2);

				Model featureModel = models.get(0);
				Feature feature = decisionFunctionFeatures.get(0);

				encoder.export(featureModel, feature.getName());

				List<Number> coefficients = Arrays.asList(-beta.doubleValue(), beta);

				for(int i = 0; i < coefficients.size(); i++){
					Number coefficient = coefficients.get(i);

					RegressionTable regressionTable = RegressionModelUtil.createRegressionTable(Collections.singletonList(feature), Collections.singletonList(coefficient), null)
						.setTargetCategory(categoricalLabel.getValue(i));

					regressionTables.add(regressionTable);
				}
			} else

			if(decisionFunctionFeatures.size() >= 2){
				categoricalLabel.expectCardinality(decisionFunctionFeatures.size());

				for(int i = 0; i < decisionFunctionFeatures.size(); i++){
					Model featureModel = models.size() == 1 ? models.get(0) : models.get(i);
					Feature feature = decisionFunctionFeatures.get(i);

					encoder.export(featureModel, feature.getName());

					if(!decisionFunction){
						feature = log(featureModel, feature, encoder);
					}

					RegressionTable regressionTable = RegressionModelUtil.createRegressionTable(Collections.singletonList(feature), Collections.singletonList(beta), null)
						.setTargetCategory(categoricalLabel.getValue(i));

					regressionTables.add(regressionTable);
				}
			} else

			{
				throw new IllegalArgumentException();
			}

			calibratorModel = new RegressionModel(MiningFunction.CLASSIFICATION, ModelUtil.createMiningSchema(categoricalLabel), regressionTables)
				.setNormalizationMethod(RegressionModel.NormalizationMethod.SOFTMAX);
		} else

		{
			throw new IllegalArgumentException();
		}

		encodePredictProbaOutput(calibratorModel, DataType.DOUBLE, categoricalLabel);

		models.add(calibratorModel);

		return MiningModelUtil.createModelChain(models, Segmentation.MissingPredictionTreatment.RETURN_MISSING);
	}

	@Override
	public List<?> getClasses(){
		return getClasses("classes");
	}

	public List<Calibrator> getCalibrators(){
		return getEstimatorList("calibrators", Calibrator.class);
	}

	@Override
	public Classifier getEstimator(){
		return getClassifier("estimator");
	}

	public String getMethod(){
		return getEnum("method", this::getString, Arrays.asList(CalibratedClassifier.METHOD_ISOTONIC, CalibratedClassifier.METHOD_SIGMOID, CalibratedClassifier.METHOD_TEMPERATURE));
	}

	private String getDecisionFunctionField(Object value){
		Object pmmlSegmentId = getPMMLSegmentId();

		if(value instanceof String){
			String name = (String)value;

			// XXX
			value = extractArguments(Estimator.FIELD_DECISION_FUNCTION, name);
		}

		List<?> args;

		if(pmmlSegmentId != null){
			args = Arrays.asList(pmmlSegmentId, value);
		} else

		{
			args = Arrays.asList(value);
		}

		return FieldNameUtil.create(Estimator.FIELD_DECISION_FUNCTION, args);
	}

	private String getUncalibratedProbabilityField(Object value){
		Object pmmlSegmentId = getPMMLSegmentId();

		List<?> args;

		if(pmmlSegmentId != null){
			args = Arrays.asList(pmmlSegmentId, "uncalibrated", value);
		} else

		{
			args = Arrays.asList("uncalibrated", value);
		}

		return FieldNameUtil.create(Classifier.FIELD_PROBABILITY, args);
	}

	static
	private Feature calibrate(Calibrator calibrator, Model model, Feature feature, boolean logit, SkLearnEncoder encoder){
		encoder.export(model, feature.getName());

		if(logit){
			feature = logit(model, feature, encoder);
		}

		Feature calibratedFeature = Iterables.getOnlyElement(calibrator.encodeFeatures(Collections.singletonList(feature), encoder));

		DerivedField derivedField = encoder.removeDerivedField(calibratedFeature.getName());

		OutputField outputField = new OutputField(derivedField.requireName(), derivedField.requireOpType(), derivedField.requireDataType())
			.setResultFeature(ResultFeature.TRANSFORMED_VALUE)
			.setFinalResult(false)
			.setExpression(derivedField.requireExpression());

		derivedField = encoder.createDerivedField(model, outputField, true);

		return new ContinuousFeature(encoder, derivedField);
	}

	static
	private Feature log(Model model, Feature feature, SkLearnEncoder encoder){
		Apply apply = clip(feature, encoder);

		apply = (Apply)NumPyFunctions.LOG.encode(Collections.singletonList(apply), encoder);

		OutputField outputField = new OutputField(FieldNameUtil.create("log", feature), OpType.CONTINUOUS, DataType.DOUBLE)
			.setResultFeature(ResultFeature.TRANSFORMED_VALUE)
			.setFinalResult(false)
			.setExpression(apply);

		DerivedField derivedField = encoder.createDerivedField(model, outputField, true);

		return new ContinuousFeature(encoder, derivedField);
	}

	static
	private Feature logit(Model model, Feature feature, SkLearnEncoder encoder){
		Apply apply = clip(feature, encoder);

		apply = (Apply)SciPySpecialFunctions.LOGIT.encode(Collections.singletonList(apply), encoder);

		OutputField outputField = new OutputField(FieldNameUtil.create("logit", feature), OpType.CONTINUOUS, DataType.DOUBLE)
			.setResultFeature(ResultFeature.TRANSFORMED_VALUE)
			.setFinalResult(false)
			.setExpression(apply);

		DerivedField derivedField = encoder.createDerivedField(model, outputField, true);

		return new ContinuousFeature(encoder, derivedField);
	}

	static
	private Apply clip(Feature feature, SkLearnEncoder encoder){
		Constant lowerBound = ExpressionUtil.createConstant(0d + CalibratedClassifier.EPS);
		Constant upperBound = ExpressionUtil.createConstant(1d - CalibratedClassifier.EPS);

		return (Apply)NumPyFunctions.CLIP.encode(Arrays.asList(feature.ref(), lowerBound, upperBound), encoder);
	}

	private static final double EPS = Math.ulp(1d);

	private static final String METHOD_ISOTONIC = "isotonic";
	private static final String METHOD_SIGMOID = "sigmoid";
	private static final String METHOD_TEMPERATURE = "temperature";

}