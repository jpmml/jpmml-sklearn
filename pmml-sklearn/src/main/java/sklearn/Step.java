/*
 * Copyright (c) 2020 Villu Ruusmann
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
package sklearn;

import java.util.List;
import java.util.Map;

import org.jpmml.converter.ConversionException;
import org.jpmml.converter.ExceptionUtil;
import org.jpmml.python.Attribute;
import org.jpmml.python.ClassDictUtil;
import org.jpmml.python.MissingAttributeException;
import org.jpmml.python.PythonObject;
import org.jpmml.sklearn.SkLearnEncoder;
import org.jpmml.sklearn.SkLearnException;
import sklearn2pmml.SkLearn2PMMLFields;

abstract
public class Step extends PythonObject implements HasNumberOfFeatures, HasType {

	/**
	 * The parent step in the Scikit-Learn step graph.
	 * This field is set by the parent (to itself) only for the duration of the encode method, and restored afterwards.
	 */
	private Step parent = null;


	public Step(String module, String name){
		super(module, name);
	}

	@Override
	public Object getattr(String name){

		try {
			return super.getattr(name);
		} catch(MissingAttributeException mae){
			Attribute attribute = getFitMethod();

			throw new SkLearnException("The object (" + ClassDictUtil.formatClass(this) + ") is not fitted", mae)
				.setSolution("Call the " + ExceptionUtil.formatName(attribute.format()) + " method before conversion");
		}
	}

	public void checkVersion(){
		checkSkLearnVersion();
	}

	public void checkSkLearnVersion(){
		String sklearnVersion = getSkLearnVersion();
		String supportedSklearnVersion = "1.10.0";

		if(sklearnVersion != null && VersionUtil.compareVersion(sklearnVersion, supportedSklearnVersion) > 0){
			throw new SkLearnException("Scikit-Learn version " + ExceptionUtil.formatVersion(sklearnVersion) + " is not supported")
				.setSolution("Upgrade the converter to the latest version, or downgrade Scikit-Learn to version " + ExceptionUtil.formatVersion(supportedSklearnVersion));
		}
	}

	protected Attribute getFitMethod(){
		return new Attribute(this, "fit(X, y)");
	}

	public List<String> getFeatureNamesIn(){

		if(hasattr(SkLearnFields.FEATURE_NAMES_IN)){
			return getStringListLike(SkLearnFields.FEATURE_NAMES_IN);
		}

		return null;
	}

	public Map<String, ?> getInputTags(){
		return (Map)StepUtil.getTag(getSkLearnTags(), "input_tags");
	}

	public String getPMMLName(){
		return getOptionalString(SkLearn2PMMLFields.PMML_NAME);
	}

	public Step setPMMLName(String pmmlName){
		setattr(SkLearn2PMMLFields.PMML_NAME, pmmlName);

		return this;
	}

	public Map<String, ?> getSkLearnTags(){
		return getOptionalDict(SkLearnFields.SKLEARN_TAGS);
	}

	public String getSkLearnVersion(){
		String sklearnVersion = getOptionalString(SkLearnFields.SKLEARN_VERSION);

		if(sklearnVersion == null){
			Step parent = getParent();

			if(parent != null){
				return parent.getSkLearnVersion();
			}
		}

		return sklearnVersion;
	}

	public Classifier getClassifier(String name){
		return getEstimator(name, Classifier.class);
	}

	public Regressor getRegressor(String name){
		return getEstimator(name, Regressor.class);
	}

	public Estimator getEstimator(String name){
		return getEstimator(name, Estimator.class);
	}

	public <E extends Estimator> E getEstimator(String name, Class<? extends E> clazz){
		return getStep(name, new EstimatorCastFunction<>(clazz));
	}

	public Transformer getTransformer(String name){
		return getTransformer(name, Transformer.class);
	}

	public <E extends Transformer> E getTransformer(String name, Class<? extends E> clazz){
		return getStep(name, new TransformerCastFunction<>(clazz));
	}

	public Step getStep(String name){
		return getStep(name, Step.class);
	}

	public <E extends Step> E getStep(String name, Class<? extends E> clazz){
		return getStep(name, new StepCastFunction<>(clazz));
	}

	public <E extends Step> E getStep(String name, java.util.function.Function<Object, E> castFunction){

		try {
			return get(name, castFunction);
		} catch(ConversionException ce){
			throw ce.ensureContext(this);
		}
	}

	public Estimator getOptionalEstimator(String name){
		return getOptionalStep(name, new EstimatorCastFunction<>(Estimator.class));
	}

	public Transformer getOptionalTransformer(String name){
		return getOptionalStep(name, new TransformerCastFunction<>(Transformer.class));
	}

	public <E extends Step> E getOptionalStep(String name, java.util.function.Function<Object, E> castFunction){

		try {
			return getOptional(name, castFunction);
		} catch(ConversionException ce){
			throw ce.ensureContext(this);
		}
	}

	public <E extends Estimator> List<E> getEstimatorArray(String name, Class<? extends E> clazz){
		return getStepArray(name, new EstimatorCastFunction<>(clazz));
	}

	public <E extends Transformer> List<E> getTransformerArray(String name, Class<? extends E> clazz){
		return getStepArray(name, new TransformerCastFunction<>(clazz));
	}

	public <E extends Step> List<E> getStepArray(String name, java.util.function.Function<Object, E> castFunction){

		try {
			return getArray(name, castFunction);
		} catch(ConversionException ce){
			throw ce.ensureContext(this);
		}
	}

	public List<Classifier> getClassifierList(String name){
		return getEstimatorList(name, Classifier.class);
	}

	public List<Regressor> getRegressorList(String name){
		return getEstimatorList(name, Regressor.class);
	}

	public <E extends Estimator> List<E> getEstimatorList(String name, Class<? extends E> clazz){
		return getStepList(name, new EstimatorCastFunction<>(clazz));
	}

	public <E extends Transformer> List<E> getTransformerList(String name, Class<? extends E> clazz){
		return getStepList(name, new TransformerCastFunction<>(clazz));
	}

	public <E extends Step> List<E> getStepList(String name, java.util.function.Function<Object, E> castFunction){

		try {
			return getList(name, castFunction);
		} catch(ConversionException ce){
			throw ce.ensureContext(this);
		}
	}

	protected Object resolvePMMLOption(String key, boolean useSurrogate){
		return Step.PMML_VALUE_UNKNOWN;
	}

	public Step getParent(){
		return this.parent;
	}

	public void setParent(Step parent){
		this.parent = parent;
	}

	/**
	 * The parent step for physically or logically &quot;topmost&quot; steps in the main step graph.
	 * A physically topmost step is a standalone Scikit-Learn object that the user passed to the converter.
	 * A logically topmost step is one that does not connect to the surrounding step graph,
	 * such as an ad-hoc step that exists inside another Scikit-Learn object unbeknownst to the user.
	 *
	 * @see SkLearnEncoder.Stage#MAIN
	 */
	public static final Step PARENT_ROOT = null;

	/**
	 * The parent step for &quot;topmost&quot; steps in the output step graph.
	 * The main step graph and the output step graph are encoded in separate encoder stages,
	 * and therefore, symbolically, merit separate rooting.
	 *
	 * @see SkLearnEncoder.Stage#OUTPUT
	 */
	public static final Step PARENT_OUTPUT_ROOT = null;

	protected static final Object PMML_VALUE_UNKNOWN = new Object();
}