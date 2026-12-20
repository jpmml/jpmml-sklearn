from common import *

from lxml import etree
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from pandas import CategoricalDtype, DataFrame, Series
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import IncrementalPCA, PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor, ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import f_classif, f_regression
from sklearn.feature_selection import SelectFromModel, SelectKBest, SelectPercentile
from sklearn.frozen import FrozenEstimator
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor, LarsCV, Lasso, LassoCV, LassoLarsCV, LinearRegression, LogisticRegression, LogisticRegressionCV, OrthogonalMatchingPursuitCV, Perceptron, PoissonRegressor, QuantileRegressor, Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV, SGDClassifier, SGDOneClassSVM, SGDRegressor, TheilSenRegressor, TweedieRegressor
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestCentroid, NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import Binarizer, FunctionTransformer, KBinsDiscretizer, LabelBinarizer, LabelEncoder, MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, PolynomialFeatures, PowerTransformer, RobustScaler, StandardScaler, TargetEncoder
from sklearn.svm import LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM, SVC, SVR
from sklearn2pmml import make_pmml_pipeline
from sklearn2pmml import EstimatorProxy, SelectorProxy
from sklearn2pmml.decoration import Alias, CategoricalDomain, ContinuousDomain, ContinuousDomainEraser, DiscreteDomainEraser, MultiAlias, MultiDomain, OrdinalDomain
from sklearn2pmml.ensemble import GBDTLRClassifier
from sklearn2pmml.feature_extraction.text import Matcher, Splitter
from sklearn2pmml.feature_selection import SelectUnique
from sklearn2pmml.metrics import BinaryClassifierQuality, ClassifierQuality, ModelExplanation, RegressorQuality
from sklearn2pmml.pipeline import PMMLPipeline
from sklearn2pmml.preprocessing import AggregateTransformer, CastTransformer, ConcatTransformer, CutTransformer, DataFrameConstructor, DaysSinceYearTransformer, ExpressionTransformer, FilterLookupTransformer, LookupTransformer, MatchesTransformer, MultiCastTransformer, MultiLookupTransformer, PMMLLabelBinarizer, PMMLLabelEncoder, PowerFunctionTransformer, ReplaceTransformer, SeriesConstructor, StringNormalizer, SubstringTransformer, WordCountTransformer
from sklearn2pmml.util import Slicer
from sklearn_pandas import CategoricalImputer, DataFrameMapper
from xgboost.sklearn import XGBClassifier, XGBRegressor, XGBRFClassifier

import nltk
import numpy
import pandas
import sys

def pipeline_transform(pipeline, X):
	steps = pipeline.steps
	if len(steps) == 1:
		return pipeline_transform(steps[0][1], X)
	transformer_pipeline = Pipeline(steps[: -1] + [("estimator", None)])
	return transformer_pipeline.transform(X)

def make_interaction(left, right):
	pipeline = Pipeline([
		("mapper", DataFrameMapper([
			([left], LabelBinarizer()),
			([right], LabelBinarizer())
		])),
		("polynomial", PolynomialFeatures())
	])
	return pipeline

def make_kneighbor_cols(estimator):
	return ["neighbor(" + str(x + 1) + ")" for x in range(estimator.n_neighbors)]

def make_model_explanation(pipeline, quality_impl, X, y):
	model_explanation = ModelExplanation()
	quality = quality_impl(pipeline, X, y, target_field = y.name) \
		.with_all_metrics()
	model_explanation.append(quality)
	return model_explanation.tostring()

def make_missing_mask(X, column, step):
	mask = DataFrame(False, index = X.index, columns = X.columns)
	mask.loc[mask.index[::step], column] = True
	return mask

datasets = []

if __name__ == "__main__":
	if len(sys.argv) > 1:
		datasets = (sys.argv[1]).split(",")
	else:
		datasets = ["Audit", "Auto", "Housing", "Iris", "Sentiment", "Versicolor", "Visit", "Wheat"]

#
# Clustering
#

def kmeans_affinity(kmeans, X):
	affinity_0 = kmeans_distance(kmeans, 0, X)
	affinity_1 = kmeans_distance(kmeans, 1, X)
	affinity_2 = kmeans_distance(kmeans, 2, X)
	return DataFrame(numpy.transpose([affinity_0, affinity_1, affinity_2]), columns = ["affinity(0)", "affinity(1)", "affinity(2)"])

def kmeans_distance(kmeans, center, X):
	return numpy.sum(numpy.power(kmeans.cluster_centers_[center] - X, 2), axis = 1)

def build_wheat(wheat_df, clusterer, name, power_method = "box-cox", with_affinity = False, with_kneighbors = False, **pmml_options):
	wheat_X, wheat_y = split_csv(wheat_df)

	mapper = DataFrameMapper([
		(wheat_X.columns.values, [ContinuousDomain(with_statistics = True, dtype = float), PowerTransformer(method = power_method, standardize = True)])
	])
	pipeline = Pipeline([
		("mapper", mapper),
		("clusterer", clusterer)
	])
	pipeline.fit(wheat_X)
	pipeline = make_pmml_pipeline(pipeline)
	pipeline.configure(**pmml_options)
	store_pkl(pipeline, name)
	if hasattr(clusterer, "predict"):
		cluster = DataFrame(pipeline.predict(wheat_X), columns = ["cluster"])
	if with_affinity:
		Xt = pipeline_transform(pipeline, wheat_X)
		cluster_affinities = kmeans_affinity(clusterer, Xt)
		cluster = pandas.concat((cluster, cluster_affinities), axis = 1)
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, wheat_X)
		kneighbors = clusterer.kneighbors(Xt)
		cluster_ids = DataFrame(kneighbors[1], columns = make_kneighbor_cols(clusterer))
		cluster = cluster_ids
	store_csv(cluster, name)

if "Wheat" in datasets:
	wheat_df = load_wheat("Wheat")

	build_wheat(wheat_df, KMeans(n_clusters = 3, random_state = 13), "KMeansWheat", power_method = "box-cox", with_affinity = True)
	build_wheat(wheat_df, MiniBatchKMeans(n_clusters = 3, compute_labels = False, random_state = 13), "MiniBatchKMeansWheat", power_method = "yeo-johnson", with_affinity = True)
	build_wheat(wheat_df, NearestNeighbors(n_neighbors = 3, algorithm = "ball_tree"), "NearestNeighborsWheat", with_kneighbors = True)

#
# Binary classification
#

def build_audit(audit_df, classifier, name, with_proba = True, fit_params = {}, predict_params = {}, predict_proba_params = {}, **pmml_options):
	audit_X, audit_y = split_csv(audit_df)

	continuous_mapper = DataFrameMapper([
		(["Age", "Hours"], MultiDomain([ContinuousDomain(with_statistics = True) for i in range(0, 2)])),
		(["Income"], [ContinuousDomain(with_statistics = True), KBinsDiscretizer(n_bins = 3, strategy = "quantile")])
	])
	categorical_mapper = DataFrameMapper([
		(["Employment"], [CategoricalDomain(with_statistics = True), SubstringTransformer(0, 3), OneHotEncoder(drop = ["Con"], min_frequency = 0.05), SelectorProxy(SelectFromModel(DecisionTreeClassifier(random_state = 13)))]),
		(["Education"], [CategoricalDomain(with_statistics = True), ReplaceTransformer("[aeiou]", ""), OneHotEncoder(drop = "first", max_categories = 10), SelectorProxy(SelectFromModel(RandomForestClassifier(n_estimators = 3, random_state = 13), threshold = "1.25 * mean"))]),
		(["Marital"], [CategoricalDomain(with_statistics = True), LabelBinarizer(neg_label = -1, pos_label = 1), SelectKBest(k = 3)]),
		(["Occupation"], [CategoricalDomain(with_statistics = True), LabelBinarizer(), SelectKBest(k = 3)]),
		(["Gender"], [CategoricalDomain(with_statistics = True), MatchesTransformer("^Male$"), CastTransformer(int)]),
		(["Deductions"], [CategoricalDomain(with_statistics = True)]),
	])
	pipeline = PMMLPipeline([
		("union", FeatureUnion([
			("continuous", continuous_mapper),
			("categorical", Pipeline([
				("mapper", categorical_mapper),
				("polynomial", PolynomialFeatures())
			]))
		])),
		("classifier", classifier)
	])
	pipeline.fit(audit_X, audit_y, **fit_params)
	pipeline.configure(**pmml_options)
	if isinstance(classifier, EstimatorProxy):
		estimator = classifier.estimator
		if hasattr(estimator, "feature_importances_"):
			estimator.pmml_feature_importances_ = estimator.feature_importances_
		if hasattr(estimator, "estimators_"):
			child_estimators = estimator.estimators_
			if isinstance(child_estimators, numpy.ndarray):
				child_estimators = child_estimators.flatten().tolist()
			for child_estimator in child_estimators:
				if hasattr(child_estimator, "feature_importances_"):
					child_estimator.pmml_feature_importances_ = child_estimator.feature_importances_
	elif isinstance(classifier, (XGBClassifier, XGBRFClassifier)):
		classifier.pmml_feature_importances_ = classifier.feature_importances_
	else:
		pass
	if isinstance(classifier, GaussianNB):
		pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params, precision = 1e-12, zeroThreshold = 1e-12)
	elif isinstance(classifier, XGBClassifier):
		pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params, precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params)
	pipeline.customize(command = "insert", pmml_element = make_model_explanation(pipeline, BinaryClassifierQuality, audit_X, audit_y))
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_X, **predict_params), columns = ["Adjusted"])
	if with_proba:
		adjusted_proba = DataFrame(pipeline.predict_proba(audit_X, **predict_proba_params), columns = ["probability(0)", "probability(1)"])
		adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit", stringify = False)

	build_audit(audit_df, AdaBoostClassifier(estimator = DecisionTreeClassifier(max_depth = 3), n_estimators = 11, random_state = 13), "AdaBoostAudit")
	build_audit(audit_df, EstimatorProxy(DecisionTreeClassifier(min_samples_leaf = 2, random_state = 13)), "DecisionTreeAudit")
	build_audit(audit_df, BaggingClassifier(DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), n_estimators = 3, max_features = 0.5, random_state = 13), "DecisionTreeEnsembleAudit")
	build_audit(audit_df, CalibratedClassifierCV(DecisionTreeClassifier(min_samples_leaf = 15, random_state = 13), ensemble = False, method = "isotonic"), "DecisionTreeIsotonicAudit")
	build_audit(audit_df, DummyClassifier(strategy = "most_frequent"), "DummyAudit")
	build_audit(audit_df, EstimatorProxy(ExtraTreesClassifier(n_estimators = 10, min_samples_leaf = 5, random_state = 13)), "ExtraTreesAudit")
	build_audit(audit_df, CalibratedClassifierCV(GradientBoostingClassifier(loss = "exponential", init = None, random_state = 13), ensemble = True), "GradientBoostingSigmoidAudit")
	build_audit(audit_df, HistGradientBoostingClassifier(max_iter = 71, random_state = 13), "HistGradientBoostingAudit")
	build_audit(audit_df, LinearDiscriminantAnalysis(solver = "lsqr"), "LinearDiscriminantAnalysisAudit")
	build_audit(audit_df, LinearSVC(penalty = "l1", dual = False, max_iter = 10000, random_state = 13), "LinearSVCAudit", with_proba = False)
	build_audit(audit_df, CalibratedClassifierCV(LinearSVC(dual = False, random_state = 13), ensemble = True, method = "isotonic"), "LinearSVCIsotonicAudit")
	build_audit(audit_df, LogisticRegressionCV(cv = 3, scoring = "accuracy", solver = "newton-cg", max_iter = 500), "LogisticRegressionAudit")
	build_audit(audit_df, BaggingClassifier(LogisticRegression(max_iter = 10000), n_estimators = 3, max_features = 0.5, random_state = 13), "LogisticRegressionEnsembleAudit")
	build_audit(audit_df, GaussianNB(), "GaussianNBAudit")
	build_audit(audit_df, OneVsRestClassifier(LogisticRegression(max_iter = 10000)), "OneVsRestAudit")
	build_audit(audit_df, EstimatorProxy(RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13)), "RandomForestAudit")
	build_audit(audit_df, CalibratedClassifierCV(RandomForestClassifier(n_estimators = 3, min_samples_leaf = 15, random_state = 13), ensemble = False, method = "sigmoid"), "RandomForestSigmoidAudit")
	build_audit(audit_df, CalibratedClassifierCV(RandomForestClassifier(n_estimators = 3, min_samples_leaf = 15, random_state = 13), ensemble = False, method = "temperature"), "RandomForestTemperatureAudit")
	build_audit(audit_df, RidgeClassifierCV(), "RidgeAudit", with_proba = False)
	build_audit(audit_df, BaggingClassifier(RidgeClassifier(random_state = 13), n_estimators = 3, max_features = 0.5, random_state = 13), "RidgeEnsembleAudit")
	build_audit(audit_df, CalibratedClassifierCV(RidgeClassifier(), ensemble = True, method = "sigmoid"), "RidgeSigmoidAudit")
	build_audit(audit_df, CalibratedClassifierCV(RidgeClassifier(), ensemble = True, method = "temperature"), "RidgeTemperatureAudit")
	build_audit(audit_df, StackingClassifier([("lda", LinearDiscriminantAnalysis(solver = "lsqr")), ("lr", LogisticRegression(max_iter = 10000))], final_estimator = GradientBoostingClassifier(n_estimators = 11, random_state = 13)), "StackingEnsembleAudit")
	build_audit(audit_df, SVC(gamma = "auto"), "SVCAudit", with_proba = False)
	build_audit(audit_df, VotingClassifier([("dt", DecisionTreeClassifier(random_state = 13)), ("nb", GaussianNB()), ("lr", LogisticRegression(max_iter = 10000))], voting = "soft", weights = [3, 1, 2]), "VotingEnsembleAudit", input_float = False)

def build_audit_dict(audit_df, classifier, name, with_proba = True):
	audit_X, audit_y = split_csv(audit_df)
	audit_dict_X = audit_X.to_dict("records")

	header = {
		"copyright" : "Copyright (c) 2021 Villu Ruusmann",
		"description" : "Integration test for dictionary (key-value mappings) input",
		"modelVersion" : "1.0.0"
	}
	pipeline = PMMLPipeline([
		("dict-transformer", DictVectorizer()),
		("classifier", classifier)
	], header = header)
	pipeline.fit(audit_dict_X, audit_y)
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_dict_X), columns = ["Adjusted"])
	if with_proba:
		adjusted_proba = DataFrame(pipeline.predict_proba(audit_dict_X), columns = ["probability(0)", "probability(1)"])
		adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit", stringify = False)
	
	build_audit_dict(audit_df, DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), "DecisionTreeAuditDict")
	build_audit_dict(audit_df, LogisticRegression(max_iter = 10000), "LogisticRegressionAuditDict")
	build_audit_dict(audit_df, NearestCentroid(), "NearestCentroidAuditDict", with_proba = False)

def build_audit_cat(audit_df, classifier, name):
	audit_X, audit_y = split_csv(audit_df)

	def _check_multiword(pipeline):
		multiword = False
		for predictors in pipeline["classifier"]._predictors:
			for predictor in predictors:
				bitsets = predictor.binned_left_cat_bitsets
				if (bitsets[:, 1:] != 0).any():
					multiword = True
		assert multiword

	pipeline = PMMLPipeline([
		("classifier", classifier)
	])
	pipeline.fit(audit_X, audit_y)
	_check_multiword(pipeline)
	pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)

	adjusted = DataFrame(pipeline.predict(audit_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit", stringify = False)

	audit_df = audit_df[["Age", "Hours", "Income", "Adjusted"]]

	build_audit_cat(audit_df, HistGradientBoostingClassifier(max_iter = 11, categorical_features = ["Age"], random_state = 13), "HistGradientBoostingAuditCat")

def build_audit_dtype(audit_df, classifier, name, **pmml_options):
	audit_X, audit_y = split_csv(audit_df)

	pipeline = PMMLPipeline([
		("classifier", classifier)
	])
	pipeline.fit(audit_X, audit_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)

	adjusted = DataFrame(pipeline.predict(audit_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit", stringify = False)

	cat_cols = ["Employment", "Education", "Marital", "Occupation", "Gender"]

	audit_object_df = audit_df.drop(columns = ["Deductions"])
	audit_object_df[cat_cols] = audit_object_df[cat_cols].astype(object)

	build_audit_dtype(audit_object_df, DecisionTreeClassifier(categorical_features = cat_cols, min_samples_leaf = 5, splitter = "random", random_state = 13), "DecisionTreeAuditCat")

	cat_mask = [column in (cat_cols + ["Deductions"]) for column in audit_df.columns if column != "Adjusted"]

	build_audit_dtype(audit_df, RandomForestClassifier(n_estimators = 5, categorical_features = cat_mask, min_samples_leaf = 5, random_state = 13), "RandomForestAuditCat")

if "Audit" in datasets:
	audit_na_df = load_audit("AuditNA", stringify = False)

	cat_cols = ["Employment", "Education", "Marital", "Occupation", "Gender"]

	audit_na_object_df = audit_na_df.drop(columns = ["Deductions"])
	audit_na_object_df[cat_cols] = audit_na_object_df[cat_cols].astype(object)

	build_audit_dtype(audit_na_object_df, DecisionTreeClassifier(categorical_features = cat_cols, min_samples_leaf = 5, splitter = "random", random_state = 13), "DecisionTreeAuditCatNA", allow_missing = True)

	cat_mask = [column in (cat_cols + ["Deductions"]) for column in audit_na_df.columns if column != "Adjusted"]

	build_audit_dtype(audit_na_df, RandomForestClassifier(n_estimators = 5, categorical_features = cat_mask, min_samples_leaf = 5, random_state = 13), "RandomForestAuditCatNA", allow_missing = True)

def build_audit_na(audit_na_df, classifier, name, with_proba = True, fit_params = {}, predict_params = {}, predict_proba_params = {}, predict_transformer = None, predict_proba_transformer = None, **pmml_options):
	audit_na_X, audit_na_y = split_csv(audit_na_df)

	employment_mapping = {
		numpy.str_("CONSULTANT") : "PRIVATE",
		numpy.str_("PSFEDERAL") : "PUBLIC",
		numpy.str_("PSLOCAL") : "PUBLIC",
		numpy.str_("PSSTATE") : "PUBLIC",
		numpy.str_("SELFEMP") : "PRIVATE",
		numpy.str_("PRIVATE") : "PRIVATE"
	}
	gender_mapping = {
		"FEMALE" : 0.0,
		"MALE" : 1.0,
		"MISSING_VALUE" : 0.5
	}
	mapper = DataFrameMapper(
		[(["Age"], [ContinuousDomain(missing_values = None, with_data = False, with_statistics = True), Alias(ExpressionTransformer("X[0] if pandas.notnull(X[0]) else -999", dtype = int), name = "flag_missing(Age, -999)"), SimpleImputer(missing_values = -999, strategy = "constant", fill_value = 38)])] +
		[(["Age", "Gender"], [MultiDomain([None, CategoricalDomain(missing_values = None, missing_value_replacement = "N/A", with_data = False)]), MissingIndicator()])] +
		[(["Hours"], [ContinuousDomain(missing_values = None, with_data = False, with_statistics = True), Alias(ExpressionTransformer("-999 if pandas.isnull(X[0]) else X[0]"), name = "flag_missing(Hours, -999)"), SimpleImputer(missing_values = -999, add_indicator = True)])] +
		[(["Income"], [ContinuousDomain(missing_values = None, outlier_treatment = "as_missing_values", low_value = 5000, high_value = 200000, with_data = False, with_statistics = True), SimpleImputer(strategy = "median", add_indicator = True)])] +
		[(["Employment"], [CategoricalDomain(missing_values = None, with_data = False, with_statistics = True), CategoricalImputer(missing_values = None), StringNormalizer(function = "uppercase"), LookupTransformer(employment_mapping, "OTHER"), StringNormalizer(function = "lowercase"), PMMLLabelBinarizer(), DiscreteDomainEraser()])] +
		[([column], [CategoricalDomain(missing_values = None, missing_value_replacement = "N/A", with_data = False, with_statistics = True), SimpleImputer(missing_values = "N/A", strategy = "most_frequent"), StringNormalizer(function = "lowercase"), PMMLLabelBinarizer(), DiscreteDomainEraser()]) for column in ["Education", "Marital", "Occupation"]] +
		# XXX
		#[(["Gender"], [CategoricalDomain(missing_values = None, with_data = False, with_statistics = True), SimpleImputer(strategy = "constant"), StringNormalizer(function = "uppercase"), LookupTransformer(gender_mapping, None)])]
		[(["Deductions"], [Alias(ExpressionTransformer("numpy.nan", dtype = float), name = "drop(Deductions)", prefit = True), SimpleImputer(strategy = "mean")])] +
		[(["Deductions"], [Alias(ExpressionTransformer("numpy.nan", dtype = float), name = "constant(Deductions)", prefit = True), SimpleImputer(strategy = "mean", keep_empty_features = True)])]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	], predict_transformer = predict_transformer, predict_proba_transformer = predict_proba_transformer)
	pipeline.fit(audit_na_X, audit_na_y, **fit_params)
	pipeline.configure(**pmml_options)
	pipeline.verify(audit_na_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params)
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_na_X, **predict_params), columns = ["Adjusted"])
	if with_proba:
		adjusted_proba = DataFrame(pipeline.predict_proba(audit_na_X, **predict_proba_params), columns = ["probability(0)", "probability(1)"])
		adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	if isinstance(classifier, DecisionTreeClassifier):
		Xt = pipeline_transform(pipeline, audit_na_X)
		adjusted_apply = DataFrame(classifier.apply(Xt), columns = ["nodeId"])
		adjusted = pandas.concat((adjusted, adjusted_apply), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_na_df = load_audit("AuditNA")

	build_audit_na(audit_na_df, LogisticRegression(solver = "newton-cholesky", max_iter = 500), "LogisticRegressionAuditNA", predict_proba_transformer = Alias(ExpressionTransformer("1 if X[1] > 0.75 else 0"), name = "eval(probability(1))", prefit = True))

def build_hist_audit_na(audit_na_df, classifier, name):
	audit_na_X, audit_na_y = split_csv(audit_na_df)

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["Age", "Hours", "Income"]] +
		[([column], CategoricalDomain(with_statistics = True, dtype = "category")) for column in ["Employment", "Education", "Marital", "Occupation", "Gender"]]
	, input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	])
	pipeline.fit(audit_na_X, audit_na_y)
	pipeline.verify(audit_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_na_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_na_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_na_df = load_audit("AuditNA")

	build_hist_audit_na(audit_na_df, HistGradientBoostingClassifier(max_iter = 71, categorical_features = "from_dtype", random_state = 13), "HistGradientBoostingAuditNA")

def build_tree_audit_na(audit_na_df, classifier, name, apply_transformer = None, **pmml_options):
	audit_na_X, audit_na_y = split_csv(audit_na_df)

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["Age", "Hours", "Income"]] +
		[([column], [CategoricalDomain(with_statistics = True), PMMLLabelBinarizer()]) for column in ["Employment", "Education", "Marital", "Occupation", "Gender"]]
	, input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	], apply_transformer = apply_transformer)
	pipeline.fit(audit_na_X, audit_na_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(audit_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_na_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_na_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	if isinstance(classifier, DecisionTreeClassifier):
		adjusted_apply = DataFrame(pipeline.apply_transform(audit_na_X), columns = ["nodeId", "eval(nodeId)"])
		adjusted = pandas.concat((adjusted, adjusted_apply), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_na_df = load_audit("AuditNA")

	build_tree_audit_na(audit_na_df, DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), "DecisionTreeAuditNA", apply_transformer = Alias(ExpressionTransformer("X[0] - 1", dtype = int), "eval(nodeId)", prefit = True), allow_missing = True, winner_id = True, class_extensions = {"event" : {0 : False, 1 : True}})
	build_tree_audit_na(audit_na_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "RandomForestAuditNA", allow_missing = True)

def build_ohe_audit(audit_df, classifier, name, **pmml_options):
	audit_X, audit_y = split_csv(audit_df)

	mask = make_missing_mask(audit_X, "Deductions", 50)

	mapper = DataFrameMapper([
		(["Age", "Hours", "Income"], ContinuousDomain(with_statistics = True)),
		(["Employment"], [CategoricalDomain(with_statistics = True), OneHotEncoder(handle_unknown = "warn", min_frequency = 50)]),
		(["Education"], [CategoricalDomain(with_statistics = True), OneHotEncoder(handle_unknown = "infrequent_if_exist", min_frequency = 1000)]),
		(["Occupation"], [CategoricalDomain(with_statistics = True), OneHotEncoder(min_frequency = 50)]),
		(["Marital"], OneHotEncoder(drop = "if_binary")),
		(["Gender"], [CategoricalDomain(with_statistics = True), OneHotEncoder(drop = "first", min_frequency = 10000)]),
		(["Deductions"], [CategoricalDomain(invalid_value_treatment = "as_is"), Alias(ExpressionTransformer("X[0].lower() if pandas.notnull(X[0]) else None", dtype = str), name = "lower(Deductions)", prefit = True), OneHotEncoder()])
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	])
	pipeline.fit(audit_X.mask(mask), audit_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(audit_X.sample(frac = 0.05, random_state = 13))
	pipeline.customize(command = "insert", pmml_element = make_model_explanation(pipeline, BinaryClassifierQuality, audit_X, audit_y))
	store_pkl(pipeline, name)
	adjusted = DataFrame(pipeline.predict(audit_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit")

	build_ohe_audit(audit_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "OneHotEncoderAudit", allow_missing = True)

def build_encoder_audit_na(audit_na_df, classifier, name, cont_transformer = None, cat_transformer = None, with_invalid = False, **pmml_options):
	audit_na_X, audit_na_y = split_csv(audit_na_df)

	if with_invalid:
		mask = numpy.ones((audit_na_X.shape[0], ), dtype = bool)

		mask = numpy.logical_and(mask, audit_na_X.Employment != "SelfEmp")
		mask = numpy.logical_and(mask, audit_na_X.Education != "Professional")
		mask = numpy.logical_and(mask, audit_na_X.Marital != "Divorced")
		mask = numpy.logical_and(mask, audit_na_X.Occupation != "Service")

		audit_na_X = audit_na_X[mask]
		audit_na_y = audit_na_y[mask]

	cont_cols = ["Age", "Hours", "Income"]
	cat_cols = ["Employment", "Education", "Marital", "Occupation", "Gender"]

	audit_na_X[cat_cols] = audit_na_X[cat_cols].replace({numpy.nan : pandas.NA})

	cont_transformer = [ContinuousDomain(invalid_value_treatment = ("as_is" if with_invalid else "return_invalid"), with_statistics = True)] + ([cont_transformer] if cont_transformer else [])
	cat_transformer = [CategoricalDomain(invalid_value_treatment = ("as_is" if with_invalid else "return_invalid"), with_statistics = True)] + ([cat_transformer] if cat_transformer else [])

	mapper = DataFrameMapper([
		(cont_cols, cont_transformer),
		(cat_cols, cat_transformer)
	], input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	])
	pipeline.fit(audit_na_X, audit_na_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(audit_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)

	if with_invalid:
		audit_na_X, audit_na_y = split_csv(audit_na_df)

	adjusted = DataFrame(pipeline.predict(audit_na_X), columns = ["Adjusted"])
	adjusted_proba = DataFrame(pipeline.predict_proba(audit_na_X), columns = ["probability(0)", "probability(1)"])
	adjusted = pandas.concat((adjusted, adjusted_proba), axis = 1)
	store_csv(adjusted, name)

if "Audit" in datasets:
	audit_na_df = load_audit("AuditNA")

	def make_rf_classifier():
		return RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13)

	build_encoder_audit_na(audit_na_df, make_rf_classifier(), "OneHotEncoderAuditNA", cat_transformer = OneHotEncoder(handle_unknown = "ignore", min_frequency = 0.05), with_invalid = True, allow_missing = True)
	build_encoder_audit_na(audit_na_df, make_rf_classifier(), "OrdinalEncoderAuditNA", cat_transformer = make_pipeline(OrdinalEncoder(), OneHotEncoder()), with_invalid = False, allow_missing = True)
	build_encoder_audit_na(audit_na_df, make_rf_classifier(), "TargetEncoderAuditNA", cat_transformer = TargetEncoder(cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 13)), with_invalid = True, allow_missing = True)

def build_multi_audit(audit_df, classifier, name, with_proba = False, with_kneighbors = False):
	audit_X, audit_y = split_multi_csv(audit_df, ["Gender", "Adjusted"])

	audit_y["Gender"] = audit_y["Gender"].astype(str)
	audit_y["Adjusted"] = audit_y["Adjusted"].astype(str)

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["Age", "Hours", "Income"]] +
		[([column], [CategoricalDomain(with_statistics = True), LabelBinarizer()]) for column in ["Employment", "Education", "Marital", "Occupation"]]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	])
	pipeline.fit(audit_X, audit_y)
	store_pkl(pipeline, name)
	gender_adjusted = DataFrame(pipeline.predict(audit_X), columns = ["Gender", "Adjusted"])
	if with_proba:
		gender_adjusted_proba = pipeline.predict_proba(audit_X)
		for i, column in enumerate(["Gender", "Adjusted"]):
			proba = DataFrame(gender_adjusted_proba[i], columns = ["probability(" + column + ", " + str(value) + ")" for value in classifier.classes_[i]])
			gender_adjusted = pandas.concat((gender_adjusted, proba), axis = 1)
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, audit_X)
		kneighbors = classifier.kneighbors(Xt)
		gender_adjusted_ids = DataFrame(kneighbors[1] + 1, columns = make_kneighbor_cols(classifier))
		gender_adjusted = pandas.concat((gender_adjusted, gender_adjusted_ids), axis = 1)
	store_csv(gender_adjusted, name)

if "Audit" in datasets:
	audit_df = load_audit("Audit")

	build_multi_audit(audit_df, DecisionTreeClassifier(min_samples_leaf = 2, random_state = 13), "MultiDecisionTreeAudit", with_proba = True)
	build_multi_audit(audit_df, DummyClassifier(strategy = "prior"), "MultiDummyAudit", with_proba = True)
	build_multi_audit(audit_df, ExtraTreesClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "MultiExtraTreesAudit", with_proba = True)
	build_multi_audit(audit_df, KNeighborsClassifier(metric = "euclidean"), "MultiKNNAudit", with_kneighbors = True)
	build_multi_audit(audit_df, MultiOutputClassifier(LogisticRegression(max_iter = 10000)), "MultiLogisticRegressionAudit")
	build_multi_audit(audit_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "MultiRandomForestAudit", with_proba = True)

	# Translate labels from string to numeric
	# Use unique labels (-2/2 vs 0/1) between individual classifiers
	audit_df["Gender"] = audit_df["Gender"].replace("Male", -2).replace("Female", 2).astype(int)
	audit_df["Adjusted"] = audit_df["Adjusted"].astype(int)

	build_multi_audit(audit_df, ClassifierChain(LogisticRegression(solver = "newton-cholesky")), "LogisticRegressionChainAudit")

def build_versicolor(versicolor_df, classifier, name, with_proba = True, with_kneighbors = False, **pmml_options):
	if with_kneighbors:
		versicolor_df = versicolor_df.drop_duplicates().reset_index(drop = True)

	versicolor_X, versicolor_y = split_csv(versicolor_df)

	scaler = ColumnTransformer([
		("robust", RobustScaler(), numpy.asarray([0, 1])),
		("minmax", MinMaxScaler(), numpy.asarray([-2, -1]))
	], remainder = "drop")

	transformer = ColumnTransformer([
		("continuous_columns", Pipeline([
			("domain", ContinuousDomain(with_statistics = True)),
			("scaler", MultiAlias(scaler, names = ["scaler(" + column + ")" for column in versicolor_X.columns.values]))
		]), versicolor_X.columns.values)
	])
	pipeline = Pipeline([
		("transformer", transformer),
		("transformer-selector-pipeline", Pipeline([
			("polynomial", PolynomialFeatures(degree = 3)),
			("selector", SelectKBest(k = "all"))
		])),
		("classifier", classifier)
	])
	pipeline.fit(versicolor_X, versicolor_y)
	pipeline = make_pmml_pipeline(pipeline, active_fields = versicolor_X.columns.values, target_fields = [versicolor_y.name])
	pipeline.configure(**pmml_options)
	if isinstance(classifier, CalibratedClassifierCV) and isinstance(classifier.estimator, XGBClassifier):
		pipeline.verify(versicolor_X.sample(frac = 0.10, random_state = 13), precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(versicolor_X.sample(frac = 0.10, random_state = 13))
	store_pkl(pipeline, name)
	if isinstance(classifier, (FixedThresholdClassifier, TunedThresholdClassifierCV)):
		species = DataFrame(pipeline.predict(versicolor_X), columns = ["thresholded(Species)"])
	else:
		species = DataFrame(pipeline.predict(versicolor_X), columns = ["Species"])
	if with_proba:
		species_proba = DataFrame(pipeline.predict_proba(versicolor_X), columns = ["probability(0)", "probability(1)"])
		species = pandas.concat((species, species_proba), axis = 1)
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, versicolor_X)
		kneighbors = classifier.kneighbors(Xt)
		species_ids = DataFrame(kneighbors[1] + 1, columns = make_kneighbor_cols(classifier))
		species = pandas.concat((species, species_ids), axis = 1)
	store_csv(species, name)

if "Versicolor" in datasets:
	versicolor_df = load_versicolor("Versicolor")

	build_versicolor(versicolor_df, AdaBoostClassifier(n_estimators = 11, random_state = 13), "AdaBoostVersicolor")
	build_versicolor(versicolor_df, DummyClassifier(strategy = "prior"), "DummyVersicolor")
	build_versicolor(versicolor_df, KNeighborsClassifier(metric = "euclidean"), "KNNVersicolor", with_proba = False, with_kneighbors = True)
	build_versicolor(versicolor_df, TunedThresholdClassifierCV(LogisticRegression(), response_method = "predict_proba"), "LogisticRegressionVersicolor")
	build_versicolor(versicolor_df, MLPClassifier(activation = "tanh", hidden_layer_sizes = (8,), solver = "lbfgs", tol = 0.1, max_iter = 100, random_state = 13), "MLPVersicolor")
	build_versicolor(versicolor_df, Perceptron(random_state = 13), "PerceptronVersicolor", with_proba = False)
	build_versicolor(versicolor_df, SGDClassifier(max_iter = 100, random_state = 13), "SGDVersicolor", with_proba = False)
	build_versicolor(versicolor_df, FixedThresholdClassifier(SGDClassifier(loss = "log_loss", max_iter = 100, random_state = 13), response_method = "predict_proba", threshold = 0.75), "SGDLogVersicolor")
	build_versicolor(versicolor_df, GridSearchCV(SVC(gamma = "auto"), {"C" : [1, 3, 5]}), "SVCVersicolor", with_proba = False)
	build_versicolor(versicolor_df, RandomizedSearchCV(NuSVC(gamma = "auto"), {"nu" : [0.3, 0.4, 0.5, 0.6]}), "NuSVCVersicolor", with_proba = False)

def build_versicolor_direct(versicolor_df, classifier, name, with_proba = True, **pmml_options):
	versicolor_X, versicolor_y = split_csv(versicolor_df)

	transformer = ColumnTransformer([
		("all", "passthrough", numpy.asarray(["Sepal.Length", "Petal.Length", "Petal.Width"]))
	], remainder = "drop")
	pipeline = PMMLPipeline([
		("transformer", transformer),
		("passthrough-transformer", Slicer(start = None, stop = None)),
		("svd", TruncatedSVD(n_components = 2)),
		("classifier", classifier)
	])
	pipeline.fit(versicolor_X, versicolor_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(versicolor_X.sample(frac = 0.10, random_state = 13))
	store_pkl(pipeline, name)
	species = DataFrame(pipeline.predict(versicolor_X), columns = ["Species"])
	if with_proba:
		species_proba = DataFrame(pipeline.predict_proba(versicolor_X), columns = ["probability(0)", "probability(1)"])
		species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, name)

if "Versicolor" in datasets:
	build_versicolor_direct(versicolor_df, DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), "DecisionTreeVersicolor")

#
# Multi-class classification
#

def build_iris(iris_df, classifier, name, with_proba = True, with_kneighbors = False, fit_params = {}, predict_params = {}, predict_proba_params = {}, **pmml_options):
	if with_kneighbors:
		iris_df = iris_df.drop_duplicates().reset_index(drop = True)

	iris_X, iris_y = split_csv(iris_df)

	pipeline = Pipeline([
		("pipeline", Pipeline([
			("mapper", DataFrameMapper([
				(iris_X.columns.values, ContinuousDomain(with_statistics = True)),
				(["Sepal.Length", "Petal.Length"], AggregateTransformer(function = "mean")),
				(["Sepal.Width", "Petal.Width"], AggregateTransformer(function = "mean"))
			])),
			("transform", FeatureUnion([
				("normal_scale", FunctionTransformer(None, validate = True)),
				("log_scale", FunctionTransformer(numpy.log10, validate = True)),
				("power_scale", PowerFunctionTransformer(power = 2))
			], transformer_weights = {
				"normal_scale" : 1.0,
				"log_scale" : 1.5,
				"power_scale" : 0.5
			}))
		])),
		("pca", IncrementalPCA(n_components = 3, whiten = True)),
		("renamer", DataFrameConstructor(columns = ["pca(1)", "pca(2)", "pca(3)"], dtype = numpy.float64)),
		("classifier", classifier)
	])
	pipeline.fit(iris_X, iris_y, **fit_params)
	pipeline = make_pmml_pipeline(pipeline, active_fields = iris_X.columns.values, target_fields = [iris_y.name])
	pipeline.configure(**pmml_options)
	if isinstance(classifier, XGBClassifier):
		pipeline.verify(iris_X.sample(frac = 0.10, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params, precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(iris_X.sample(frac = 0.10, random_state = 13), predict_params = predict_params, predict_proba_params = predict_proba_params)
	store_pkl(pipeline, name)
	species = DataFrame(pipeline.predict(iris_X, **predict_params), columns = ["Species"])
	if with_proba:
		species_proba = DataFrame(pipeline.predict_proba(iris_X, **predict_proba_params), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
		species = pandas.concat((species, species_proba), axis = 1)
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, iris_X)
		kneighbors = classifier.kneighbors(Xt)
		species_ids = DataFrame(kneighbors[1] + 1, columns = make_kneighbor_cols(classifier))
		species = pandas.concat((species, species_ids), axis = 1)
	store_csv(species, name)

if "Iris" in datasets:
	iris_df = load_iris("Iris")

	build_iris(iris_df, DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), "DecisionTreeIris")
	build_iris(iris_df, BaggingClassifier(DecisionTreeClassifier(min_samples_leaf = 5, random_state = 13), n_estimators = 3, max_features = 0.5, random_state = 13), "DecisionTreeEnsembleIris")
	build_iris(iris_df, CalibratedClassifierCV(DecisionTreeClassifier(min_samples_leaf = 15, random_state = 13), ensemble = False, method = "isotonic"), "DecisionTreeIsotonicIris")
	build_iris(iris_df, CalibratedClassifierCV(DecisionTreeClassifier(min_samples_leaf = 15, random_state = 13), ensemble = False, method = "temperature"), "DecisionTreeTemperatureIris")
	build_iris(iris_df, DummyClassifier(strategy = "constant", constant = "versicolor"), "DummyIris")
	build_iris(iris_df, ExtraTreesClassifier(n_estimators = 10, min_samples_leaf = 5, random_state = 13), "ExtraTreesIris")
	build_iris(iris_df, GradientBoostingClassifier(init = None, n_estimators = 17, random_state = 13), "GradientBoostingIris")
	build_iris(iris_df, HistGradientBoostingClassifier(max_iter = 10, random_state = 13), "HistGradientBoostingIris")
	build_iris(iris_df, KNeighborsClassifier(metric = "manhattan"), "KNNIris", with_proba = False, with_kneighbors = True)
	build_iris(iris_df, LinearDiscriminantAnalysis(), "LinearDiscriminantAnalysisIris")
	build_iris(iris_df, LinearSVC(random_state = 13), "LinearSVCIris", with_proba = False)
	build_iris(iris_df, CalibratedClassifierCV(LinearSVC(random_state = 13), ensemble = False, method = "isotonic"), "LinearSVCIsotonicIris")
	build_iris(iris_df, LogisticRegressionCV(cv = 3, scoring = "accuracy"), "LogisticRegressionIris")
	build_iris(iris_df, BaggingClassifier(LogisticRegression(), n_estimators = 3, max_features = 0.5, random_state = 13), "LogisticRegressionEnsembleIris")
	build_iris(iris_df, MLPClassifier(hidden_layer_sizes = (6,), solver = "lbfgs", tol = 0.1, max_iter = 100, random_state = 13), "MLPIris")
	build_iris(iris_df, GaussianNB(), "GaussianNBIris")
	build_iris(iris_df, OneVsRestClassifier(LogisticRegression()), "OneVsRestIris")
	build_iris(iris_df, Perceptron(random_state = 13), "PerceptronIris", with_proba = False)
	build_iris(iris_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 5, random_state = 13), "RandomForestIris")
	build_iris(iris_df, RidgeClassifierCV(), "RidgeIris", with_proba = False)
	build_iris(iris_df, CalibratedClassifierCV(RidgeClassifier(), ensemble = True, method = "sigmoid"), "RidgeSigmoidIris")
	build_iris(iris_df, CalibratedClassifierCV(RidgeClassifier(), ensemble = False, method = "temperature"), "RidgeTemperatureIris")
	build_iris(iris_df, BaggingClassifier(RidgeClassifier(random_state = 13), n_estimators = 3, max_features = 0.5, random_state = 13), "RidgeEnsembleIris")
	build_iris(iris_df, SGDClassifier(max_iter = 100, random_state = 13), "SGDIris", with_proba = False)
	build_iris(iris_df, SGDClassifier(loss = "log_loss", max_iter = 100, random_state = 13), "SGDLogIris")
	build_iris(iris_df, CalibratedClassifierCV(SGDClassifier(max_iter = 100, random_state = 13), ensemble = True, method = "sigmoid"), "SGDSigmoidIris")
	build_iris(iris_df, StackingClassifier([("lda", LinearDiscriminantAnalysis()), ("lr", LogisticRegression())], final_estimator = GradientBoostingClassifier(n_estimators = 5, random_state = 13), passthrough = True), "StackingEnsembleIris")
	build_iris(iris_df, SVC(gamma = "auto"), "SVCIris", with_proba = False)
	build_iris(iris_df, NuSVC(gamma = "auto"), "NuSVCIris", with_proba = False)
	build_iris(iris_df, VotingClassifier([("dt", DecisionTreeClassifier(random_state = 13)), ("nb", GaussianNB()), ("lr", LogisticRegression())]), "VotingEnsembleIris", with_proba = False, input_float = False)

class IrisStandardScaler(StandardScaler):
	
	def __init__(self):
		super().__init__()
		self.pmml_base_class_ = StandardScaler

class IrisLogisticRegression(LogisticRegression):

	def __init__(self):
		super().__init__()
		self.pmml_base_class_ = "{}.{}".format(LogisticRegression.__module__, LogisticRegression.__name__)

def build_iris_frozen(iris_df):
	iris_X, iris_y = split_csv(iris_df)

	scaler = IrisStandardScaler()
	iris_Xt = scaler.fit_transform(iris_X)

	classifier = IrisLogisticRegression()
	classifier.fit(iris_Xt, iris_y)

	pipeline = Pipeline([
		("scaler", FrozenEstimator(scaler)),
		("classifier", FrozenEstimator(classifier))
	])
	pipeline.fit(iris_X, iris_y)

	pipeline = FrozenEstimator(pipeline)

	store_pkl(pipeline, "FrozenIris")
	species = DataFrame(pipeline.predict(iris_X), columns = ["y"])
	species_proba = DataFrame(pipeline.predict_proba(iris_X), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
	species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, "FrozenIris")

if "Iris" in datasets:
	iris_df = load_iris("Iris")

	build_iris_frozen(iris_df)

def build_iris_search(iris_df, searcher, name):
	iris_X, iris_y = split_csv(iris_df)

	searcher.fit(iris_X, iris_y)

	store_pkl(searcher, name)
	species = DataFrame(searcher.predict(iris_X), columns = ["y"])
	species_proba = DataFrame(searcher.predict_proba(iris_X), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
	species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, name)

if "Iris" in datasets:
	iris_df = load_iris("Iris")

	def make_search_pipeline():
		return Pipeline([
			("scaler", StandardScaler()),
			("classifier", LogisticRegression())
		])

	build_iris_search(iris_df, GridSearchCV(make_search_pipeline(), {"classifier__alpha" : [10.0, 1.0, 0.1]}), "GridSearchIris")
	build_iris_search(iris_df, RandomizedSearchCV(make_search_pipeline(), {"classifier__alpha" : [10.0, 1.0, 0.1]}, n_iter = 2, random_state = 13), "RandomizedSearchIris")

def build_iris_cat(iris_df, classifier, name, allow_float = False, **pmml_options):
	iris_X, iris_y = split_csv(iris_df)

	dtype = CategoricalDtype(categories = list(range(0, 10)))

	pipeline = PMMLPipeline([
		("discretizer", FunctionTransformer(numpy.rint)),
		("transformer", ColumnTransformer([
			("sepal_length", CastTransformer(dtype = "category") if allow_float else "drop", [0]),
			("sepal_width", Alias(ExpressionTransformer("X[0]" if allow_float else "int(X[0])", dtype = "category"), name = "int(Sepal.Width)", prefit = True), [1]),
			("petal_length", make_pipeline(Alias(ExpressionTransformer("X[0]", dtype = int), name = "rint(Petal.Length)", prefit = True), SeriesConstructor(name = None, dtype = dtype)), [2]),
			("petal_width", make_pipeline(Alias(ExpressionTransformer("X[0]", dtype = int), name = "rint(Petal.Width)", prefit = True), CastTransformer(dtype = dtype)), [3])
		])),
		("classifier", classifier)
	])
	pipeline.set_output(transform = "pandas")
	pipeline.fit(iris_X, iris_y)
	# XXX: With Pandas output, ColumnTransformer loses row alignment when combining results
	# from index-preserving (eg. CastTransformer) and index-resetting (eg. ExpressionTransformer) transformers.
	# The workaround is to use a contiguous (ie. 0..(n - 1) range) row index, which stays aligned even after index-resetting transformations.
	iris_sample_X = (iris_X.sample(frac = 0.10, random_state = 13)).reset_index(drop = True)
	if isinstance(classifier, XGBClassifier):
		pipeline.verify(iris_sample_X, precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(iris_sample_X)
	pipeline.configure(**pmml_options)
	store_pkl(pipeline, name)
	species = DataFrame(pipeline.predict(iris_X), columns = ["Species"])
	if isinstance(classifier, XGBClassifier):
		species["Species"] = classifier._le.inverse_transform(species["Species"])
	species_proba = DataFrame(pipeline.predict_proba(iris_X), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
	species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, name)

# XXX
iris_train_mask = numpy.random.choice([False, True], size = (150,), p = [0.5, 0.5])
iris_test_mask = ~iris_train_mask

def build_iris_opt(iris_df, classifier, name, fit_params = {}, **pmml_options):
	iris_X, iris_y = split_csv(iris_df)

	pipeline = PMMLPipeline([
		("classifier", classifier)
	])
	pipeline.fit(iris_X[iris_train_mask], iris_y[iris_train_mask], **fit_params)
	pipeline.configure(**pmml_options)
	if isinstance(classifier, XGBClassifier):
		pipeline.verify(iris_X.sample(frac = 0.10, random_state = 13), precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(iris_X.sample(frac = 0.10, random_state = 13))
	store_pkl(pipeline, name)
	species = DataFrame(pipeline.predict(iris_X), columns = ["Species"])
	if isinstance(classifier, XGBClassifier):
		species["Species"] = classifier._le.inverse_transform(species["Species"])
	species_proba = DataFrame(pipeline.predict_proba(iris_X), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
	species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, name)

def build_tree_iris_na(iris_na_df, classifier, name, **pmml_options):
	iris_na_X, iris_na_y = split_csv(iris_na_df)

	pipeline = PMMLPipeline([
		("domain", ContinuousDomain(with_statistics = True)),
		("classifier", classifier)
	])
	pipeline.fit(iris_na_X, iris_na_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(iris_na_X.sample(frac = 0.10, random_state = 13))
	store_pkl(pipeline, name)
	species = DataFrame(pipeline.predict(iris_na_X), columns = ["Species"])
	species_proba = DataFrame(pipeline.predict_proba(iris_na_X), columns = ["probability(setosa)", "probability(versicolor)", "probability(virginica)"])
	species = pandas.concat((species, species_proba), axis = 1)
	store_csv(species, name)

if "Iris" in datasets:
	iris_na_df = load_iris("IrisNA")

	build_tree_iris_na(iris_na_df, DecisionTreeClassifier(random_state = 13), "DecisionTreeIrisNA", allow_missing = True)
	build_tree_iris_na(iris_na_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 5, random_state = 13), "RandomForestIrisNA", allow_missing = True)

#
# Text classification
#

def build_sentiment(sentiment_df, classifier, tokenizer, name, with_proba = True, **pmml_options):
	sentiment_X = sentiment_df["Sentence"]
	sentiment_y = sentiment_df["Score"]

	dtype = numpy.float32 if isinstance(classifier, RandomForestClassifier) else numpy.float64
	norm = "l1" if isinstance(classifier, LinearSVC) else "l2" if isinstance(classifier, LogisticRegressionCV) else None
	sublinear_tf = isinstance(classifier, LogisticRegressionCV)
	token_pattern = r"(?u)\b\w\w+\b" if tokenizer is None else None

	pipeline = PMMLPipeline([
		("union", FeatureUnion([
			("tf-idf", TfidfVectorizer(analyzer = "word", dtype = dtype, lowercase = True, ngram_range = (1, 2), norm = norm, preprocessor = None, stop_words = "english", strip_accents = None, sublinear_tf = sublinear_tf, token_pattern = token_pattern, tokenizer = tokenizer)),
			("count", WordCountTransformer())
		])),
		("selector", SelectKBest(f_classif, k = 1000)),
		("classifier", classifier)
	])
	pipeline.fit(sentiment_X, sentiment_y)
	pipeline.configure(**pmml_options)
	store_pkl(pipeline, name)
	score = DataFrame(pipeline.predict(sentiment_X), columns = ["Score"])
	if with_proba:
		score_proba = DataFrame(pipeline.predict_proba(sentiment_X), columns = ["probability(0)", "probability(1)"])
		score = pandas.concat((score, score_proba), axis = 1)
	store_csv(score, name)

if "Sentiment" in datasets:
	sentiment_df = load_sentiment("Sentiment")

	build_sentiment(sentiment_df, LinearSVC(random_state = 13), Splitter(), "LinearSVCSentiment", with_proba = False)
	build_sentiment(sentiment_df, LogisticRegressionCV(cv = 3, scoring = "accuracy", max_iter = 1000), None, "LogisticRegressionSentiment")
	build_sentiment(sentiment_df, RandomForestClassifier(n_estimators = 10, min_samples_leaf = 3, random_state = 13), Matcher(), "RandomForestSentiment")

def build_sentiment_nb(sentiment_df, classifier, name, vocabulary = None, with_proba = True):
	sentiment_X = sentiment_df["Sentence"]
	sentiment_y = sentiment_df["Score"]

	steps = []

	if vocabulary is not None:
		steps.append(("vectorizer", CountVectorizer(vocabulary = vocabulary, binary = isinstance(classifier, BernoulliNB))))
	else:
		steps.append(("vectorizer", CountVectorizer(max_features = 100, binary = isinstance(classifier, BernoulliNB))))
	if isinstance(classifier, CategoricalNB):
		steps.append(("densifier", FunctionTransformer(lambda x: x.toarray(), accept_sparse = True)))
		steps.append(("discretizer", KBinsDiscretizer(n_bins = 3, encode = "ordinal", strategy = "uniform")))
	steps.append(("classifier", classifier))

	pipeline = PMMLPipeline(steps)
	pipeline.fit(sentiment_X, sentiment_y)
	if not isinstance(classifier, CategoricalNB):
		store_pkl(pipeline, name)
	score = DataFrame(pipeline.predict(sentiment_X), columns = ["Score"])
	if with_proba:
		score_proba = DataFrame(pipeline.predict_proba(sentiment_X), columns = ["probability({})".format(label) for label in classifier.classes_])
		score = pandas.concat((score, score_proba), axis = 1)
	if isinstance(classifier, CategoricalNB):
		fitted_steps = pipeline.steps
		pipeline = PMMLPipeline(fitted_steps[:1] + fitted_steps[2:])
		pipeline.active_fields = numpy.asarray([sentiment_X.name])
		pipeline.target_fields = numpy.asarray([sentiment_y.name])
		store_pkl(pipeline, name)
	store_csv(score, name)

if "Sentiment" in datasets:
	sentiment_df = load_sentiment("Sentiment")

	vocabulary = CountVectorizer(max_features = 100) \
		.fit(sentiment_df["Sentence"]) \
		.get_feature_names_out()
	vocabulary = numpy.asarray(vocabulary, dtype = str)

	nltk.download("vader_lexicon", quiet = True)

	sentiment_analyzer = SentimentIntensityAnalyzer()

	def vader_binary_label(text):
		score = sentiment_analyzer.polarity_scores(text)["compound"]
		if score >= 0:
			return "positive"
		else:
			return "negative"

	sentiment_df["Score"] = sentiment_df["Sentence"].apply(vader_binary_label)

	build_sentiment_nb(sentiment_df, BernoulliNB(alpha = 0, force_alpha = True), "BernoulliNBSentiment", vocabulary = vocabulary)
	build_sentiment_nb(sentiment_df, CategoricalNB(alpha = 0, force_alpha = True), "CategoricalNBSentiment", vocabulary = vocabulary)
	build_sentiment_nb(sentiment_df, ComplementNB(alpha = 1e-5, force_alpha = True), "ComplementNBSentiment", vocabulary = vocabulary)
	build_sentiment_nb(sentiment_df, MultinomialNB(alpha = 1e-5, force_alpha = True), "MultinomialNBSentiment", vocabulary = vocabulary)

	def vader_multiclass_label(text):
		score = sentiment_analyzer.polarity_scores(text)["compound"]
		if score >= 0.05:
			return "positive"
		elif score <= -0.05:
			return "negative"
		else:
			return "neutral"

	sentiment_df["Score"] = sentiment_df["Sentence"].apply(vader_multiclass_label)

	build_sentiment_nb(sentiment_df, BernoulliNB(alpha = 0.75), "BernoulliNBSmoothSentiment")
	build_sentiment_nb(sentiment_df, CategoricalNB(alpha = 0.75), "CategoricalNBSmoothSentiment")
	build_sentiment_nb(sentiment_df, ComplementNB(alpha = 0.75), "ComplementNBSmoothSentiment")
	build_sentiment_nb(sentiment_df, MultinomialNB(alpha = 0.75), "MultinomialNBSmoothSentiment")

#
# Ordinal classification
#

def build_auto_ordinal(auto_df, classifier, name, with_str_labels = True):
	auto_X, auto_y = split_csv(auto_df)

	categories = ["bad", "poor", "fair", "good", "excellent"]
	category_mapping = {idx : category for idx, category in enumerate(categories)}

	def _encode(y):
		return numpy.vectorize(lambda x: category_mapping[x])(y)

	binner = KBinsDiscretizer(n_bins = len(categories), encode = "ordinal", strategy = "kmeans")
	auto_y = binner.fit_transform(auto_y.values.reshape((-1, 1))).astype(int).ravel()

	if with_str_labels:
		auto_y = Series(_encode(auto_y), dtype = CategoricalDtype(categories = categories, ordered = True), name = "bin(mpg)")
	else:
		auto_y = Series(auto_y, name = "bin(mpg)")

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["displacement", "horsepower", "weight", "acceleration"]] +
		[([column], [CategoricalDomain(with_statistics = True), OneHotEncoder(drop = "first")]) for column in ["cylinders", "model_year", "origin"]]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("classifier", classifier)
	])
	pipeline.fit(auto_X, auto_y)
	if with_str_labels:
		pass
	else:
		classifier.pmml_classes_ = categories
	store_pkl(pipeline, name)
	if with_str_labels:
		mpg_bin = DataFrame(pipeline.predict(auto_X), columns = ["bin(mpg)"])
	else:
		mpg_bin = DataFrame(_encode(pipeline.predict(auto_X)), columns = ["bin(mpg)"])
	mpg_bin_proba = DataFrame(pipeline.predict_proba(auto_X), columns = ["probability({})".format(category) for category in categories])
	mpg_bin = pandas.concat((mpg_bin, mpg_bin_proba), axis = 1)
	store_csv(mpg_bin, name)

#
# Regression
#

def build_auto(auto_df, regressor, name, fit_params = {}, predict_params = {}, **pmml_options):
	auto_X, auto_y = split_csv(auto_df)

	cylinders_origin_mapping = {
		(numpy.int8(8), 1) : numpy.str_("8/1"),
		(numpy.int8(6), 1) : numpy.str_("6/1"),
		(numpy.int8(4), 1) : numpy.str_("4/1"),
		(numpy.int8(6), 2) : numpy.str_("6/2"),
		(numpy.int8(4), 2) : numpy.str_("4/2"),
		(numpy.int8(4), 3) : numpy.str_("4/3")
	}
	mapper = DataFrameMapper([
		(["cylinders"], [CategoricalDomain(with_statistics = True), Alias(ExpressionTransformer("X[0] % 2.0 > 0.0", dtype = numpy.int8), name = "odd(cylinders)", prefit = True)]),
		(["cylinders", "origin"], [MultiDomain([None, CategoricalDomain(with_statistics = True)]), MultiLookupTransformer(cylinders_origin_mapping, default_value = numpy.str_("other")), OneHotEncoder()]),
		(["model_year"], [CategoricalDomain(with_statistics = True), CastTransformer(str), ExpressionTransformer("'19' + X[0] + '-01-01'"), CastTransformer("datetime64[D]"), DaysSinceYearTransformer(1977), Binarizer(threshold = 0)], {"alias" : "bin(model_year, 1977)"}),
		(["model_year", "origin"], [ConcatTransformer("/"), OneHotEncoder(sparse_output = False, max_categories = 15), SelectorProxy(SelectFromModel(RandomForestRegressor(n_estimators = 3, random_state = 13), threshold = "0.75 * mean"))]),
		(["weight", "displacement"], [ContinuousDomain(with_statistics = True), ExpressionTransformer("(X[0] / X[1]) + 0.5", dtype = numpy.float64)], {"alias" : "weight / displacement + 0.5"}),
		(["displacement", "horsepower", "weight", "acceleration"], [MultiDomain([None, ContinuousDomain(with_statistics = True), None, ContinuousDomain(with_statistics = True)]), StandardScaler()])
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("selector", SelectUnique()),
		("regressor", regressor)
	])
	pipeline.fit(auto_X, auto_y, **fit_params)
	pipeline.configure(**pmml_options)
	if isinstance(regressor, XGBRegressor):
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, precision = 1e-5, zeroThreshold = 1e-5)
	elif isinstance(regressor, KernelRidge):
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params, precision = 1e-11, zeroThreshold = 1e-11)
	else:
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), predict_params = predict_params)
	pipeline.customize(command = "insert", pmml_element = make_model_explanation(pipeline, RegressorQuality, auto_X, auto_y))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_X, **predict_params), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_df = load_auto("Auto")

	auto_df["cylinders"] = auto_df["cylinders"].astype(int)
	auto_df["model_year"] = auto_df["model_year"].astype(int)
	auto_df["origin"] = auto_df["origin"].astype(int)

	build_auto(auto_df, AdaBoostRegressor(DecisionTreeRegressor(min_samples_leaf = 5, random_state = 13), random_state = 13, n_estimators = 17), "AdaBoostAuto")
	build_auto(auto_df, ARDRegression(), "BayesianARDAuto")
	build_auto(auto_df, BayesianRidge(), "BayesianRidgeAuto")
	build_auto(auto_df, DecisionTreeRegressor(min_samples_leaf = 2, random_state = 13), "DecisionTreeAuto")
	build_auto(auto_df, BaggingRegressor(DecisionTreeRegressor(min_samples_leaf = 5, random_state = 13), n_estimators = 3, max_features = 0.5, random_state = 13), "DecisionTreeEnsembleAuto")
	build_auto(auto_df, DummyRegressor(strategy = "median"), "DummyAuto")
	build_auto(auto_df, ElasticNetCV(cv = 3, random_state = 13), "ElasticNetAuto")
	build_auto(auto_df, ExtraTreesRegressor(n_estimators = 10, min_samples_leaf = 5, random_state = 13), "ExtraTreesAuto")
	build_auto(auto_df, GradientBoostingRegressor(init = None, random_state = 13), "GradientBoostingAuto")
	build_auto(auto_df, HuberRegressor(max_iter = 1000), "HuberAuto")
	build_auto(auto_df, KernelRidge(), "KernelRidgeAuto")
	build_auto(auto_df, LarsCV(cv = 3), "LarsAuto")
	build_auto(auto_df, LassoCV(cv = 3, random_state = 13), "LassoAuto")
	build_auto(auto_df, LassoLarsCV(cv = 3), "LassoLarsAuto")
	build_auto(auto_df, LinearRegression(), "LinearRegressionAuto")
	build_auto(auto_df, BaggingRegressor(LinearRegression(), max_features = 0.75, random_state = 13), "LinearRegressionEnsembleAuto")
	build_auto(auto_df, OrthogonalMatchingPursuitCV(cv = 3), "OMPAuto")
	build_auto(auto_df, PLSRegression(), "PLSRegressionAuto")
	build_auto(auto_df, QuantileRegressor(quantile = 0.65), "CQRAuto")
	build_auto(auto_df, RandomForestRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "RandomForestAuto")
	build_auto(auto_df, RidgeCV(), "RidgeAuto")
	build_auto(auto_df, StackingRegressor([("ridge", Ridge(random_state = 13)), ("lasso", Lasso(random_state = 13))], final_estimator = GradientBoostingRegressor(n_estimators = 7, random_state = 13)), "StackingEnsembleAuto")
	build_auto(auto_df, TheilSenRegressor(n_subsamples = 31, random_state = 13), "TheilSenAuto")
	build_auto(auto_df, VotingRegressor([("dt", DecisionTreeRegressor(random_state = 13)), ("knn", KNeighborsRegressor(algorithm = "kd_tree")), ("lr", LinearRegression())], weights = [3, 1, 2]), "VotingEnsembleAuto", input_float = False)

if "Auto" in datasets:
	build_auto(auto_df, TransformedTargetRegressor(DecisionTreeRegressor(random_state = 13)), "TransformedDecisionTreeAuto")
	build_auto(auto_df, TransformedTargetRegressor(LinearRegression(), func = numpy.log, inverse_func = numpy.exp), "TransformedLinearRegressionAuto")

def build_auto_dtype(auto_df, regressor, name, **pmml_options):
	auto_X, auto_y = split_csv(auto_df)

	pipeline = PMMLPipeline([
		("regressor", regressor)
	])
	pipeline.fit(auto_X, auto_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)

	mpg = DataFrame(pipeline.predict(auto_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_df = load_auto("Auto")

	cat_cols = ["cylinders", "model_year", "origin"]

	auto_df[cat_cols] = auto_df[cat_cols].astype(int)

	auto_category_df = auto_df.copy()
	auto_category_df["cylinders"] = auto_category_df["cylinders"].astype(CategoricalDtype(ordered = True))
	auto_category_df["model_year"] = auto_category_df["model_year"].astype(CategoricalDtype(ordered = True))
	auto_category_df["origin"] = auto_category_df["origin"].astype("category")

	build_auto_dtype(auto_category_df, DecisionTreeRegressor(categorical_features = "from_dtype", min_samples_leaf = 5, splitter = "random", random_state = 13), "DecisionTreeAutoCat")

	cat_indices = [auto_df.columns.get_loc(column) for column in cat_cols]

	build_auto_dtype(auto_df, RandomForestRegressor(n_estimators = 5, categorical_features = cat_indices, min_samples_leaf = 5, random_state = 13), "RandomForestAutoCat")

if "Auto" in datasets:
	auto_na_df = load_auto("AutoNA")

	cat_cols = ["cylinders", "model_year", "origin"]

	auto_na_category_df = auto_na_df.copy()
	auto_na_category_df["cylinders"] = auto_na_category_df["cylinders"].astype("Int64").astype(CategoricalDtype(ordered = True))
	auto_na_category_df["model_year"] = auto_na_category_df["model_year"].astype("Int64").astype(CategoricalDtype(ordered = True))
	auto_na_category_df["origin"] = auto_na_category_df["origin"].astype("Int64").astype("category")

	build_auto_dtype(auto_na_category_df, DecisionTreeRegressor(categorical_features = "from_dtype", min_samples_leaf = 5, splitter = "random", random_state = 13), "DecisionTreeAutoCatNA", allow_missing = True)

	cat_indices = [auto_na_df.columns.get_loc(column) for column in cat_cols]

	build_auto_dtype(auto_na_df, RandomForestRegressor(n_estimators = 5, categorical_features = cat_indices, min_samples_leaf = 5, random_state = 13), "RandomForestAutoCatNA", allow_missing = True)

def build_hist_auto(auto_df, regressor, name):
	auto_X, auto_y = split_csv(auto_df)

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["displacement", "horsepower", "weight", "acceleration"]] +
		[([column], CategoricalDomain(with_statistics = True)) for column in ["cylinders", "model_year", "origin"]]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	pipeline.fit(auto_X, auto_y)
	pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	build_hist_auto(auto_df, HistGradientBoostingRegressor(max_iter = 31, categorical_features = [4, 5, 6], random_state = 13), "HistGradientBoostingAuto")	

def build_isotonic_auto(auto_isotonic_X, auto_y, regressor, name):
	pipeline = PMMLPipeline([
		("regressor", regressor)
	])
	pipeline.fit(auto_isotonic_X, auto_y)
	pipeline.verify(auto_isotonic_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_isotonic_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	build_isotonic_auto(auto_df["acceleration"], auto_df["mpg"], IsotonicRegression(increasing = True, out_of_bounds = "nan"), "IsotonicRegressionIncrAuto")
	build_isotonic_auto(auto_df["weight"], auto_df["mpg"], IsotonicRegression(increasing = False, y_min = 12, y_max = 36, out_of_bounds = "clip"), "IsotonicRegressionDecrAuto")

# XXX
auto_train_mask = numpy.random.choice([False, True], size = (392,), p = [0.8, 0.2])
auto_test_mask = ~auto_train_mask

def build_auto_opt(auto_df, regressor, name, fit_params = {}, **pmml_options):
	auto_X, auto_y = split_csv(auto_df)

	pipeline = PMMLPipeline([
		("regressor", regressor)
	])
	pipeline.fit(auto_X[auto_train_mask], auto_y[auto_train_mask], **fit_params)
	pipeline.configure(**pmml_options)
	if isinstance(regressor, XGBRegressor):
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_X), columns = ["mpg"])
	store_csv(mpg, name)

def build_auto_na(auto_na_df, regressor, name, predict_transformer = None, **pmml_options):
	auto_na_X, auto_na_y = split_csv(auto_na_df)

	mapper = DataFrameMapper(
		[([column], [CategoricalImputer(missing_values = -1), PMMLLabelBinarizer()]) for column in ["cylinders", "model_year"]] +
		[(["origin"], [SimpleImputer(missing_values = -1, strategy = "most_frequent"), OneHotEncoder()])] +
		[(["acceleration"], [ContinuousDomain(with_statistics = True, missing_values = None), CutTransformer(bins = [5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25], labels = False), CategoricalImputer(), LabelBinarizer()])] +
		[(["displacement"], [ContinuousDomain(with_statistics = True, missing_values = None), SimpleImputer(), CutTransformer(bins = [0, 100, 200, 300, 400, 500], labels = ["XS", "S", "M", "L", "XL"]), LabelBinarizer()])] +
		[(["horsepower"], [ContinuousDomain(with_statistics = True, missing_values = None, outlier_treatment = "as_extreme_values", low_value = 50, high_value = 225), SimpleImputer(strategy = "median")])] +
		[(["weight"], [ContinuousDomain(with_statistics = True, missing_values = None, outlier_treatment = "as_extreme_values", low_value = 2000, high_value = 5000), SimpleImputer(strategy = "median")])]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	], predict_transformer = predict_transformer)
	pipeline.fit(auto_na_X, auto_na_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(auto_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_na_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_na_df = load_auto("AutoNA")

	auto_na_df["cylinders"] = auto_na_df["cylinders"].fillna(-1).astype(int)
	auto_na_df["model_year"] = auto_na_df["model_year"].fillna(-1).astype(int)
	auto_na_df["origin"] = auto_na_df["origin"].fillna(-1).astype(int)

	build_auto_na(auto_na_df, LinearRegression(), "LinearRegressionAutoNA", predict_transformer = CutTransformer(bins = [0, 10, 20, 30, 40], labels = ["0-10", "10-20", "20-30", "30-40"]))

def build_hist_auto_na(auto_na_df, regressor, name):
	auto_na_X, auto_na_y = split_csv(auto_na_df)

	mapper = DataFrameMapper([
		(["displacement", "horsepower", "weight", "acceleration"], ContinuousDomain(with_statistics = True)),
		(["cylinders", "model_year", "origin"], [CategoricalDomain(with_statistics = True), MultiCastTransformer(dtypes = ["category", CategoricalDtype(), "category"])])
	], input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	pipeline.fit(auto_na_X, auto_na_y)
	pipeline.verify(auto_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_na_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_na_df = load_auto("AutoNA")

	build_hist_auto_na(auto_na_df, HistGradientBoostingRegressor(max_iter = 31, categorical_features = "from_dtype", random_state = 13), "HistGradientBoostingAutoNA")

def build_tree_auto_na(auto_na_df, regressor, name, apply_transformer = None, **pmml_options):
	auto_na_X, auto_na_y = split_csv(auto_na_df)

	mapper = DataFrameMapper(
		[([column], ContinuousDomain(with_statistics = True)) for column in ["displacement", "horsepower", "weight", "acceleration"]] +
		[([column], [CategoricalDomain(with_statistics = True, dtype = "Int64"), PMMLLabelBinarizer()]) for column in ["cylinders", "model_year", "origin"]]
	, input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	], apply_transformer = apply_transformer)
	pipeline.fit(auto_na_X, auto_na_y)
	if isinstance(regressor, DecisionTreeRegressor):
		tree = regressor.tree_
		node_impurity = {node_idx : tree.impurity[node_idx] for node_idx in range(0, tree.node_count) if tree.impurity[node_idx] != 0.0}
		pmml_options["node_extensions"] = {regressor.criterion : node_impurity}
	pipeline.configure(**pmml_options)
	pipeline.verify(auto_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_na_X), columns = ["mpg"])
	if isinstance(regressor, DecisionTreeRegressor):
		mpg_apply = DataFrame(pipeline.apply_transform(auto_na_X), columns = ["nodeId", "eval(nodeId)"])
		mpg = pandas.concat((mpg, mpg_apply), axis = 1)
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_na_df = load_auto("AutoNA")

	build_tree_auto_na(auto_na_df, DecisionTreeRegressor(min_samples_leaf = 2, random_state = 13), "DecisionTreeAutoNA", apply_transformer = Alias(ExpressionTransformer("X[0] - 1", dtype = int), "eval(nodeId)", prefit = True), allow_missing = True, winner_id = True)
	build_tree_auto_na(auto_na_df, ExtraTreesRegressor(n_estimators = 10, min_samples_leaf = 5, random_state = 13), "ExtraTreesAutoNA", allow_missing = True)
	build_tree_auto_na(auto_na_df, RandomForestRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "RandomForestAutoNA", allow_missing = True)

def build_ohe_auto(auto_df, regressor, name, **pmml_options):
	auto_X, auto_y = split_csv(auto_df)

	mask = make_missing_mask(auto_X, "origin", 25)

	mapper = DataFrameMapper([
		(["horsepower", "weight", "acceleration"], ContinuousDomain(with_statistics = True)),
		(["cylinders"], [OrdinalDomain(with_statistics = True), OneHotEncoder()]),
		(["model_year"], [CategoricalDomain(with_statistics = True), OrdinalEncoder(), OneHotEncoder()]),
		(["displacement"], [ContinuousDomain(with_statistics = True), KBinsDiscretizer(n_bins = 3, encode = "ordinal", strategy = "uniform"), OneHotEncoder()]),
		(["origin"], OneHotEncoder(handle_unknown = "ignore", min_frequency = 20))
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	pipeline.fit(auto_X.mask(mask), auto_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13))
	pipeline.customize(command = "insert", pmml_element = make_model_explanation(pipeline, RegressorQuality, auto_X, auto_y))
	store_pkl(pipeline, name)
	mpg = DataFrame(pipeline.predict(auto_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_df = load_auto("Auto")

	build_ohe_auto(auto_df, RandomForestRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "OneHotEncoderAuto")

def build_encoder_auto_na(auto_na_df, regressor, name, cont_transformer = None, cat_transformer = None, with_invalid = False, **pmml_options):
	auto_na_X, auto_na_y = split_csv(auto_na_df)

	if with_invalid:
		mask = numpy.ones((auto_na_X.shape[0], ), dtype = bool)

		mask = numpy.logical_and(mask, auto_na_X.cylinders != 6)
		mask = numpy.logical_and(mask, ~auto_na_X.model_year.isin([76, 77]))

		auto_na_X = auto_na_X[mask]
		auto_na_y = auto_na_y[mask] 

	cont_transformer = [ContinuousDomain(invalid_value_treatment = ("as_is" if with_invalid else "return_invalid"), with_statistics = True)] + ([cont_transformer] if cont_transformer else [])
	cat_transformer = [CategoricalDomain(invalid_value_treatment = ("as_is" if with_invalid else "return_invalid"), with_statistics = True)] + ([cat_transformer] if cat_transformer else [])

	mapper = DataFrameMapper([
		(["displacement", "horsepower", "weight", "acceleration"], cont_transformer),
		(["cylinders", "model_year", "origin"], cat_transformer)
	], input_df = True, df_out = True)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	pipeline.fit(auto_na_X, auto_na_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(auto_na_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)

	if with_invalid:
		auto_na_X, auto_na_y = split_csv(auto_na_df)

	mpg = DataFrame(pipeline.predict(auto_na_X), columns = ["mpg"])
	store_csv(mpg, name)

if "Auto" in datasets:
	auto_na_df = load_auto("AutoNA")

	def make_rf_regressor():
		return RandomForestRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13)

	build_encoder_auto_na(auto_na_df, make_rf_regressor(), "OneHotEncoderAutoNA", cat_transformer = OneHotEncoder(handle_unknown = "infrequent_if_exist", max_categories = 4), with_invalid = True, allow_missing = True)
	build_encoder_auto_na(auto_na_df, make_rf_regressor(), "OrdinalEncoderAutoNA", cat_transformer = make_pipeline(OrdinalEncoder(), OneHotEncoder()), with_invalid = False, allow_missing = True)
	build_encoder_auto_na(auto_na_df, make_rf_regressor(), "TargetEncoderAutoNA", cat_transformer = TargetEncoder(cv = KFold(n_splits = 5, shuffle = True, random_state = 13)), with_invalid = True, allow_missing = True)

def build_multi_auto(auto_df, regressor, name, with_kneighbors = False):
	auto_X, auto_y = split_multi_csv(auto_df, ["acceleration", "mpg"])

	mapper = DataFrameMapper([
		(["displacement", "horsepower", "weight"], ContinuousDomain(with_statistics = True)),
		(["cylinders"], [CategoricalDomain(with_statistics = True, invalid_value_treatment = "as_is"), OneHotEncoder(handle_unknown = "infrequent_if_exist")]),
		(["model_year"], [CategoricalDomain(with_statistics = True, invalid_value_treatment = "as_is"), OneHotEncoder(max_categories = 10, handle_unknown = "infrequent_if_exist")]),
		(["origin"], [CategoricalDomain(with_statistics = True, invalid_value_treatment = "as_is"), OneHotEncoder(handle_unknown = "infrequent_if_exist", max_categories = 5)])
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	if isinstance(regressor, LinearRegression):
		mask = numpy.logical_and(auto_X["cylinders"] != 5, auto_X["model_year"] != 80)
		pipeline.fit(auto_X[mask], auto_y[mask])
	else:
		pipeline.fit(auto_X, auto_y)
	if isinstance(regressor, MLPRegressor):
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), precision = 1e-12, zeroThreshold = 1e-12)
	elif isinstance(regressor, XGBRegressor):
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13), precision = 1e-5, zeroThreshold = 1e-5)
	else:
		pipeline.verify(auto_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	acceleration_mpg = DataFrame(pipeline.predict(auto_X), columns = ["acceleration", "mpg"])
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, auto_X)
		kneighbors = regressor.kneighbors(Xt)
		acceleration_mpg_ids = DataFrame(kneighbors[1] + 1, columns = make_kneighbor_cols(regressor))
		acceleration_mpg = pandas.concat((acceleration_mpg, acceleration_mpg_ids), axis = 1)
	store_csv(acceleration_mpg, name)

if "Auto" in datasets:
	auto_df = load_auto("Auto")

	build_multi_auto(auto_df, DecisionTreeRegressor(min_samples_leaf = 2, random_state = 13), "MultiDecisionTreeAuto")
	build_multi_auto(auto_df, DummyRegressor(strategy = "median"), "MultiDummyAuto")
	build_multi_auto(auto_df, ExtraTreesRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "MultiExtraTreesAuto")
	build_multi_auto(auto_df, LinearRegression(), "MultiLinearRegressionAuto")
	build_multi_auto(auto_df, KNeighborsRegressor(algorithm = "brute"), "MultiKNNAuto", with_kneighbors = True)
	build_multi_auto(auto_df, MLPRegressor(solver = "lbfgs", max_iter = 1000, random_state = 13), "MultiMLPAuto")
	build_multi_auto(auto_df, MultiOutputRegressor(LinearSVR(loss = "squared_epsilon_insensitive", dual = False, random_state = 13)), "MultiLinearSVRAuto")
	build_multi_auto(auto_df, PLSRegression(n_components = 3), "MultiPLSRegressionAuto")
	build_multi_auto(auto_df, RandomForestRegressor(n_estimators = 10, min_samples_leaf = 3, random_state = 13), "MultiRandomForestAuto")
	build_multi_auto(auto_df, TransformedTargetRegressor(LinearRegression(), func = numpy.log, inverse_func = numpy.exp), "TransformedMultiLinearRegressionAuto")
	build_multi_auto(auto_df, RegressorChain(LinearRegression()), "LinearRegressionChainAuto")

def build_housing(housing_df, regressor, name, with_kneighbors = False, **pmml_options):
	housing_X, housing_y = split_csv(housing_df)

	mapper = DataFrameMapper([
		(housing_X.columns.values, ContinuousDomain(with_statistics = True))
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("transformer-pipeline", Pipeline([
			("polynomial", PolynomialFeatures(degree = 2, interaction_only = True, include_bias = False)),
			("scaler", StandardScaler()),
			("passthrough-transformer", "passthrough"),
			("selector", SelectorProxy(SelectPercentile(score_func = f_regression, percentile = 35))),
			("passthrough-final-estimator", "passthrough")
		])),
		("regressor", regressor)
	])
	pipeline.fit(housing_X, housing_y)
	pipeline.configure(**pmml_options)
	pipeline.verify(housing_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	medv = DataFrame(pipeline.predict(housing_X), columns = ["MEDV"])
	if with_kneighbors:
		Xt = pipeline_transform(pipeline, housing_X)
		kneighbors = regressor.kneighbors(Xt)
		medv_ids = DataFrame(kneighbors[1] + 1, columns = make_kneighbor_cols(regressor))
		medv = pandas.concat((medv, medv_ids), axis = 1)
	store_csv(medv, name)

if "Housing" in datasets:
	housing_df = load_housing("Housing")

	build_housing(housing_df, AdaBoostRegressor(DecisionTreeRegressor(min_samples_leaf = 5, random_state = 13), n_estimators = 17, random_state = 13), "AdaBoostHousing")
	build_housing(housing_df, BayesianRidge(), "BayesianRidgeHousing")
	build_housing(housing_df, GradientBoostingRegressor(loss = "huber", random_state = 13), "GradientBoostingHousing")
	build_housing(housing_df, HistGradientBoostingRegressor(max_iter = 31, random_state = 13), "HistGradientBoostingHousing")
	build_housing(housing_df, KNeighborsRegressor(), "KNNHousing", with_kneighbors = True)
	build_housing(housing_df, MLPRegressor(activation = "tanh", hidden_layer_sizes = (26,), solver = "lbfgs", tol = 0.001, max_iter = 20000, max_fun = 100000, random_state = 13), "MLPHousing")
	build_housing(housing_df, SGDRegressor(loss = "huber", random_state = 13), "SGDHousing")
	build_housing(housing_df, SVR(gamma = "auto"), "SVRHousing")
	build_housing(housing_df, LinearSVR(random_state = 13), "LinearSVRHousing")
	build_housing(housing_df, NuSVR(gamma = "auto"), "NuSVRHousing")
	build_housing(housing_df, VotingRegressor([("dt", DecisionTreeRegressor(random_state = 13)), ("lr", LinearRegression())]), "VotingEnsembleHousing", input_float = False)

def build_visit(visit_df, regressor, name):
	visit_X, visit_y = split_csv(visit_df)

	mapper = DataFrameMapper(
		[(["edlevel"], [CategoricalDomain(with_statistics = True), OneHotEncoder()])] +
		[([bin_column], [CategoricalDomain(with_statistics = True), OneHotEncoder()]) for bin_column in ["outwork", "female", "married", "kids", "self"]] +
		[(["age"], ContinuousDomain(with_statistics = True))] +
		[(["hhninc", "educ"], ContinuousDomain(with_statistics = True))]
	)
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("regressor", regressor)
	])
	pipeline.fit(visit_X, visit_y)
	pipeline.verify(visit_X.sample(frac = 0.05, random_state = 13))
	store_pkl(pipeline, name)
	docvis = DataFrame(pipeline.predict(visit_X), columns = ["docvis"])
	store_csv(docvis, name)

if "Visit" in datasets:
	visit_df = load_visit("Visit")

	build_visit(visit_df, GammaRegressor(), "GammaRegressionVisit")
	build_visit(visit_df, GradientBoostingRegressor(loss = "quantile", alpha = 0.9, random_state = 13), "GradientBoostingVisit")
	build_visit(visit_df, PoissonRegressor(max_iter = 1000), "PoissonRegressionVisit")
	# Explicit link overrides the power-derived default link
	build_visit(visit_df, TweedieRegressor(power = 1.5, link = "identity"), "TweedieRegressionVisit")
	build_visit(visit_df, TweedieRegressor(power = 0, link = "log", max_iter = 1000), "TweedieRegressionLogVisit")

#
# Outlier detection
#

def build_ocsvm_iris(iris_df, linear_model, name):
	iris_X, iris_y = split_csv(iris_df)

	mapper = DataFrameMapper([
		(iris_X.columns.values, [ContinuousDomain(with_statistics = True), StandardScaler()])
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("estimator", linear_model)
	])
	pipeline.fit(iris_X)
	store_pkl(pipeline, name)
	decisionFunction = DataFrame(pipeline.decision_function(iris_X), columns = ["decisionFunction"])
	outlier = DataFrame(pipeline.predict(iris_X) == -1, columns = ["outlier"]).replace(True, "true").replace(False, "false")
	store_csv(pandas.concat([decisionFunction, outlier], axis = 1), name)

if "Iris" in datasets:
	build_ocsvm_iris(iris_df, SGDOneClassSVM(average = True, random_state = 13), "SGDOneClassSVMIris")

def build_iforest_housing(housing_df, iforest, name, **pmml_options):
	housing_X, housing_y = split_csv(housing_df)

	mapper = DataFrameMapper([
		(housing_X.columns.values, ContinuousDomain(with_statistics = True))
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("estimator", iforest)
	])
	pipeline.fit(housing_X)
	pipeline.configure(**pmml_options)
	store_pkl(pipeline, name)
	decisionFunction = DataFrame(pipeline.decision_function(housing_X), columns = ["decisionFunction"])
	outlier = DataFrame(pipeline.predict(housing_X) == -1, columns = ["outlier"]).replace(True, "true").replace(False, "false")
	store_csv(pandas.concat([decisionFunction, outlier], axis = 1), name)

if "Housing" in datasets:
	build_iforest_housing(housing_df, IsolationForest(contamination = 0.1, max_features = 3, random_state = 13), "IsolationForestHousing")

def build_ocsvm_housing(housing_df, svm, name):
	housing_X, housing_y = split_csv(housing_df)

	mapper = DataFrameMapper([
		(housing_X.columns.values, ContinuousDomain(with_statistics = True))
	])
	pipeline = PMMLPipeline([
		("mapper", mapper),
		("transformer-pipeline", Pipeline([
			("none-transformer", None),
			("scaler", MaxAbsScaler()),
			("none-final-estimator", None)
		])),
		("estimator", svm)
	])
	pipeline.fit(housing_X)
	store_pkl(pipeline, name)
	decisionFunction = DataFrame(pipeline.decision_function(housing_X), columns = ["decisionFunction"])
	outlier = DataFrame(pipeline.predict(housing_X) <= 0, columns = ["outlier"]).replace(True, "true").replace(False, "false")
	store_csv(pandas.concat([decisionFunction, outlier], axis = 1), name)

if "Housing" in datasets:
	build_ocsvm_housing(housing_df, OneClassSVM(gamma = "auto", nu = 0.10), "OneClassSVMHousing")
