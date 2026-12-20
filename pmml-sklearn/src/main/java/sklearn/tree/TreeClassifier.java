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
package sklearn.tree;

import java.util.List;

import org.dmg.pmml.DataType;
import org.dmg.pmml.MiningFunction;
import org.dmg.pmml.Model;
import org.dmg.pmml.tree.TreeModel;
import org.jpmml.converter.CategoricalLabel;
import org.jpmml.converter.FieldNames;
import org.jpmml.converter.MultiLabel;
import org.jpmml.converter.PayloadManager;
import org.jpmml.converter.PredicateManager;
import org.jpmml.converter.Schema;
import sklearn.HasApplyField;
import sklearn.SkLearnClassifier;
import sklearn.preprocessing.OrdinalEncoder;

public class TreeClassifier extends SkLearnClassifier implements HasApplyField, HasCategoricalEncoder, HasTree, HasTreeOptions {

	public TreeClassifier(String module, String name){
		super(module, name);
	}

	@Override
	public DataType getDataType(){
		return DataType.FLOAT;
	}

	@Override
	public String getApplyField(){
		return FieldNames.NODE_ID;
	}

	@Override
	public TreeModel encodeModel(Schema schema){
		PredicateManager predicateManager = new PredicateManager();
		PayloadManager payloadManager = new PayloadManager();

		return encodeModel(predicateManager, payloadManager, schema);
	}

	public TreeModel encodeModel(PredicateManager predicateManager, PayloadManager payloadManager, Schema schema){
		int numberOfOutputs = getNumberOfOutputs();

		if(numberOfOutputs == 1){
			CategoricalLabel categoricalLabel = schema.requireCategoricalLabel();

			TreeModel treeModel = TreeUtil.encodeTreeModel(this, MiningFunction.CLASSIFICATION, predicateManager, payloadManager, schema);

			encodePredictProbaOutput(treeModel, DataType.DOUBLE, categoricalLabel);

			return treeModel;
		} else

		{
			MultiLabel multiLabel = schema.requireMultiLabel()
				.expectSize(numberOfOutputs);

			TreeModel treeModel = TreeUtil.encodeTreeModel(this, MiningFunction.CLASSIFICATION, predicateManager, payloadManager, schema);

			encodePredictProbaOutput(treeModel, DataType.DOUBLE, multiLabel);

			return treeModel;
		}
	}

	@Override
	public Schema configureSchema(Schema schema){
		return TreeUtil.configureSchema(this, schema);
	}

	@Override
	public Model configureModel(Model model){
		return TreeUtil.configureModel(this, model);
	}

	@Override
	public Tree getTree(){
		return get("tree_", Tree.class);
	}

	@Override
	public boolean hasMissingValueSupport(){
		return TreeUtil.hasMissingValueSupport(this);
	}

	@Override
	public List<Boolean> getIsCategorical(){
		return getBooleanArray("is_categorical_");
	}

	@Override
	public OrdinalEncoder getCategoricalEncoder(){
		return getOptional("_categorical_encoder", OrdinalEncoder.class);
	}
}