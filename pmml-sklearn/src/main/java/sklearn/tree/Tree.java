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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

import com.google.common.primitives.Doubles;
import com.google.common.primitives.Ints;
import org.jpmml.python.CythonObject;

public class Tree extends CythonObject {

	public Tree(String module, String name){
		super(module, name);
	}

	@Override
	public void __init__(Object[] args){

		// SkLearn 0.15 through 1.9
		if(args.length == INIT_ATTRIBUTES_V0_15.length){
			super.__setstate__(INIT_ATTRIBUTES_V0_15, args);
		} else

		// SkLearn 1.10+
		{
			super.__setstate__(INIT_ATTRIBUTES_V1_10, args);
		}
	}

	public int[] getChildrenLeft(){
		return Ints.toArray(getNodeAttribute("left_child"));
	}

	public int[] getChildrenRight(){
		return Ints.toArray(getNodeAttribute("right_child"));
	}

	public int[] getFeature(){
		return Ints.toArray(getNodeAttribute("feature"));
	}

	public double[] getThreshold(){
		return Doubles.toArray(getNodeAttribute("threshold"));
	}

	public int[] getNodeSamples(){
		return Ints.toArray(getNodeAttribute("n_node_samples"));
	}

	public double[] getWeightedNodeSamples(){
		return Doubles.toArray(getNodeAttribute("weighted_n_node_samples"));
	}

	public int[] getMissingGoToLeft(){
		return Ints.toArray(getNodeAttribute("missing_go_to_left"));
	}

	public int[] getSplitKind(){
		return Ints.toArray(getNodeAttribute("split_kind"));
	}

	public long[] getLeftCatBitset(){
		List<byte[]> leftCatBitsets = (List)getArray("nodes", "left_cat_bitset");

		long[] result = new long[leftCatBitsets.size() * 8];

		for(int i = 0; i < leftCatBitsets.size(); i++){
			byte[] leftCatBitset = leftCatBitsets.get(i);

			ByteBuffer buffer = ByteBuffer.wrap(leftCatBitset)
				.order(ByteOrder.LITTLE_ENDIAN);

			for(int j = 0; j < 8; j++){
				result[i * 8 + j] = Integer.toUnsignedLong(buffer.getInt());
			}
		}

		return result;
	}

	public int[] getNumberOfCategories(){
		return Ints.toArray(getNumberArray("n_categories"));
	}

	public double[] getValues(){
		return Doubles.toArray(getNumberArray("values"));
	}

	private List<Number> getNodeAttribute(String key){
		return (List)getArray("nodes", key);
	}

	public static final List<String> DTYPE_NODE_V0_15 = Arrays.asList("left_child", "right_child", "feature", "threshold", "impurity", "n_node_samples", "weighted_n_node_samples");
	public static final List<String> DTYPE_NODE_V1_3 = Arrays.asList("left_child", "right_child", "feature", "threshold", "impurity", "n_node_samples", "weighted_n_node_samples", "missing_go_to_left");
	public static final List<String> DTYPE_NODE_V1_10 = Arrays.asList("left_child", "right_child", "feature", "threshold", "left_cat_bitset", "impurity", "n_node_samples", "weighted_n_node_samples", "missing_go_to_left", "split_kind");

	public static final int SPLIT_LEAF = -1;
	public static final int SPLIT_NUMERIC = 0;
	public static final int SPLIT_CATEGORICAL_BITSET = 1;
	public static final int SPLIT_CATEGORICAL_HASH = 2;

	private static final String[] INIT_ATTRIBUTES_V0_15 = {
		"n_features",
		"n_classes",
		"n_outputs"
	};

	private static final String[] INIT_ATTRIBUTES_V1_10 = {
		"n_features",
		"n_classes",
		"n_outputs",
		"n_categories"
	};
}