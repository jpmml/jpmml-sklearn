/*
 * Copyright (c) 2026 Villu Ruusmann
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

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import org.jpmml.evaluator.Table;

abstract
public class ValueAssignment implements TableMutation {

	private String column = null;

	private Object value = null;


	public ValueAssignment(String column, Object value){
		setColumn(column);
		setValue(value);
	}

	@Override
	public Table apply(Table table){
		String column = getColumn();
		Object value = getValue();

		List<?> values = table.getValues(column);

		List<Integer> rows = selectRows(values);

		List<Object> mutatedValues = new ArrayList<>(values);

		for(Integer row : rows){
			mutatedValues.set(row, value);
		}

		table.setValues(column, mutatedValues);

		return table;
	}

	abstract
	public List<Integer> selectRows(List<?> values);

	public String getColumn(){
		return this.column;
	}

	private void setColumn(String column){
		this.column = Objects.requireNonNull(column);
	}

	public Object getValue(){
		return this.value;
	}

	private void setValue(Object value){
		this.value = value;
	}
}
