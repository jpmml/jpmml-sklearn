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

import java.util.List;
import java.util.Objects;

public class PositionalValueAssignment extends ValueAssignment {

	private List<Integer> rows = null;


	public PositionalValueAssignment(String column, List<Integer> rows, Object value){
		super(column, value);

		setRows(rows);
	}

	@Override
	public List<Integer> selectRows(List<?> values){
		return getRows();
	}

	public List<Integer> getRows(){
		return this.rows;
	}

	private void setRows(List<Integer> rows){
		this.rows = Objects.requireNonNull(rows);
	}
}
