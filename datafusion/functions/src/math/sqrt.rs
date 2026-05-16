// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, PrimitiveArray};
use arrow::datatypes::DataType::{Float32, Float64};
use arrow::datatypes::{DataType, Float32Type, Float64Type};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::interval_arithmetic::Interval;
use datafusion_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SqrtFunc {
    signature: Signature,
}

impl Default for SqrtFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl SqrtFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::uniform(
                1,
                vec![Float64, Float32],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SqrtFunc {
    fn name(&self) -> &str {
        "sqrt"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types[0] {
            Float32 => Ok(Float32),
            _ => Ok(Float64),
        }
    }

    fn output_ordering(&self, input: &[ExprProperties]) -> Result<SortProperties> {
        super::sqrt_order(input)
    }

    fn evaluate_bounds(&self, inputs: &[&Interval]) -> Result<Interval> {
        super::bounds::sqrt_bounds(inputs)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let return_field = args.return_field;
        let [arg] = take_function_args(self.name(), args.args)?;

        match arg {
            ColumnarValue::Scalar(scalar) => {
                invoke_scalar(&scalar, return_field.data_type())
            }
            ColumnarValue::Array(array) => invoke_array(&array),
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        Some(super::get_sqrt_doc())
    }
}

fn invoke_scalar(scalar: &ScalarValue, return_type: &DataType) -> Result<ColumnarValue> {
    let scalar = match scalar {
        ScalarValue::Float64(value) => {
            ScalarValue::Float64(value.map(sqrt_f64).transpose()?)
        }
        ScalarValue::Float32(value) => {
            ScalarValue::Float32(value.map(sqrt_f32).transpose()?)
        }
        ScalarValue::Null => ScalarValue::try_from(return_type)?,
        _ => {
            return internal_err!(
                "Unexpected data type {:?} for function sqrt",
                scalar.data_type()
            );
        }
    };

    Ok(ColumnarValue::Scalar(scalar))
}

fn invoke_array(array: &ArrayRef) -> Result<ColumnarValue> {
    match array.data_type() {
        Float64 => {
            let values = array.as_primitive::<Float64Type>();
            validate_f64(values)?;
            Ok(ColumnarValue::Array(
                Arc::new(values.unary::<_, Float64Type>(f64::sqrt)) as ArrayRef,
            ))
        }
        Float32 => {
            let values = array.as_primitive::<Float32Type>();
            validate_f32(values)?;
            Ok(ColumnarValue::Array(
                Arc::new(values.unary::<_, Float32Type>(f32::sqrt)) as ArrayRef,
            ))
        }
        other => internal_err!("Unexpected data type {other:?} for function sqrt"),
    }
}

fn validate_f64(values: &PrimitiveArray<Float64Type>) -> Result<()> {
    if values.iter().flatten().any(|value| value < 0.0) {
        return exec_err!("cannot take square root of a negative number");
    }
    Ok(())
}

fn validate_f32(values: &PrimitiveArray<Float32Type>) -> Result<()> {
    if values.iter().flatten().any(|value| value < 0.0) {
        return exec_err!("cannot take square root of a negative number");
    }
    Ok(())
}

fn sqrt_f64(value: f64) -> Result<f64> {
    if value < 0.0 {
        exec_err!("cannot take square root of a negative number")
    } else {
        Ok(value.sqrt())
    }
}

fn sqrt_f32(value: f32) -> Result<f32> {
    if value < 0.0 {
        exec_err!("cannot take square root of a negative number")
    } else {
        Ok(value.sqrt())
    }
}
