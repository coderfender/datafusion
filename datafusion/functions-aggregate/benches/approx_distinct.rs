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

use arrow::array::{
    Array, ArrayRef, Int8Array, Int16Array, Int64Array, StringArray, StringViewArray,
    UInt8Array, UInt16Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_expr::function::AccumulatorArgs;
use datafusion_expr::{Accumulator, AggregateUDFImpl, EmitTo};
use datafusion_functions_aggregate::approx_distinct::ApproxDistinct;
use datafusion_physical_expr::expressions::col;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const BATCH_SIZE: usize = 8192;
const SHORT_STRING_LENGTH: usize = 8;
const LONG_STRING_LENGTH: usize = 20;

fn prepare_accumulator(data_type: DataType) -> Box<dyn Accumulator> {
    let schema = Arc::new(Schema::new(vec![Field::new("f", data_type, true)]));
    let expr = col("f", &schema).unwrap();
    let accumulator_args = AccumulatorArgs {
        return_field: Field::new("f", DataType::UInt64, true).into(),
        schema: &schema,
        expr_fields: &[expr.return_field(&schema).unwrap()],
        ignore_nulls: false,
        order_bys: &[],
        is_reversed: false,
        name: "approx_distinct(f)",
        is_distinct: false,
        exprs: &[expr],
    };
    ApproxDistinct::new().accumulator(accumulator_args).unwrap()
}

/// Creates an Int64Array where values are drawn from `0..n_distinct`.
fn create_i64_array(n_distinct: usize) -> Int64Array {
    let mut rng = StdRng::seed_from_u64(42);
    (0..BATCH_SIZE)
        .map(|_| Some(rng.random_range(0..n_distinct as i64)))
        .collect()
}

fn create_u8_array(n_distinct: usize) -> UInt8Array {
    let mut rng = StdRng::seed_from_u64(42);
    let max_val = n_distinct.min(256) as u8;
    (0..BATCH_SIZE)
        .map(|_| Some(rng.random_range(0..max_val)))
        .collect()
}

fn create_i8_array(n_distinct: usize) -> Int8Array {
    let mut rng = StdRng::seed_from_u64(42);
    let max_val = (n_distinct.min(256) / 2) as i8;
    (0..BATCH_SIZE)
        .map(|_| Some(rng.random_range(-max_val..max_val)))
        .collect()
}

fn create_u16_array(n_distinct: usize) -> UInt16Array {
    let mut rng = StdRng::seed_from_u64(42);
    let max_val = n_distinct.min(65536) as u16;
    (0..BATCH_SIZE)
        .map(|_| Some(rng.random_range(0..max_val)))
        .collect()
}

fn create_i16_array(n_distinct: usize) -> Int16Array {
    let mut rng = StdRng::seed_from_u64(42);
    let max_val = (n_distinct.min(65536) / 2) as i16;
    (0..BATCH_SIZE)
        .map(|_| Some(rng.random_range(-max_val..max_val)))
        .collect()
}

/// Creates a pool of `n_distinct` random strings of the given length.
fn create_string_pool(n_distinct: usize, string_length: usize) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..n_distinct)
        .map(|_| {
            (0..string_length)
                .map(|_| rng.random_range(b'a'..=b'z') as char)
                .collect()
        })
        .collect()
}

/// Creates a StringArray where values are drawn from the given pool.
fn create_string_array(pool: &[String]) -> StringArray {
    let mut rng = StdRng::seed_from_u64(99);
    (0..BATCH_SIZE)
        .map(|_| Some(pool[rng.random_range(0..pool.len())].as_str()))
        .collect()
}

/// Creates a StringViewArray where values are drawn from the given pool.
fn create_string_view_array(pool: &[String]) -> StringViewArray {
    let mut rng = StdRng::seed_from_u64(99);
    (0..BATCH_SIZE)
        .map(|_| Some(pool[rng.random_range(0..pool.len())].as_str()))
        .collect()
}

fn approx_distinct_benchmark(c: &mut Criterion) {
    for pct in [80, 99] {
        let n_distinct = BATCH_SIZE * pct / 100;

        // --- Int64 benchmarks ---
        let values = Arc::new(create_i64_array(n_distinct)) as ArrayRef;
        c.bench_function(&format!("approx_distinct i64 {pct}% distinct"), |b| {
            b.iter(|| {
                let mut accumulator = prepare_accumulator(DataType::Int64);
                accumulator
                    .update_batch(std::slice::from_ref(&values))
                    .unwrap()
            })
        });

        for (label, str_len) in
            [("short", SHORT_STRING_LENGTH), ("long", LONG_STRING_LENGTH)]
        {
            let string_pool = create_string_pool(n_distinct, str_len);

            // --- Utf8 benchmarks ---
            let values = Arc::new(create_string_array(&string_pool)) as ArrayRef;
            c.bench_function(
                &format!("approx_distinct utf8 {label} {pct}% distinct"),
                |b| {
                    b.iter(|| {
                        let mut accumulator = prepare_accumulator(DataType::Utf8);
                        accumulator
                            .update_batch(std::slice::from_ref(&values))
                            .unwrap()
                    })
                },
            );

            // --- Utf8View benchmarks ---
            let values = Arc::new(create_string_view_array(&string_pool)) as ArrayRef;
            c.bench_function(
                &format!("approx_distinct utf8view {label} {pct}% distinct"),
                |b| {
                    b.iter(|| {
                        let mut accumulator = prepare_accumulator(DataType::Utf8View);
                        accumulator
                            .update_batch(std::slice::from_ref(&values))
                            .unwrap()
                    })
                },
            );
        }
    }

    // Small integer types

    // UInt8
    let values = Arc::new(create_u8_array(200)) as ArrayRef;
    c.bench_function("approx_distinct u8 bitmap", |b| {
        b.iter(|| {
            let mut accumulator = prepare_accumulator(DataType::UInt8);
            accumulator
                .update_batch(std::slice::from_ref(&values))
                .unwrap()
        })
    });

    // Int8
    let values = Arc::new(create_i8_array(200)) as ArrayRef;
    c.bench_function("approx_distinct i8 bitmap", |b| {
        b.iter(|| {
            let mut accumulator = prepare_accumulator(DataType::Int8);
            accumulator
                .update_batch(std::slice::from_ref(&values))
                .unwrap()
        })
    });

    // UInt16
    let values = Arc::new(create_u16_array(50000)) as ArrayRef;
    c.bench_function("approx_distinct u16 bitmap", |b| {
        b.iter(|| {
            let mut accumulator = prepare_accumulator(DataType::UInt16);
            accumulator
                .update_batch(std::slice::from_ref(&values))
                .unwrap()
        })
    });

    // Int16
    let values = Arc::new(create_i16_array(50000)) as ArrayRef;
    c.bench_function("approx_distinct i16 bitmap", |b| {
        b.iter(|| {
            let mut accumulator = prepare_accumulator(DataType::Int16);
            accumulator
                .update_batch(std::slice::from_ref(&values))
                .unwrap()
        })
    });
}

fn prepare_args(data_type: DataType) -> (Arc<Schema>, AccumulatorArgs<'static>) {
    let schema = Arc::new(Schema::new(vec![Field::new("f", data_type, true)]));
    let schema_leaked: &'static Schema = Box::leak(Box::new((*schema).clone()));
    let expr = col("f", schema_leaked).unwrap();
    let expr_leaked: &'static _ = Box::leak(Box::new(expr));
    let return_field: Arc<Field> = Field::new("f", DataType::UInt64, true).into();
    let return_field_leaked: &'static _ = Box::leak(Box::new(return_field.clone()));
    let expr_field = expr_leaked.return_field(schema_leaked).unwrap();
    let expr_field_leaked: &'static _ = Box::leak(Box::new(expr_field));

    let accumulator_args = AccumulatorArgs {
        return_field: return_field_leaked.clone(),
        schema: schema_leaked,
        expr_fields: std::slice::from_ref(expr_field_leaked),
        ignore_nulls: false,
        order_bys: &[],
        is_reversed: false,
        name: "approx_distinct(f)",
        is_distinct: false,
        exprs: std::slice::from_ref(expr_leaked),
    };
    (schema, accumulator_args)
}

fn create_uniform_groups(num_groups: usize) -> Vec<usize> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..BATCH_SIZE)
        .map(|_| rng.random_range(0..num_groups))
        .collect()
}

// 80% of rows land in 20% of groups
fn create_skewed_groups(num_groups: usize) -> Vec<usize> {
    let mut rng = StdRng::seed_from_u64(42);
    let hot_groups = (num_groups / 5).max(1);
    (0..BATCH_SIZE)
        .map(|_| {
            if rng.random_range(0..100) < 80 {
                rng.random_range(0..hot_groups)
            } else {
                rng.random_range(0..num_groups)
            }
        })
        .collect()
}

fn approx_distinct_groups_benchmark(c: &mut Criterion) {
    let approx_fn = ApproxDistinct::new();

    let group_counts = [100, 1000, 10000];
    let cardinalities = [("low", 20), ("mid", 80), ("high", 99)];
    let distributions = ["uniform", "skewed"];

    for num_groups in group_counts {
        for (card_name, distinct_pct) in cardinalities {
            for dist in distributions {
                let name = format!("i64_g{num_groups}_{card_name}_{dist}");
                let n_distinct = BATCH_SIZE * distinct_pct / 100;
                let values = Arc::new(create_i64_array(n_distinct)) as ArrayRef;
                let group_indices = if dist == "uniform" {
                    create_uniform_groups(num_groups)
                } else {
                    create_skewed_groups(num_groups)
                };

                let (_schema, args) = prepare_args(DataType::Int64);

                if approx_fn.groups_accumulator_supported(args.clone()) {
                    c.bench_function(&format!("approx_distinct_groups {name}"), |b| {
                        b.iter(|| {
                            let mut acc = approx_fn
                                .create_groups_accumulator(args.clone())
                                .unwrap();
                            acc.update_batch(
                                std::slice::from_ref(&values),
                                &group_indices,
                                None,
                                num_groups,
                            )
                            .unwrap();
                            acc.evaluate(EmitTo::All).unwrap()
                        })
                    });
                } else {
                    let arr = values.as_any().downcast_ref::<Int64Array>().unwrap();
                    let mut group_rows: Vec<Vec<i64>> = vec![Vec::new(); num_groups];
                    for (idx, &group_idx) in group_indices.iter().enumerate() {
                        if arr.is_valid(idx) {
                            group_rows[group_idx].push(arr.value(idx));
                        }
                    }
                    let group_arrays: Vec<ArrayRef> = group_rows
                        .iter()
                        .map(|rows| {
                            Arc::new(Int64Array::from(rows.clone())) as ArrayRef
                        })
                        .collect();

                    c.bench_function(&format!("approx_distinct_groups {name}"), |b| {
                        b.iter(|| {
                            let mut accumulators: Vec<_> = (0..num_groups)
                                .map(|_| prepare_accumulator(DataType::Int64))
                                .collect();

                            for (group_idx, batch) in group_arrays.iter().enumerate()
                            {
                                if !batch.is_empty() {
                                    accumulators[group_idx]
                                        .update_batch(std::slice::from_ref(batch))
                                        .unwrap();
                                }
                            }

                            let _results: Vec<_> = accumulators
                                .iter_mut()
                                .map(|acc| acc.evaluate().unwrap())
                                .collect();
                        })
                    });
                }
            }
        }
    }
}

criterion_group!(
    benches,
    approx_distinct_benchmark,
    approx_distinct_groups_benchmark
);
criterion_main!(benches);
