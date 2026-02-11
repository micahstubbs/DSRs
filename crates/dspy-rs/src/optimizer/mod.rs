pub mod bootstrap_few_shot;
pub mod bootstrap_rs;
pub mod copro;
pub mod gepa;
pub mod labeled_few_shot;
pub mod mipro;
pub mod pareto;

pub use bootstrap_few_shot::*;
pub use bootstrap_rs::*;
pub use copro::*;
pub use gepa::*;
pub use labeled_few_shot::*;
pub use mipro::*;
pub use pareto::*;

use crate::{
    core::{Module, Optimizable},
    data::example::Example,
    evaluate::Evaluator,
};
use anyhow::Result;

#[allow(async_fn_in_trait)]
pub trait Optimizer {
    async fn compile<M>(&self, module: &mut M, trainset: Vec<Example>) -> Result<()>
    where
        M: Module + Optimizable + Evaluator;
}
