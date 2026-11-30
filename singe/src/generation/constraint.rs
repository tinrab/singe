use std::{
    fmt::{self, Debug, Formatter},
    sync::Arc,
};

use crate::error::Result;

pub trait Constraint: Send {
    fn allowed(&mut self, stop_tokens: &[i64], allowed: &mut [u32]) -> Result<bool>;

    fn accept(&mut self, token: i64) -> Result<()>;
}

type Start = dyn Fn() -> Result<Box<dyn Constraint>> + Send + Sync;

#[derive(Clone)]
pub struct ConstraintSource(Arc<Start>);

impl ConstraintSource {
    pub fn new(start: impl Fn() -> Result<Box<dyn Constraint>> + Send + Sync + 'static) -> Self {
        Self(Arc::new(start))
    }

    pub fn start(&self) -> Result<Box<dyn Constraint>> {
        (self.0)()
    }
}

impl Debug for ConstraintSource {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("ConstraintSource")
    }
}

impl PartialEq for ConstraintSource {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
