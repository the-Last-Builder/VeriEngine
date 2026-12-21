mod bundles;
mod fixtures;
mod layout;
mod limits;
mod twins;

use serde_json::Value;
use std::fs;
use std::path::Path;

fn file(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
