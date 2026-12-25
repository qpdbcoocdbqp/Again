//! The boom game's simulation core. It began as a port of the former web version (assets.js, fracture.js, physics.js,
//! removed; see git history before the removal commit): comments still name those functions where a rule came from.
pub mod asset;
mod cap;
pub mod cover;
pub mod fracture;
pub mod geom;
pub mod glb;
pub mod library;
pub mod moves;
pub mod pick;
pub mod prepare;
pub mod sim;
#[doc(hidden)]
pub mod testdata;
pub use rapier3d::prelude::{Rotation, Vector};
