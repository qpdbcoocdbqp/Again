//! Native port of the boom game's simulation core (app/boom/web: assets.js, fracture.js, physics.js).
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
pub use rapier3d::prelude::{Rotation, Vector};
