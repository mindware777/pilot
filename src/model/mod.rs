//! 3D models: meshes, materials and a node hierarchy, loaded from glTF 2.0 binary (`.glb`).
//!
//! ```no_run
//! # fn f(engine: &pilot::Engine, list: &mut pilot::DrawList) -> pilot::Result<()> {
//! use pilot::math::{Mat4, Vec3};
//! let model = pilot::model::Model::from_glb(&engine.read_asset("models/campfire.glb")?)?;
//! // each frame: the whole model...
//! list.model(Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)), &model);
//! // ...or one mesh with its own transform and tint (animation, effects).
//! if let Some(flame) = model.node("Flame") {
//!     list.mesh(flame.transform, &model, flame.mesh.unwrap(), [1.0, 0.5, 0.2, 1.0]);
//! }
//! # Ok(()) }
//! ```
//!
//! glTF and pilot share conventions (meters, Y up, right-handed), so Blender's glTF export
//! needs no conversion. Supported: triangle meshes with positions, normals, UVs and vertex
//! colors; base color factor/texture (PNG); emissive color. Rendering is simple (one fixed
//! light + ambient + emissive), and draws opaque.

mod gltf;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Result;
use crate::image::Image;
use crate::math::{Mat4, Vec3};

/// Interleaved vertex as uploaded to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Linear RGBA vertex color (white if the file has none).
    pub color: [f32; 4],
}

/// A range of the model's index buffer drawn with one material.
#[derive(Clone, Debug)]
pub struct Primitive {
    pub first_index: u32,
    pub index_count: u32,
    pub material: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub name: String,
    pub primitives: Vec<Primitive>,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    /// Linear RGBA multiplier.
    pub base_color: [f32; 4],
    pub base_color_texture: Option<Image>,
    /// Linear RGB light the surface emits (already scaled by any emissive strength).
    pub emissive: [f32; 3],
}

impl Default for Material {
    fn default() -> Self {
        Self { name: String::new(), base_color: [1.0; 4], base_color_texture: None, emissive: [0.0; 3] }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub mesh: Option<usize>,
    pub parent: Option<usize>,
    /// Relative to the parent.
    pub local: Mat4,
    /// Relative to the model origin (parent transforms applied).
    pub transform: Mat4,
}

/// A loaded model. Cheap to clone; the GPU copy is made on first draw and freed after the
/// last clone is dropped.
#[derive(Clone)]
pub struct Model(Arc<ModelData>);

pub(crate) struct ModelData {
    pub id: u64,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub nodes: Vec<Node>,
}

impl Model {
    /// Parses a glTF 2.0 binary file.
    pub fn from_glb(bytes: &[u8]) -> Result<Self> {
        let parts = gltf::load(bytes)?;
        Ok(Self::from_parts(parts.vertices, parts.indices, parts.meshes, parts.materials, parts.nodes))
    }

    /// Builds a model from raw parts (e.g. procedurally generated geometry).
    /// Indices refer to `vertices`; primitives index into `indices`.
    pub fn from_parts(
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        meshes: Vec<Mesh>,
        materials: Vec<Material>,
        nodes: Vec<Node>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(Arc::new(ModelData { id: NEXT.fetch_add(1, Ordering::Relaxed), vertices, indices, meshes, materials, nodes }))
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn meshes(&self) -> &[Mesh] {
        &self.0.meshes
    }

    pub fn materials(&self) -> &[Material] {
        &self.0.materials
    }

    pub fn nodes(&self) -> &[Node] {
        &self.0.nodes
    }

    pub fn vertices(&self) -> &[Vertex] {
        &self.0.vertices
    }

    pub fn indices(&self) -> &[u32] {
        &self.0.indices
    }

    /// First node named `name`.
    pub fn node(&self, name: &str) -> Option<&Node> {
        self.0.nodes.iter().find(|n| n.name == name)
    }

    /// Axis-aligned bounds (min, max) of all node meshes in model space.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut bounds: Option<(Vec3, Vec3)> = None;
        for node in &self.0.nodes {
            let Some(mesh) = node.mesh.and_then(|m| self.0.meshes.get(m)) else { continue };
            for prim in &mesh.primitives {
                let range = prim.first_index as usize..(prim.first_index + prim.index_count) as usize;
                for &i in &self.0.indices[range] {
                    let p = self.0.vertices[i as usize].position;
                    let p = node.transform.transform_point(Vec3::new(p[0], p[1], p[2]));
                    bounds = Some(match bounds {
                        None => (p, p),
                        Some((lo, hi)) => (
                            Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z)),
                            Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z)),
                        ),
                    });
                }
            }
        }
        bounds
    }

    pub(crate) fn data(&self) -> &Arc<ModelData> {
        &self.0
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Model(#{} {} meshes, {} nodes, {} vertices)",
            self.0.id,
            self.0.meshes.len(),
            self.0.nodes.len(),
            self.0.vertices.len()
        )
    }
}

impl PartialEq for Model {
    fn eq(&self, o: &Self) -> bool {
        self.0.id == o.0.id
    }
}
