//! glTF 2.0 binary (GLB) loader.

use std::collections::HashMap;

use super::{Material, Mesh, Node, Primitive, Vertex};
use crate::json::Json;
use crate::math::{Mat4, Quat, Vec3};
use crate::{Error, Result};

const MAGIC: &[u8; 4] = b"glTF";
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;
const MODE_TRIANGLES: usize = 4;
const MAX_NODE_DEPTH: usize = 64;

pub(super) struct Parts {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub nodes: Vec<Node>,
}

fn err(msg: impl Into<String>) -> Error {
    Error::Asset(format!("glTF: {}", msg.into()))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| err("truncated"))
}

pub(super) fn load(bytes: &[u8]) -> Result<Parts> {
    if bytes.get(..4) != Some(MAGIC) {
        return Err(err("not a GLB file (only binary .glb is supported)"));
    }
    if u32_at(bytes, 4)? != 2 {
        return Err(err("only glTF 2.0 is supported"));
    }
    let total = (u32_at(bytes, 8)? as usize).min(bytes.len());
    let mut json = None;
    let mut bin: &[u8] = &[];
    let mut pos = 12;
    while pos + 8 <= total {
        let len = u32_at(bytes, pos)? as usize;
        let kind = u32_at(bytes, pos + 4)?;
        let data = bytes.get(pos + 8..pos + 8 + len).ok_or_else(|| err("chunk out of bounds"))?;
        match kind {
            CHUNK_JSON => json = Some(std::str::from_utf8(data).map_err(|_| err("JSON chunk is not UTF-8"))?),
            CHUNK_BIN if bin.is_empty() => bin = data,
            _ => {}
        }
        pos += 8 + len.next_multiple_of(4);
    }
    let doc = Json::parse(json.ok_or_else(|| err("no JSON chunk"))?).map_err(|e| err(format!("JSON: {e}")))?;
    Loader { doc: &doc, bin, images: HashMap::new() }.load()
}

struct Loader<'a> {
    doc: &'a Json,
    bin: &'a [u8],
    images: HashMap<usize, Option<crate::image::Image>>,
}

/// An accessor's elements as f32 (normalized integers mapped to 0..1 / -1..1).
struct Floats {
    data: Vec<f32>,
    comps: usize,
}

impl Floats {
    fn get<const N: usize>(&self, i: usize, default: [f32; N]) -> [f32; N] {
        let mut out = default;
        for (c, o) in out.iter_mut().enumerate().take(self.comps) {
            *o = self.data[i * self.comps + c];
        }
        out
    }
}

impl Loader<'_> {
    fn load(mut self) -> Result<Parts> {
        let materials = self.doc.get("materials").items().iter().map(|m| self.material(m)).collect::<Vec<_>>();
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut meshes = Vec::new();
        for (mi, m) in self.doc.get("meshes").items().iter().enumerate() {
            let mut primitives = Vec::new();
            for p in m.get("primitives").items() {
                if p.get("mode").as_usize().unwrap_or(MODE_TRIANGLES) != MODE_TRIANGLES {
                    warn!("glTF mesh {mi}: skipping non-triangle primitive");
                    continue;
                }
                let first_index = indices.len() as u32;
                self.primitive(p, &mut vertices, &mut indices)?;
                let material = p.get("material").as_usize().filter(|&i| i < materials.len());
                primitives.push(Primitive { first_index, index_count: indices.len() as u32 - first_index, material });
            }
            meshes.push(Mesh { name: m.get("name").as_str().unwrap_or_default().to_string(), primitives });
        }
        let nodes = self.nodes(meshes.len())?;
        Ok(Parts { vertices, indices, meshes, materials, nodes })
    }

    fn material(&mut self, m: &Json) -> Material {
        let pbr = m.get("pbrMetallicRoughness");
        let strength = m.get("extensions").get("KHR_materials_emissive_strength").get("emissiveStrength").as_f32().unwrap_or(1.0);
        let emissive = m.get("emissiveFactor").floats::<3>().unwrap_or([0.0; 3]).map(|c| c * strength);
        let texture = pbr.get("baseColorTexture").get("index").as_usize().and_then(|t| self.texture(t));
        Material {
            name: m.get("name").as_str().unwrap_or_default().to_string(),
            base_color: pbr.get("baseColorFactor").floats::<4>().unwrap_or([1.0; 4]),
            base_color_texture: texture,
            emissive,
        }
    }

    fn texture(&mut self, index: usize) -> Option<crate::image::Image> {
        let source = self.doc.get("textures").at(index).get("source").as_usize()?;
        if let Some(cached) = self.images.get(&source) {
            return cached.clone();
        }
        let image = self.doc.get("images").at(source);
        let decoded = match image.get("bufferView").as_usize() {
            Some(view) => self.view(view).and_then(|(bytes, _)| crate::image::decode(bytes)),
            None => Err(err("external image files are not supported")),
        };
        let decoded = match decoded {
            Ok(i) => Some(i),
            Err(e) => {
                let name = image.get("name").as_str().unwrap_or("?");
                warn!("glTF image {source} ({name}): {e}; using the base color only");
                None
            }
        };
        self.images.insert(source, decoded.clone());
        decoded
    }

    /// Bytes of a buffer view and its stride (0 = tightly packed).
    fn view(&self, index: usize) -> Result<(&[u8], usize)> {
        let v = self.doc.get("bufferViews").at(index);
        if v.get("buffer").as_usize() != Some(0) {
            return Err(err(format!("bufferView {index}: only the GLB's own buffer is supported")));
        }
        let offset = v.get("byteOffset").as_usize().unwrap_or(0);
        let len = v.get("byteLength").as_usize().ok_or_else(|| err(format!("bufferView {index}: no byteLength")))?;
        let bytes = self.bin.get(offset..offset + len).ok_or_else(|| err(format!("bufferView {index} out of bounds")))?;
        Ok((bytes, v.get("byteStride").as_usize().unwrap_or(0)))
    }

    /// Raw accessor: (bytes from the first element, stride, component type, components, count, normalized).
    fn floats(&self, index: usize) -> Result<Floats> {
        let a = self.doc.get("accessors").at(index);
        if !a.get("sparse").is_null() {
            return Err(err(format!("accessor {index}: sparse accessors are not supported")));
        }
        let comps = match a.get("type").as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            other => return Err(err(format!("accessor {index}: unsupported type {other:?}"))),
        };
        let ctype = a.get("componentType").as_usize().unwrap_or(0);
        let size = match ctype {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return Err(err(format!("accessor {index}: bad componentType {ctype}"))),
        };
        let count = a.get("count").as_usize().ok_or_else(|| err(format!("accessor {index}: no count")))?;
        let normalized = a.get("normalized").as_bool().unwrap_or(false);
        let Some(view) = a.get("bufferView").as_usize() else {
            return Ok(Floats { data: vec![0.0; count * comps], comps }); // all zeros per spec
        };
        let (bytes, stride) = self.view(view)?;
        let offset = a.get("byteOffset").as_usize().unwrap_or(0);
        let stride = if stride == 0 { size * comps } else { stride };
        if count > 0 && offset + stride * (count - 1) + size * comps > bytes.len() {
            return Err(err(format!("accessor {index} out of bounds")));
        }
        let mut data = Vec::with_capacity(count * comps);
        for i in 0..count {
            for c in 0..comps {
                let at = offset + i * stride + c * size;
                let b = &bytes[at..at + size];
                let v = match ctype {
                    5126 => f32::from_le_bytes(b.try_into().unwrap()),
                    5125 => u32::from_le_bytes(b.try_into().unwrap()) as f32,
                    5123 if normalized => u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0,
                    5123 => u16::from_le_bytes([b[0], b[1]]) as f32,
                    5122 if normalized => (i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).max(-1.0),
                    5122 => i16::from_le_bytes([b[0], b[1]]) as f32,
                    5121 if normalized => b[0] as f32 / 255.0,
                    5121 => b[0] as f32,
                    _ if normalized => (b[0] as i8 as f32 / 127.0).max(-1.0),
                    _ => b[0] as i8 as f32,
                };
                data.push(v);
            }
        }
        Ok(Floats { data, comps })
    }

    fn indices(&self, index: usize) -> Result<Vec<u32>> {
        let a = self.doc.get("accessors").at(index);
        let ctype = a.get("componentType").as_usize().unwrap_or(0);
        let count = a.get("count").as_usize().ok_or_else(|| err("index accessor: no count"))?;
        let view = a.get("bufferView").as_usize().ok_or_else(|| err("index accessor: no bufferView"))?;
        let (bytes, _) = self.view(view)?;
        let offset = a.get("byteOffset").as_usize().unwrap_or(0);
        let size = match ctype {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => return Err(err(format!("bad index componentType {ctype}"))),
        };
        let data = bytes.get(offset..offset + count * size).ok_or_else(|| err("index accessor out of bounds"))?;
        Ok(match size {
            1 => data.iter().map(|&b| u32::from(b)).collect(),
            2 => data.as_chunks::<2>().0.iter().map(|&b| u32::from(u16::from_le_bytes(b))).collect(),
            _ => data.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect(),
        })
    }

    fn primitive(&self, p: &Json, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) -> Result<()> {
        let attrs = p.get("attributes");
        let positions = self.floats(attrs.get("POSITION").as_usize().ok_or_else(|| err("primitive without POSITION"))?)?;
        let count = positions.data.len() / 3;
        let optional = |name: &str| -> Result<Option<Floats>> {
            match attrs.get(name).as_usize() {
                Some(i) => {
                    let f = self.floats(i)?;
                    if f.data.len() / f.comps != count {
                        return Err(err(format!("{name} count differs from POSITION")));
                    }
                    Ok(Some(f))
                }
                None => Ok(None),
            }
        };
        let normals = optional("NORMAL")?;
        let uvs = optional("TEXCOORD_0")?;
        let colors = optional("COLOR_0")?;

        let base = vertices.len() as u32;
        for i in 0..count {
            vertices.push(Vertex {
                position: positions.get(i, [0.0; 3]),
                normal: normals.as_ref().map_or([0.0; 3], |n| n.get(i, [0.0; 3])),
                uv: uvs.as_ref().map_or([0.0; 2], |u| u.get(i, [0.0; 2])),
                color: colors.as_ref().map_or([1.0; 4], |c| c.get(i, [1.0; 4])),
            });
        }
        let local: Vec<u32> = match p.get("indices").as_usize() {
            Some(i) => self.indices(i)?,
            None => (0..count as u32).collect(),
        };
        if local.iter().any(|&i| i as usize >= count) {
            return Err(err("index out of range"));
        }
        let local = &local[..local.len() / 3 * 3];
        if normals.is_none() {
            smooth_normals(&mut vertices[base as usize..], local);
        }
        indices.extend(local.iter().map(|&i| i + base));
        Ok(())
    }

    fn nodes(&self, mesh_count: usize) -> Result<Vec<Node>> {
        let all = self.doc.get("nodes").items();
        let scene = self.doc.get("scene").as_usize().unwrap_or(0);
        let roots: Vec<usize> = match self.doc.get("scenes").at(scene).get("nodes").items() {
            [] => (0..all.len()).collect(), // no scene: treat every node as a root
            r => r.iter().filter_map(Json::as_usize).collect(),
        };
        let mut out = Vec::new();
        let mut stack: Vec<(usize, Option<usize>, Mat4, usize)> = roots.into_iter().rev().map(|r| (r, None, Mat4::IDENTITY, 0)).collect();
        while let Some((index, parent, parent_transform, depth)) = stack.pop() {
            let n = all.get(index).ok_or_else(|| err(format!("node {index} missing")))?;
            if depth > MAX_NODE_DEPTH {
                return Err(err("node hierarchy too deep (cycle?)"));
            }
            let local = local_transform(n);
            let transform = parent_transform * local;
            let me = out.len();
            out.push(Node {
                name: n.get("name").as_str().unwrap_or_default().to_string(),
                mesh: n.get("mesh").as_usize().filter(|&m| m < mesh_count),
                parent,
                local,
                transform,
            });
            for child in n.get("children").items().iter().rev().filter_map(Json::as_usize) {
                stack.push((child, Some(me), transform, depth + 1));
            }
        }
        Ok(out)
    }
}

fn local_transform(n: &Json) -> Mat4 {
    if let Some(m) = n.get("matrix").floats::<16>() {
        return Mat4 { cols: [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]], [m[12], m[13], m[14], m[15]]] };
    }
    let t = n.get("translation").floats::<3>().unwrap_or([0.0; 3]);
    let r = n.get("rotation").floats::<4>().unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = n.get("scale").floats::<3>().unwrap_or([1.0; 3]);
    Mat4::from_trs(Vec3::new(t[0], t[1], t[2]), Quat { x: r[0], y: r[1], z: r[2], w: r[3] }, Vec3::new(s[0], s[1], s[2]))
}

/// Area-weighted vertex normals for primitives without NORMAL.
fn smooth_normals(vertices: &mut [Vertex], indices: &[u32]) {
    let p = |i: u32| {
        let v = vertices[i as usize].position;
        Vec3::new(v[0], v[1], v[2])
    };
    let mut acc = vec![Vec3::new(0.0, 0.0, 0.0); vertices.len()];
    for t in indices.as_chunks::<3>().0 {
        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        for &i in t {
            acc[i as usize] = acc[i as usize] + n;
        }
    }
    for (v, n) in vertices.iter_mut().zip(acc) {
        let n = if n.length() > 0.0 { n.normalize() } else { Vec3::new(0.0, 1.0, 0.0) };
        v.normal = [n.x, n.y, n.z];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;

    /// A GLB with one triangle (indexed, u16), a red emissive material and a child node.
    fn triangle_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend(c.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2, 0] {
            bin.extend(i.to_le_bytes()); // 4th index is padding
        }
        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "Root", "translation": [0, 2, 0], "children": [1]},
                {"name": "Tri", "mesh": 0, "scale": [2, 2, 2]}
            ],
            "meshes": [{"name": "TriMesh", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{"name": "Hot", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}, "emissiveFactor": [1, 0.5, 0],
                           "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 2}}}],
            "buffers": [{"byteLength": 44}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 8}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ]
        }"#;
        let mut json = json.as_bytes().to_vec();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut glb = Vec::new();
        glb.extend(b"glTF");
        glb.extend(2u32.to_le_bytes());
        glb.extend(((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(CHUNK_JSON.to_le_bytes());
        glb.extend(&json);
        glb.extend((bin.len() as u32).to_le_bytes());
        glb.extend(CHUNK_BIN.to_le_bytes());
        glb.extend(&bin);
        glb
    }

    #[test]
    fn loads_triangle() {
        let m = Model::from_glb(&triangle_glb()).unwrap();
        assert_eq!(m.vertices().len(), 3);
        assert_eq!(m.indices(), &[0, 1, 2]);
        assert_eq!(m.meshes()[0].primitives[0].material, Some(0));
        let mat = &m.materials()[0];
        assert_eq!((mat.base_color, mat.emissive), ([1.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0]));
        // Generated normal faces +Z; node transforms compose (translate 2 up, scale 2).
        assert_eq!(m.vertices()[0].normal, [0.0, 0.0, 1.0]);
        let tri = m.node("Tri").unwrap();
        assert_eq!(tri.parent, Some(0));
        let (lo, hi) = m.bounds().unwrap();
        assert_eq!((lo, hi), (Vec3::new(0.0, 2.0, 0.0), Vec3::new(2.0, 4.0, 0.0)));
    }

    #[test]
    fn rejects_garbage() {
        assert!(Model::from_glb(b"nope").is_err());
        let mut glb = triangle_glb();
        glb.truncate(40);
        assert!(Model::from_glb(&glb).is_err());
    }

    /// Loads a real GLB if `PILOT_TEST_GLB` points at one.
    #[test]
    fn loads_real_glb() {
        let Ok(path) = std::env::var("PILOT_TEST_GLB") else { return };
        let m = Model::from_glb(&std::fs::read(&path).unwrap()).unwrap();
        eprintln!("{path}: {m:?}");
        for n in m.nodes() {
            eprintln!("  node {:?} mesh {:?}", n.name, n.mesh.map(|i| &m.meshes()[i].name));
        }
        for mat in m.materials() {
            eprintln!("  material {:?} base {:?} emissive {:?} tex {:?}", mat.name, mat.base_color, mat.emissive, mat.base_color_texture);
        }
        assert!(m.bounds().is_some());
    }
}
